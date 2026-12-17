# Run CUDA Explorer locally

This guide covers running CUDA Explorer on your own computer. The whole IDE runs on x86-64
Linux and on Apple silicon Macs, and the ISA Viewer runs anywhere. If you'd rather not install
anything, [www.cudaexplorer.com](https://www.cudaexplorer.com) is the public deployment, and
it's free to use.

Run every command from the root of your clone.

| What you want | Command |
| --- | --- |
| The IDE and the ISA Viewer, set up for this computer | `uv run local.py` |
| The IDE, compiling without running kernels | `uv run local.py --cpu` |
| The IDE on Linux, running kernels on your GPU | `uv run local.py --gpu` |
| The IDE, running kernels on your [Modal](#use-modal-gpus) KernelBox | `uv run local.py --modal /path/to/cudaexplorer.json --gpu-type L4` |
| Browse the ISA and use Corpus Search, no GPU or CUDA needed | `uv run local.py --viewer` |
| Edit and compare CUDA and SASS files offline, without compiling | `uv run local.py --editor` |
| Open a Linux machine's IDE from your laptop | `python3 local.py --ssh your-server` |

The IDE and the editor use port 8764, and the ISA Viewer uses 8765. Everything listens on
`127.0.0.1` only, and Ctrl+C stops it all. These services are meant for one trusted user on
their own machine, because anyone who can reach the ports can compile code and use the GPU.
Other accounts on the same computer can reach `127.0.0.1` too. On Linux the IDE refuses
their programs, because it can see which account owns each connection. A Mac can't tell
it that, so there the launcher makes a key, as described in
[Run the IDE on a Mac](#run-the-ide-on-a-mac).

## Start the IDE

```sh
uv run local.py
```

The first line it prints says which mode it chose and how to choose another:

- On x86-64 Linux with [CUDA 13.5.37](#install-cuda-13537) and a supported NVIDIA GPU, it runs
  kernels on that GPU, as `--gpu` does. The GPU needs a driver that answers and a kernel with
  [Landlock](#landlock).
- On x86-64 Linux without such a GPU, it compiles and shows the SASS, as `--cpu` does. It still
  needs CUDA 13.5.37.
- On an Apple silicon Mac, it compiles with NVIDIA's tools in your Modal account, and runs
  kernels on your KernelBox there if you have one. See [Run the IDE on a Mac](#run-the-ide-on-a-mac).

It prepares everything itself, starts the IDE at http://127.0.0.1:8764/ and the ISA Viewer at
http://127.0.0.1:8765/, and opens the IDE in your browser when you started it at the computer
itself. `--no-browser` leaves the browser alone. The first start builds the native tools and
the starter kernel, so give it several minutes. Later starts take seconds.

In the IDE, choose **Build** on `demo_saxpy_fma` and click the multiply in the CUDA source to
find its SASS.

| Option | What it does |
| --- | --- |
| `--data DIR` | Keeps projects and builds in `DIR` instead of `.local` (or `.local/gpu` for `--gpu`). Use the same path every time, and a separate one for each GPU target. |
| `--demos` | Installs the whole [example gallery](examples.md), not just the starters. |
| `--courses` | Adds the [lessons and case studies](examples.md#take-a-course) projects once, before the studio starts. |
| `--verbose` | Shows compiler logs and every request. |
| `--rebuild` | Rebuilds the native tools. |
| `--port`, `--viewer-port` | Moves the IDE and the ISA Viewer off 8764 and 8765. |

## Run the IDE on a Mac

NVIDIA doesn't make its compiler for macOS, so on a Mac both servers run natively and only
NVIDIA's command-line tools (`nvcc`, `ptxas`, `nvdisasm`, `cuobjdump` and a few more) run on
Linux, in a small CPU-only container in your [Modal](https://modal.com/) account. Shims for
them live in `.local/cuda`. Each one sends a command's files to the container and brings back
what it writes, so a warm call takes about half a second.

You need an Apple silicon Mac, uv, Git and Apple's command line tools (`xcode-select --install`
if you don't have them), and a Modal account. You don't need Rust or Homebrew, because the
first start downloads the pinned Rust release into a temporary folder for the native build.

The first start signs you in to Modal if needed, as `uv run deploy.py` does with the same
sign-in. It then puts the tools' container in its own Modal environment, `cudaexplorer-local`,
and later starts reuse it. `--env NAME` chooses another environment. The container stops
five minutes after the last build, and Modal bills it only while it runs: one CPU core and
2 GiB of memory cost about six cents an hour at Modal's list prices, and a big build briefly
uses more cores.

To run kernels as well, you need a KernelBox on Modal. If you installed CUDA Explorer with
`uv run deploy.py`, or KernelBox alone with `uv run deploy.py --kernelbox-only`, the launcher
finds its record in `~/.config/cudaexplorer` and runs kernels on an L4 there. `--gpu-type`
chooses another card, and `--cpu` only compiles. Without a KernelBox, the IDE compiles and
shows the SASS, and **Run** needs one.

What doesn't work on a Mac:

- Running kernels on the Mac itself, and a local KernelBox (`--gpu`, `--kbox-port`). KernelBox
  on Modal works, and so does the IDE's own MCP server.
- The warm parent process that hands each build a loaded worker needs Linux, so a Mac's
  workers start fresh, and the first build after a start takes a few seconds longer.
- Working offline (`--offline`), because every build calls Modal.
- The assembler is built for the Mac, so it isn't the pinned Linux build. Assembly and
  decoding work, and the ISA Viewer says the pinned proof doesn't bind to it.

Other accounts on the Mac, such as a second login or an SSH user, can reach `127.0.0.1` too,
and the IDE can't tell which account a connection comes from. So each start makes a new
secret key, and the IDE and the ISA Viewer answer only requests that carry it. The
launcher opens the IDE with the key, and prints both addresses with `?launch_key=` at the
end. Your browser keeps the key as a cookie that pages can't read and other sites can't
send, until you close the browser. If a page answers `401 launch_key_needed`, open the
address the launcher printed. The CLI and the MCP settings that `uv run cx.py --config
"$CX_CONFIG"` prints send the key themselves. Any other program must send it in the
`X-KScope-Launch-Key` header. The key is in the file `launch-key` beside the `CX_CONFIG`
file. `uv run local.py --viewer` makes its own key in the same way, and keeps it in
`~/.config/cudaexplorer/viewer-<port>/launch-key`.

To remove the container, stop its app with
`uv run --with modal==1.5.5 modal app stop cudaexplorer-cudatools --env cudaexplorer-local`.
Run one IDE at a time from a checkout on a Mac, because they share the shims in `.local/cuda`.

## Browse the ISA without CUDA

```sh
uv run local.py --viewer
```

Open http://127.0.0.1:8765/. On a Mac it's ready in about 1.4 seconds. The **Reference mode**
badge means there's no live assembler, which is fine for browsing.

To start, pick **SM 89**, open **Corpus Search** and choose **Trace a multiply-add**. Then
open **Instruction Atlas** and search for `FFMA`. Cubin uploads and the Encoding Lab need the
[Linux IDE](#build-and-inspect-kernels-on-linux) or [Modal](modal.md).

**Timing law** (under **More**) lists every value of the per-arch timing law with its unit
and status. Filter by opcode or by status, and open a row for the resolver's detail. Each
value also says which GPU measured it, when, how, and in how many rounds. That evidence comes
from `sass-isa/timing/law_evidence.json`, which `sass-isa/timing/law_evidence.py` cuts from a
full law and binds to the SHA-256 of `sass-isa/timing/law.json`. If `law.json` changes, the
page says the evidence was cut for another law until the sidecar is cut again. In the
Instruction Atlas, the **Where this comes from** card at the bottom of an instruction's page
names the input files and the schema behind it.

Use `--port 8865` if 8765 is taken. To use the viewer with no network, run
`uv run local.py --viewer --prepare` while you're online, and later start it with `--offline`.
The [Corpus Search guide](corpus.md) shows how to search from a terminal and how to index your
own cubins, and [Searching every schema-legal form](isa-forms.md) explains the form search below
ISA Search results.

### Assemble in the offline viewer

With [Rust and a C/C++ compiler](assembler.md#build-the-tools-once), you can add the
assembler to the viewer and still work offline. Stop the viewer, then run:

```sh
uv run local.py --viewer --prepare
cargo build --release --locked --manifest-path sass-isa/regen-rs/Cargo.toml --bin sass
uv run --offline local.py --viewer --offline --sass sass-isa/regen-rs/target/release/sass
```

Open [FFMA on SM 89](http://127.0.0.1:8765/#arch:sm_89/view:browse/FFMA), choose
**SASS Static Check** and then **Try FFMA**. You should see the encoding
`000fc200000000030000000201007223` for `FFMA R0, R1, R2, R3;`. **Decode** reads it back
with its control fields. Change `R3` to `R4` and watch the word change. The check tests the
encoding only. It doesn't run anything or check the schedule. The
[assembler guide](assembler.md#read-an-instruction-both-ways) does the same from the command
line.

## Edit and compare files offline

```sh
uv run local.py --editor
```

Open http://127.0.0.1:8764/. If you don't have uv, `python3 local.py --editor` works too, with
any Python from 3.9 up and no network at all.

Open an example from **Examples**, or your own file with **Open file**. **Save revision**
(Cmd+S or Ctrl+S) keeps a version, and **Compare** shows what changed since. Revisions live in
your browser, for this exact address and port, so use **Download** for anything you want to
keep.

The editor doesn't compile. For that, [start the IDE](#start-the-ide).

## Analyze saved outputs with NumScope

NumScope compares arrays and shows you where the biggest errors are. It runs on a Mac or Linux
with no CUDA and no server. This demo plots a deliberately sloppy single-precision
`log(1 + x)` against a high-precision reference:

```sh
mkdir -p .local
uv run --python 3.12 --with-editable './studio/numscope[golden,h5]' \
  numscope demo log1p --out .local/log1p.html
```

Open `.local/log1p.html` in a browser. The report is a single self-contained file.

To dig into a run from the IDE, download the HDF5 file from **H5 Explorer** after
[comparing the answers](studio.md#compare-the-answers), save it as `.local/run.h5` and run:

```sh
uv run --python 3.12 --with-editable './studio/numscope[golden,h5]' \
  numscope studio .local/run.h5 y --out .local/errors.html --json
```

Replace `y` with your kernel's output name, and add `--expected` to compare with the launch
plan's expected values instead of the CUDA reference. For your own arrays, the same command
with `numscope outputs --candidate a.npy --reference b.npy` compares two `.npy` files or
`.npz` archives.

## Build and inspect kernels on Linux

You need x86-64 Linux with Git, uv, a C and C++ compiler, binutils, curl, tar and xz. On
Ubuntu, `build-essential` covers the compilers. Ripgrep (`rg`) is optional and makes regex
searches in the ISA Viewer faster. You don't need a GPU to compile, and leaving about 8 GiB
of memory free for a first run is a good idea.

You also need **CUDA 13.5.37** exactly. The instruction tables and verified schedules were
recorded with that build, so the launcher refuses anything else, including 13.4 and later
13.5 updates like 13.5.79. You can install it beside the CUDA you already have.

### Install CUDA 13.5.37

<details>
<summary>System-wide, on a fresh Ubuntu 24.04 x86-64 machine</summary>

This adds [NVIDIA's package repository](https://docs.nvidia.com/cuda/cuda-quick-start-guide/)
and installs pinned packages. Use a fresh machine or container, and leave an existing toolkit
alone if something else depends on it. Running kernels also needs an NVIDIA driver.

```sh
(
  set -eu
  sudo apt-get update
  sudo apt-get install --no-install-recommends build-essential binutils \
    ca-certificates curl git ripgrep tar xz-utils zstd
  work="$(mktemp -d)"
  cd "$work"
  curl -fLsS https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb \
    -o cuda-keyring.deb
  echo 'd2a6b11c096396d868758b86dab1823b25e14d70333f1dfa74da5ddaf6a06dba  cuda-keyring.deb' | sha256sum -c -
  sudo dpkg -i cuda-keyring.deb
  sudo apt-get update
  sudo apt-get install --no-install-recommends \
    cuda-cuobjdump-13-5=13.5.37-1 cuda-nvdisasm-13-5=13.5.37-1 \
    cuda-nvprune-13-5=13.5.37-1 cuda-tileiras-13-5=13.5.37-1 \
    cuda-nvrtc-13-5=13.5.37-1 cuda-nvrtc-dev-13-5=13.5.37-1 \
    cuda-nvcc-13-5=13.5.37-1 cuda-cudart-13-5=13.5.37-1 \
    cuda-cudart-dev-13-5=13.5.37-1 cuda-driver-dev-13-5=13.5.37-1 \
    cuda-crt-13-5=13.5.37-1 cuda-cuxxfilt-13-5=13.5.37-1 \
    libnvptxcompiler-dev-13-5=13.5.37-1 libnvptxcompiler-13-5=13.5.37-1 \
    libnvvm-13-5=13.5.37-1 libnvjitlink-13-5=13.5.37-1 \
    libnvjitlink-dev-13-5=13.5.37-1 cuda-culibos-dev-13-5=13.5.25-1 \
    cccl-13-5=13.3.5.0.6-1 cuda-profiler-api-13-5=13.5.25-1
)
```

Keep the version pins. The newest 13.5 packages would mix tool versions.

</details>

<details>
<summary>In your home directory, without root, on Ubuntu or Debian</summary>

This leaves the system alone, so it suits a shared machine that already has another CUDA.
It downloads the same packages (about 280 MB), checks each against NVIDIA's package index and
unpacks them into `~/cuda-13.5.37` (about 1.2 GB).

```sh
(
  set -u
  base=https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64
  work="$(mktemp -d)" && cd "$work" || exit 1
  curl -fLsS "$base/Packages.gz" -o Packages.gz || exit 1
  for pin in cuda-cuobjdump-13-5=13.5.37-1 cuda-nvdisasm-13-5=13.5.37-1 \
    cuda-nvprune-13-5=13.5.37-1 cuda-tileiras-13-5=13.5.37-1 \
    cuda-nvrtc-13-5=13.5.37-1 cuda-nvrtc-dev-13-5=13.5.37-1 \
    cuda-nvcc-13-5=13.5.37-1 cuda-cudart-13-5=13.5.37-1 \
    cuda-cudart-dev-13-5=13.5.37-1 cuda-driver-dev-13-5=13.5.37-1 \
    cuda-crt-13-5=13.5.37-1 cuda-cuxxfilt-13-5=13.5.37-1 \
    libnvptxcompiler-dev-13-5=13.5.37-1 libnvptxcompiler-13-5=13.5.37-1 \
    libnvvm-13-5=13.5.37-1 libnvjitlink-13-5=13.5.37-1 \
    libnvjitlink-dev-13-5=13.5.37-1 cuda-culibos-dev-13-5=13.5.25-1 \
    cccl-13-5=13.3.5.0.6-1 cuda-profiler-api-13-5=13.5.25-1; do
    set -- $(zcat Packages.gz | awk -v p="${pin%%=*}" -v v="${pin#*=}" '
      $1 == "Package:" { n = $2 } $1 == "Version:" { r = $2 }
      $1 == "Filename:" { f = $2 } $1 == "SHA256:" && n == p && r == v { print f, $2; exit }')
    curl -fLsS "$base/$1" -o package.deb &&
      echo "$2  package.deb" | sha256sum -c --quiet - &&
      dpkg-deb -x package.deb "$HOME/cuda-13.5.37" || exit 1
  done
  rm -rf "$work"
) && export CUDA_HOME="$HOME/cuda-13.5.37/usr/local/cuda-13.5"
```

</details>

### Start the IDE on Linux

Point `CUDA_HOME` at the toolkit and [start the IDE](#start-the-ide). The launcher puts
`$CUDA_HOME/bin` first on its own `PATH`, so another CUDA elsewhere on your system won't get in
the way.

```sh
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.5}"
uv run local.py
```

The first start downloads Python packages and the pinned Rust and Zig toolchains, builds the
native tools and compiles the starter kernel, so give it several minutes. On a small server,
`CARGO_BUILD_JOBS=1 uv run local.py --prepare` uses less memory for that build. Without a GPU
the IDE builds for `sm_120a`, and **Run** and **Perf** need one.

### Prepare once and work offline

Run the first command while you're online. It gets everything ready and exits. The second
then starts with no network at all.

```sh
uv run local.py --cpu --kbox-port 8766 --prepare
uv run --offline local.py --cpu --kbox-port 8766 --offline
```

Use the same options in both commands, including any `--data` or `--demos`. Drop
`--kbox-port 8766` if you don't need [KernelBox](#use-the-local-cli-and-mcp-server), and on a
GPU server use `--gpu` instead of `--cpu --kbox-port 8766`. After you update the source or
clear the uv cache, prepare again.

## Run on a dedicated GPU server

Use a Linux machine that only you use, with a working NVIDIA driver (check `nvidia-smi -L`),
GCC and make, on top of the [Linux setup](#build-and-inspect-kernels-on-linux).

```sh
uv run local.py
```

Plain `uv run local.py` chooses `--gpu` when the GPU can run kernels, and otherwise says why it
only compiles. `--gpu` insists, and stops with the reason. The first start downloads several GiB for the CUDA build of PyTorch, builds the GPU worker
and checks that your GPU is supported. Then open http://127.0.0.1:8764/, press **Run** on the
starter kernel to compare it with its CUDA reference, and try **Perf** for timing. The
[examples](examples.md) are good next steps.

`--gpu` also starts KernelBox on port 8766 for the [CLI and MCP clients](#use-the-local-cli-and-mcp-server).
If you rent the GPU, remember that Ctrl+C stops CUDA Explorer but not the machine.

### Landlock

The GPU worker sandboxes every kernel it runs with
[Landlock](https://docs.kernel.org/userspace-api/landlock.html), a Linux security feature,
and needs ABI version 8 or newer. The launcher checks this before downloading anything. If
it complains:

- Run `cat /sys/kernel/security/lsm`. If `landlock` isn't listed, add it to the kernel's
  `lsm=` boot parameter, for example `lsm=landlock,lockdown,yama,integrity,apparmor`, and
  reboot.
- If the ABI is lower than 8, update the kernel.
- In a container, the host kernel needs Landlock, and the container runtime must allow the
  `landlock_*` system calls. Some containers give you the GPU but not Landlock.

The worker never runs kernels without the sandbox. Until your host supports it, compile with
`--cpu`, [pass prebuilt cubins](#pass-a-cubin-to-kernelbox) or
[send GPU work to Modal](#use-modal-gpus).

### Share a GPU

KernelBox uses about 1.1 GB of GPU memory, and it keeps up to six idle workers of about
550 MB each ready so that runs start at once. Idle workers exit after five minutes. If the GPU
is short on memory at startup, the launcher keeps fewer and tells you. To choose yourself, for
example on a GPU that also drives your display:

```sh
KBOX_LOCAL_WORKER_RESERVE=1 KBOX_LOCAL_WORKER_IDLE_S=60 uv run local.py --gpu
```

`KBOX_LOCAL_PREWARM=0` skips the warmup at startup, and `KBOX_MCP_PRIORITY_SCHED=1` lets your
own runs go ahead of queued agent jobs.

### Choose a card

The launcher uses the first visible GPU. To pick another, set `CUDA_VISIBLE_DEVICES` to its
index or UUID and give it its own project directory:

```sh
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 uv run local.py --gpu --data "$HOME/cuda-projects-1"
```

On Turing (`sm_75`) the starter is `demo_plans_timing`, because inline SASS starts at
`sm_80`. See the [Turing editing limits](assembler.md#which-edits-can-i-try). Vera Rubin
(`sm_107a`) can only compile and disassemble ordinary CUDA, so use `--cpu` for it.

## Open the Linux UI over SSH

Leave the IDE running on the server. On your laptop, forward both ports:

```sh
ssh -N -o ExitOnForwardFailure=yes \
  -L 127.0.0.1:8764:127.0.0.1:8764 \
  -L 127.0.0.1:8765:127.0.0.1:8765 your-server
```

Then open http://127.0.0.1:8764/ on your laptop.

The IDE only answers connections that come from your own account. OpenSSH forwards ports as
you, but some SSH servers, Tailscale SSH among them, use another account, and the IDE then
answers `401 not_this_account`. In that case, stop `ssh -N` and run this from a clone on your
laptop instead. It needs only Python 3 and ssh.

```sh
python3 local.py --ssh your-server
```

It carries each connection through an SSH session that runs as you. If the server uses other
ports, pass the same `--port` and `--viewer-port` here, because the numbers must match on
both ends. It makes a new launch key at each start and prints addresses that end in
`?launch_key=`. Those addresses carry the key, so don't paste them, or a log or recording of the
terminal, anywhere shared. Open the IDE's address in your browser, which keeps the key until it closes. A
connection without the key gets `401 launch_key_needed`, so other accounts on your computer,
Mac or Linux, stay out. The only requests that need no key are the viewer's public instruction
tables, which the IDE reads from the viewer's port. Plain `ssh -L` has no key, so use it only
on a computer that you alone use. The CLI and MCP server stay on the server, so run them in an
SSH session there.

## Use the local CLI and MCP server

Every Linux IDE comes with a KernelScope MCP server that sees the same projects and results
as your browser. `--gpu` also starts KernelBox. Without a GPU, add `--kbox-port 8766` to
`--cpu` to get KernelBox's compiler tools too.

When the launcher is ready, it prints a `CX_CONFIG=...` line, and with a GPU a `CX_GPU=...`
line too. Paste them into a second terminal on the same machine, in the same checkout. They
stay valid across restarts with the same `--port` and `--data`.

```sh
uv run cx.py --config "$CX_CONFIG" status
uv run cx.py --config "$CX_CONFIG" --studio call list_kernels '{"limit":3}'
uv run cx.py --config "$CX_CONFIG" --studio call sass_check '{"arch":"sm_89","text":"FFMA R0, R1, R2, R3;"}'
```

Look for `all_exact` in the last reply. None of this uses a GPU. If you prepared for offline
use, write `uv run --offline` in these commands.

With KernelBox running, you can disassemble a small CUDA kernel, which works without a GPU:

```sh
uv run cx.py --config "$CX_CONFIG" --kbox call disassemble_kernel @examples/disassemble.json
```

On a GPU server, this runs a kernel that doubles 16 numbers. Look for `0, 2, 4, …, 30` in
`outputs[0].values`.

```sh
uv run cx.py --config "$CX_CONFIG" --kbox --boundary local --gpu-type "$CX_GPU" \
  call run_cubin @examples/scale.json
```

To connect your own agent, print the MCP settings and copy what you need from `mcpServers`,
or use `config --for` as in [Connect your agent](clients.md#connect-your-agent). Add
`--boundary local --gpu-type "$CX_GPU"` before `config` to let the agent use the GPU. Start
the launcher before the agent, or reconnect the server afterwards (`/mcp` in Claude Code).

```sh
uv run cx.py --config "$CX_CONFIG" config
```

## Pass a cubin to KernelBox

A cubin is the binary `nvcc` builds for one GPU architecture. Sending KernelBox a cubin
instead of source is handy if you build with your own toolchain, or if your container can't
sandbox the compiler. With KernelBox running as [above](#use-the-local-cli-and-mcp-server)
and `$CUDA_HOME/bin` first on your `PATH`, this compiles [scale.json](../examples/scale.json)'s kernel for an L4 and analyzes it
without a GPU:

```sh
uv run examples/scale_cubin.py --arch sm_89 |
  uv run cx.py --config "$CX_CONFIG" --kbox call sass_analyze -
```

Look for the global store (`STG`) in the instruction list. To run it on a GPU, add
`--launch`, which includes the grid, arguments and outputs:

```sh
uv run examples/scale_cubin.py --arch sm_89 --launch |
  uv run cx.py --config "$CX_CONFIG" --kbox --boundary local --gpu-type "$CX_GPU" call run_cubin -
```

For another card, use the architecture `local.py --gpu` printed, such as `sm_120a` for an
RTX PRO 6000.

## Use Modal GPUs

If you have a [Modal deployment](modal.md), you can keep the IDE and your projects on your
computer and send the GPU work to your Modal account. A Mac, which also compiles there, finds
the record by itself. Elsewhere, or to choose among several, pass the private
`cudaexplorer.json` the installer wrote (it must be yours, with mode `600`) and pick a card:

```sh
uv run local.py --modal /path/to/cudaexplorer.json --gpu-type L4 \
  --data "$HOME/cuda-modal-projects"
```

The separate `--data` directory gives you a starter built for the L4, so use a new one if you
switch cards. GPU jobs run on Modal and cost money there. The `CX_CONFIG` and `CX_GPU` lines
work as [above](#use-the-local-cli-and-mcp-server), with `--boundary modal` instead of
`--boundary local`. For KernelBox, pass the installation file itself to `cx.py --config`.

## Troubleshooting

| Problem | What to do |
| --- | --- |
| A port is busy | Pick others with `--port 8864 --viewer-port 8865`, plus `--kbox-port 8866` if you use KernelBox, and a separate `--data` for each running copy. |
| The launcher can't find CUDA on Linux | [Install 13.5.37](#install-cuda-13537), or use `uv run local.py --viewer` without it. |
| A Mac can't reach Modal | Check your connection, and sign in again with `uv run deploy.py login`. `rm .local/remote-tools.json` deploys the compiler tools again on the next start. |
| The toolkit check refuses your CUDA or lists `MIXED` versions | [Install 13.5.37](#install-cuda-13537) and point `CUDA_HOME` at it. If a line names a setting such as `NVCC_APPEND_FLAGS`, unset it. Check that no older CUDA is on your library path. |
| `nvcc` can't preprocess `cuda_runtime.h` | Install the CUDA development headers and a supported C++ compiler. `echo '#include <cuda_runtime.h>' \| nvcc --preprocess --x cu - >/dev/null` shows the error. |
| A setup step or service stops with code -9 or 137 | It ran out of memory, often because of a container limit. `CARGO_BUILD_JOBS=1` helps with the native build, and `VIEWER_MEMORY_MAX=4G` caps the viewer. |
| uv can't find packages offline | Run the matching `--prepare` command online, with the same account and checkout. |
| The first example doesn't build | The IDE starts anyway and tries again next time. Run with `--verbose` to see why. |
| `401 not_this_account` over SSH | Use [`python3 local.py --ssh your-server`](#open-the-linux-ui-over-ssh) on your laptop. |
| The GPU is out of memory | Check `nvidia-smi` for other processes, then [keep fewer idle workers](#share-a-gpu). |
| A source request says `cannot jail or limit` | Send [a prebuilt cubin](#pass-a-cubin-to-kernelbox) or use a host with [Landlock](#landlock). |
| The worker build can't find `cudaProfiler.h` | Install `cuda-profiler-api-13-5` and check `CUDA_HOME`. |
| Timing works but profiling fails | Install Nsight Compute, or set `KBOX_NCU_BIN` to `ncu`. Your account also needs the GPU performance counters (`RmProfilingAdminOnly: 0` in `/proc/driver/nvidia/params`). |

### Check the installation in a disposable browser

Install Chromium once with
`uv run --python 3.12 --with playwright==1.60.0 playwright install chromium`. Then, with
`uv run local.py --editor` running, `uv run tests/editor.py` tests the editor, and with
`uv run local.py --viewer` running, `uv run tests/viewer.py` tests the viewer (add
`--assembly` if you started it with `--sass`). On Linux with CUDA, `uv run tests/studio.py`
starts its own IDE and tests it, and `uv run tests/pair.py` tests a
[paired folder](studio.md#work-in-a-folder-with-your-editor-or-an-agent). On Ubuntu 26.04,
set `PLAYWRIGHT_HOST_PLATFORM_OVERRIDE=ubuntu24.04-x64` if Playwright says Chromium is
unsupported.
