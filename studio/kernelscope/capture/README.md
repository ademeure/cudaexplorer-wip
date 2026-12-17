# kscope_capture

Send the kernels your Python DSL builds to CUDA Explorer, so you can read them
from the Python line down to the SASS row. Triton, CuTe DSL
(`nvidia-cutlass-dsl`) and cuTile (`cuda-tile`) are hooked automatically; any
other cubin can be pushed by hand.

Each fresh build becomes one **import bundle**: the cubin exactly as the DSL
built it, the Python files its line table names (as they were at build time),
the DSL's IR stages, the PTX and the launch facts. CUDA Explorer turns each
bundle into a new version of the kernel's artifact, so an open view follows
your rebuilds. The bundle's contract is the validator in
[`kscope_capture/bundle.py`](kscope_capture/bundle.py), which the serve runs
too, and the launch record's is
[`kscope_capture/launch_schema.py`](kscope_capture/launch_schema.py).

It also records how the kernel was **launched**: the first launch
of each captured cubin, with its parameter bytes exactly as the driver got
them, so CUDA Explorer can run the imported kernel on its own inputs. See
[Launches](#launches) below.

And it **loads an edit back**: a SASS edit made in CUDA Explorer runs in your
own program in place of the cubin the DSL built. See
[Load an edited kernel back into your program](#load-an-edited-kernel-back-into-your-program).

It never recompiles anything, needs no GPU to capture builds, and uses only
the standard library.

## Install

Where the DSL runs (your laptop, a GPU box, a container):

```sh
# from a checkout of CUDA Explorer
python3 -m pip install -e studio/kernelscope/capture
# or, into a uv-made environment, which has no pip
uv pip install --python /path/to/env/bin/python -e studio/kernelscope/capture
```

Use the `python3` that runs the DSL, so the package lands in its environment.

A person who installs nothing downloads the same package as one file, `kscope_capture.pyz`, from CUDA Explorer's guide
(`webui/dsl.html`) and runs `python kscope_capture.pyz run my_kernel.py`. After a change to the package, run
`python studio/kernelscope/capture/build_pyz.py` and commit the file and the page it writes.

## Watch a kernel live: the steps

The DSL runs wherever you like (a laptop, a GPU machine, a container), and the capture sends each build to a running
CUDA Explorer. Do this once:

1. **Start CUDA Explorer** where it will receive the builds. On Linux, `uv run local.py --cpu` (or `--gpu`) serves
   the studio at `http://127.0.0.1:8764`. To reach it from another machine, put it behind an HTTPS reverse proxy with
   a login, or forward the port over SSH; never expose the studio itself, because whoever reaches it can run code
   on its machine.

2. **Where the DSL runs, install the package into the SAME Python
   environment as the DSL** (the hooks live in that process), as in
   [Install](#install).

3. **Behind a proxy with a login, give the capture that login in a private
   file**, as one `user:password` line:

   ```sh
   mkdir -p ~/.config/kernelscope && chmod 700 ~/.config/kernelscope
   $EDITOR ~/.config/kernelscope/auth
   chmod 600 ~/.config/kernelscope/auth
   ```

4. **Point it at CUDA Explorer** (put these in your shell profile):

   ```sh
   export KSCOPE_URL="http://127.0.0.1:8764"          # the studio on this machine, or through an SSH tunnel
   # or, behind an HTTPS proxy:
   export KSCOPE_URL="https://<host>:<port>/<path>"
   export KSCOPE_AUTH=~/.config/kernelscope/auth
   export KSCOPE_PIN="<the certificate's SHA-256 fingerprint, for a self-signed certificate>"
   ```

   Plain http is allowed to loopback only, and a loopback studio needs no `KSCOPE_AUTH`. For a self-signed
   certificate, read the fingerprint with `openssl x509 -in cert.pem -noout -fingerprint -sha256`.

Then, each time:

5. **Run your script under the capture:**

   ```sh
   KSCOPE_VERBOSE=1 python -m kscope_capture run my_kernel.py args…
   ```

   It prints `hooked triton …` when the DSL loads and `sent <sha> to
   https://<ip>:<port>` for each fresh build. (Or add `import
   kscope_capture; kscope_capture.enable()` at the top of the script.)

6. **Open the kernel.** In the browser, open the same URL with a trailing
   `/` (a proxy asks for its login). The kernel is in the picker under
   its subject, `triton.<kernel>`, `cutedsl.<kernel>` or
   `cutile.<function>`; its artifact is `imp__<subject>` with every
   character other than letters, digits, `_` and `-` made `_`. You can also
   go straight to `…/lineinfo/#kernel=imp__triton_matmul_kernel.json`. The
   header badge says `imported · <DSL> <version> · <arch> · <time> from
   <host>`.

7. **Watch it.** Leave the page open with **follow** on (the button next to
   the badge; on by default). Edit the Python and run the script again. Each
   new build becomes a new version: the open view reloads in place, keeps
   your selected line and ladder tab, and shows a `rebuilt` banner with the
   row and register change and a **SASS diff vs previous** button. The same
   cubin again changes nothing.

What you see: the Python (read-only), the IR ladder (Triton's
`source/ttir/ttgir/llir`, CuTe DSL's `cute_mlir`, cuTile's Tile IR, then PTX
and SASS), cross-highlighted line by line; a per-Python-line table of SASS
rows and modelled cycles; and the SASS editor, which patches the imported
cubin like any other. Once the capture has recorded a launch of the kernel
(it does by default, see [Launches](#launches)), Run is enabled on the page.

Notes:

* **An RTX PRO 6000** (`sm_120a`): Triton and cuTile builds are
  `sm_120a` and import as they are.
* **No GPU** (a Mac, or a CPU box): compile for a target instead of the
  local GPU. CuTe DSL: `CUTE_DSL_ARCH=sm_100a`. Triton:
  `triton.compile(src, target=GPUTarget("cuda", 100, 32))`. On a machine
  where no DSL runs at all, `kscope-capture push kernel.cubin --subject …
  --source file.py` sends a cubin you already have.
* **CuTe DSL** kernels must go through `cute.compile` (see Per DSL below).
  nvidia-cutlass-dsl 4.5 and 4.8 are both tested.
* **Something went wrong?** Every failure is one `[kscope_capture]` line on
  stderr, and your script carries on. `HTTP 401` means the login in
  `KSCOPE_AUTH` is wrong; a certificate error means `KSCOPE_PIN` does not
  match (read it again, step 4); `refused the bundle at <stage>: <why>` is the
  serve's own reason.

## Run an imported kernel: the steps

CUDA Explorer runs an imported kernel by replaying one launch your program
really made (see [Launches](#launches) for how it is recorded). Set up steps
1-4 above once, then:

1. **Run the program once on a GPU the kernel can run on, with the capture
   on.** Launch recording is on by default (`KSCOPE_LAUNCH=first`: the first
   launch of each captured cubin):

   ```sh
   KSCOPE_VERBOSE=1 python -m kscope_capture run my_kernel.py args…
   ```

   Next to `sent <sha> …` for the build it prints `sent a launch of
   <symbol> (cupti, <n> B)`. A kernel built for another GPU cannot be
   recorded there (an `sm_100a` cubin needs a B200; an `sm_120a` one an RTX
   PRO 6000). To record one launch per problem shape, use
   `KSCOPE_LAUNCH=all` (at most 16 per kernel); `KSCOPE_LAUNCH_SYMBOL=<regex>`
   limits which kernels are recorded.

2. **Open the kernel** (step 6 above). With follow on, the page says
   `launch captured … this kernel can run now` and enables **run**,
   **time**, **SASS trace**, **profile** and **timeline**. Before a launch of
   the current build arrives, each verb says what it needs instead. Nothing
   reloads: a launch is not a new version.

3. **Pick the GPU** in the header: the one the launch was captured on, or
   any GPU of the same architecture (`sm_100a` = B200, `sm_120a` = RTX PRO
   6000). Then press **run**. The
   run fills the kernel's buffers from the plan (random data of the
   captured dtypes, integer contents as captured) and launches the captured
   grid, block, shared memory and cluster.

4. **Read the plan** in the Plan tab. It lists the launch it replays and one
   row per address in the parameter buffer: the parameter name, the
   captured allocation, the buffer the plan binds it to, and the alignment.
   Two cases stop a run and say why there:
   * a **pointer table** (a buffer that holds device addresses, such as a
     grouped GEMM's `ptr_A[]`): tick it and press [save acknowledgement] if
     the hits are a coincidence; otherwise the kernel cannot be replayed;
   * a **stale plan** (you rebuilt the kernel since its launch was
     captured): run the program again to capture a launch of the new build,
     then press [reset plan].

5. **Edit the SASS and compare.** In the SASS editor, set *after apply* to
   **run** (or **time**) and apply your edit. The run launches the imported
   cubin (side 0) and the edited one (side 1) on the same captured launch
   and inputs, and compares every output bit for bit. A no-op edit must
   compare identical; a real change shows how many elements differ.

What cannot run today, and says so: a launch whose parameter buffer holds
an address the capture could not size (`unmapped_pointer`); a cooperative
launch (`cooperative_param_bytes`); a launch whose replay needs more
launch parameters than the selected KernelBox server takes per step
(`param_rows_over_cap`: 256 on a server that advertises
`max_plan_step_params`, 64 on an older one). The CUDA trace verb (source
sub-expressions) never runs an import: there is no source build.

## Load an edited kernel back into your program

A SASS edit of an imported Triton or CuTe DSL kernel can run in your own
program, not only in CUDA Explorer's replay. The loader checks each cubin your
program is about to load. When its code is the code the edit was made on, the
edited cubin loads instead. Set up steps 1-4 above once, then:

1. **Edit the imported kernel's SASS** in CUDA Explorer, and wait until the
   edit's verification has passed. Only a verified edit is exported.

2. **Fetch the edit** as a load entry:

   ```sh
   kscope-capture pull triton.vadd_kernel      # the active patch; --patch N for another
   # wrote ./kscope_load/imp__triton_vadd_kernel (triton.vadd_kernel, patch p3)
   ```

   `pull` calls the serve's `load_export` op (`{name, patch_id?}`, also over
   MCP), which answers with the entry's manifest and its two files in base64.
   `--out DIR` picks the load directory (default `./kscope_load`). Pull several
   kernels' edits into one directory; pulling one again replaces it.

3. **Run your program with the loader on**, on a GPU of the kernel's arch:

   ```sh
   python -m kscope_capture run --load kscope_load my_script.py args…
   # or: KSCOPE_LOAD=kscope_load python -m kscope_capture run my_script.py args…
   # or, in the script: import kscope_capture; kscope_capture.enable(load="kscope_load")
   ```

   The first time the kernel loads, it prints `loaded the edited cubin of
   triton.vadd_kernel patch p3 (sha256 …) in place of the one this program
   built`. Capture can be on too, or off.

**What the loader decides**, for each cubin the program loads:

| The cubin | What happens |
|---|---|
| No entry names its kernels | It loads as built. An entry names a kernel by its symbol and, for Triton, by the compile choices that pick one build: the specialisation, the constexprs, `num_warps`, `num_ctas`, `num_stages`, `maxnreg` and `enable_fp_fusion`. A build of an edited kernel with other choices (another autotune config, another `BLOCK`) says so once. |
| Its code identity is the entry's base | The edited cubin loads in its place. |
| An entry names it, but its code differs | `kscope_capture.load.LoadMismatch` is raised, naming the kernel and what differs: its code, its parameter layout or buffer, its block, cluster or static shared memory, Triton's dynamic shared memory, or the GPU arch. The kernel never runs. Import the new build and edit it again. Two entries that both match also refuse. A build for another GPU arch is refused too, and so is a portable (`sm_100`) or family (`sm_100f`) build where the edit was made on an arch-specific one (`sm_100a`), so pull a separate edit for each target you run on. |
| It matches, but the driver would not run its SASS on this GPU | `LoadMismatch`, naming both, because the GPU would run other code than the edit. The driver runs an `sm_XYa` cubin's SASS only on sm_XY, an `sm_XYf` cubin's on its family, and a plain `sm_XY` cubin's on the same major version with a minor version at least its own (an `sm_80` cubin runs on sm_86). The loader asks the driver for the GPU's SM when one is present. |
| The loader cannot read it | While an entry of the DSL is loaded, a kernel whose binary the hook cannot read is refused with `LoadMismatch`, never run as built: a Triton kernel whose `kernel` is not a cubin's bytes, a CuTe DSL module that launches kernels but holds no binary the hook can read, holds a global of bytes whose value the hook cannot read, or launches an edited kernel that is not defined in exactly one binary the hook read, a compressed binary, a binary of several cubins one of which an entry names, or a CuTe DSL compiler backend other than `legacy` (`CUTE_DSL_COMPILER_BACKEND`), which never calls `Compiler.jit`. Each means a DSL version or setting the loader does not know. |

The **code identity** is what an edit depends on: the target the cubin was
built for (`sm_100`, `sm_100a` or `sm_100f`, as ptxas records it in
`.note.nv.tkinfo`, checked against `.nv.compat`); each kernel's `.text`
bytes and relocations (by symbol name), its parameter layout, its parameter
buffer in constant bank 0 (base and size), its block, cluster and static
shared memory; the device functions, constant data and global data the
kernels share, with their relocations, and where each global sits (its
section, offset and size); and for Triton the dynamic shared memory the launch
reserves. Debug sections are not part of it, so the line
info that CuTe DSL's capture forces does not matter. A cubin that records no
target is refused when its import names one, because the loader cannot tell
`sm_100` from `sm_100a` in it.

When it starts, the loader checks each entry: the manifest's shape, the
edited cubin's sha256 against the manifest, that the manifest's arch is the
base cubin's, and that the edited cubin keeps the base's arch, kernels,
parameter layout and buffer, block, cluster and static shared memory. A
directory it cannot use stops `run` with exit status 2 before the script
starts, and `enable(load=…)` raises `LoadError`. At exit it names each entry
that never loaded. `KSCOPE_LOAD` is read only by `python -m kscope_capture
run` and `enable()`.

Start the loader before the program loads its kernels. A Triton kernel that
already ran, and a CuTe DSL function compiled before the loader started, keep
the cubin they were built with. A Triton kernel compiled before the loader
started but not yet run is swapped at its first run. An edit loaded into a
process stays loaded until that process exits: `disable()` and a switch to
another load directory stop new swaps, but a kernel already loaded from an
edit keeps running it, and the capture keeps skipping its launches.

**Where the swap happens:**

* **Triton:** `CompiledKernel._init_handles`, which hands the cubin to the
  driver the first time a compiled kernel runs, for a fresh build and a cache
  hit alike. `kernel.asm["cubin"]` keeps the bytes Triton built, and
  `kernel.kernel` holds the bytes the driver got. Checked with Triton 3.7.1
  and 3.8.0.
* **CuTe DSL:** `Compiler.jit`, which builds the host code that loads the
  kernel binary, for `cute.compile` and direct `@cute.jit` calls alike, and
  `BaseDSL._build_jit_function`, where the TVM FFI function
  (`--enable-tvm-ffi`) exports the module again to the object file it runs.
  The binary in the module is swapped during those two steps only, so the
  compiled object's `ir_module`, CuTe DSL's JIT cache and its file cache keep
  the built cubin. The second step uses the edit the first one was built
  from, even when the loader is switched off in between. Checked with nvidia-cutlass-dsl 4.8.0. Not covered: a
  binary exported with `export_to_c` and loaded from that object file or
  library.
* **cuTile** is not covered.

With capture on as well, the capture still sends the cubin the DSL built. A
launch of a swapped kernel is not recorded, because it ran the edited cubin,
and the capture says so once.

**The load entry** (`kscope-load@1`) is a directory holding `manifest.json`
and `edited.cubin`. The manifest names the `subject`, `dsl` and `arch`; the
`base` code identity (`sm`, `arch`, and per kernel its `symbol`,
`text_sha256`, `reloc_sha256`, `params`, `param_cbank`, `param_bytes`,
`block`, `cluster` and `smem_static`, plus `shared_sha256`, and for Triton the
compile choices under `triton`); the `edited` cubin's `sha256` and `bytes`; and
under `kernelscope` the artifact `name`, `patch_id`, `version_id` and
`generation` it came from. `--load DIR` takes a directory of entries, or one
entry.

**Check it on a GPU.** `examples/load_vadd_triton.py` and
`examples/load_vadd_cute.py` are small real programs: a vector add that checks
itself against torch, times the kernel and prints one JSON line.
`--build-only --arch sm_100a` builds the GPU run's kernel with no GPU, so you
can capture and import it on a machine without a GPU. Build it with the same Triton or CuTe DSL
version the GPU has, or the loader refuses it (the code differs).
`load_vadd_cute.py --tvm-ffi` compiles the CuTe DSL kernel as a TVM FFI
function (it needs `apache-tvm-ffi`). Each GPU run also reports
`driver_images`: the cubin each kernel launch ran, as the CUDA driver itself
reports it through CUPTI (`examples/driver_images.py`, which never asks the
loader, and whose callbacks never call the driver). It records each image the
driver loaded into a context (its own image, after it picked a cubin from a
fatbin or compiled PTX), retires it when the module is unloaded or its context
destroyed, and names each launch by the one cubin, among the images then loaded
in its context, that defines the kernel CUPTI names for it. When several do,
the GPU's SM, asked after the run, picks among them. A launch names no cubin
when that leaves none or several, or when an image that could hold its kernel
also holds entries the recorder cannot read (compressed, or PTX). A CUDA graph
launch or a multi-device cooperative launch is recorded as one whose kernels
cannot be attributed. `examples/load_harness.py` is a KernelBox `run_harness`
test file that runs each program (the TVM FFI one when `tvm_ffi` imports) as
built, with the edit loaded, and changed (`--changed`, which the loader must
refuse). A program passes only when the GPU is the SM the edit was built for,
the edit is not the built cubin, every launch of its kernel succeeded and ran
the cubin it reported building in the built run and the edit in the loaded run,
no launch at all ran the built cubin in the loaded run and the driver never
loaded it there (nor the edit in the built run), and no launch was unnamed or
could not be attributed. A launch of another named kernel whose cubin is not
known (torch's own, say) cannot have run the edited kernel's code, so it does
not fail a run: it is counted as `other_launches`. The console ends with one
short summary line per program, and its last line is `{"loader_e2e": "pass"}`.

What the recorder cannot see, and so does not check:

* A compressed or PTX entry, in another loaded image, that defines the same kernel name. That
  image's readable cubins do not name the kernel, so it is not counted as a rival. This stays
  open because torch's own fatbins are compressed, and refusing every such image would fail
  every run.
* An image loaded before the recorder starts. That is why both programs start it before they
  import torch.
* Which GPU ran a launch, on a box with GPUs of different SMs: the SM that picks among one
  image's cubins is read once, at report time, from the current context's device.

## Tell it where to send

With no address, directory or load directory set, `python -m kscope_capture run my_kernel.py` sends nothing. It writes
each kernel as one `.tar.gz` into the current folder, with the kernel's first recorded launch in it, for **Import cubin**
in the New kernel dialog. With `KSCOPE_LAUNCH=all` each further launch gets a file of its own. The last lines name the
files, what they hold, and your home folder when its path is in them, because a bundle keeps the exact bytes your program
built, and the text of every file its line table names, CUDA headers too, and the versions of the tools that built it.
These files leave out the computer's name and the DSL's environment variables, but not a name or value that the files,
their paths or the compiler options hold themselves. A launch holds the GPU's name, the driver version, the kernel's
arguments and their bytes, each buffer's shape and how the kernel used it where the hooks tell, a few device addresses,
and the whole contents of integer and boolean buffers of up to 256 KiB each and 1 MiB in all (all of a sliced tensor,
and an output's contents from before the launch). Those can be private, such as token ids or weights packed into integers. Byte buffers (int8, uint8)
are never copied, nor any allocation that overlaps memory an argument passes as floating-point or as a view of another
type, nor a CuTe DSL tensor, whose extent only the allocator block around it shows. An integer tensor made over another
type's memory other than as a view (with `set_`, say) is copied as integers when no argument passes that memory as its
own type.
`KSCOPE_LAUNCH=off` leaves the launch out. With `KSCOPE_SINK` or `KSCOPE_URL` set, the bundles also name the computer
and the DSL's environment variables. The processes of one program, such as a run on several GPUs or a fork, share the
files they write in one run: a file another process wrote since the run started from the same files stays, launch and
all, and a process's other launch goes into a file beside it. A process that starts after another has written, or a file
system whose clock is coarser than the start, can still have one write the other's file anew. A run with
`KSCOPE_LAUNCH=off` never keeps such a file when it holds a launch. A file at a kernel's name that is not the tool's own,
one another program wrote since the run started or one that holds no bundle of that kernel, is never overwritten: the
bundle goes beside it as `<subject>.<cubin sha12>.2.tar.gz`, and the last lines say so.

| Variable | Meaning |
|---|---|
| `KSCOPE_URL` | The CUDA Explorer app, e.g. `http://127.0.0.1:8764`, or `https://host:port/<path>` through a proxy. `https` is required unless the host is loopback. No credentials in the URL. |
| `KSCOPE_AUTH` | A file holding a proxy's login: one `user:password` line, or `GW_USER=` / `GW_PASS=` lines. It must be `chmod 600`; it is read by path and never printed. |
| `KSCOPE_CA` | A certificate file to verify the server with, such as a proxy's self-signed `cert.pem`. The host name or IP is checked too. |
| `KSCOPE_PIN` | Instead of a CA: the SHA-256 fingerprint of the server certificate (hex, colons allowed). It is checked before anything is sent. `openssl x509 -in cert.pem -noout -fingerprint -sha256` prints it. |
| `KSCOPE_SINK` | A directory to write bundles into instead (wins over `KSCOPE_URL`). Each bundle is `<subject>.<cubin sha12>/`, each launch `<subject>.<cubin sha12>.launch.<record id12>/` (a `launch.json` and its `launch/<n>.bin`), both written atomically. |
| `KSCOPE_LOAD` | A load directory: run its edited cubins in place of the ones the program builds (`run --load DIR` wins). See [Load an edited kernel back into your program](#load-an-edited-kernel-back-into-your-program). |
| `KSCOPE_SUBJECT_SUFFIX` | Appended to every subject (`triton.matmul_kernel.<suffix>`), to keep experiments apart. |
| `KSCOPE_VERBOSE=1` | Say what was hooked and each bundle sent. |
| `KSCOPE_LAUNCH` | `first` (default): record the first launch of each captured cubin. `all`: every distinct launch configuration, at most 16 per kernel. `off`: none. |
| `KSCOPE_LAUNCH_SYMBOL` | A regex: record launches only of kernels whose symbol matches. |
| `KSCOPE_LAUNCH_MODE` | Force `cupti` or `stream_capture` (tests); by default CUPTI, with stream capture when CUPTI is taken. |
| `KSCOPE_HOST` | The host name a launch record carries (default: the machine's). |
| `KSCOPE_TIMEOUT` | Seconds per HTTP request (default 120). |
| `KSCOPE_FLUSH_TIMEOUT` | Seconds to wait at exit for bundles still being sent (default 60). |

## Three ways to turn it on

```sh
# 1. no code change: run your script under the capture
python -m kscope_capture run my_script.py args…
python -m kscope_capture run -m my.module args…

# 2. one line at the top of your script
import kscope_capture; kscope_capture.enable()

# 3. any cubin, by hand (sends before it returns; exit status 0 = sent)
kscope-capture push kernel.cubin --subject mine.gemm --source mm.py [--src-root DIR] \
    [--ptx k.ptx] [--ir ttgir=k.ttgir] [--dsl triton --dsl-version 3.8.0] \
    [--sink DIR | --out bundle.tar.gz]
```

`kscope-capture pull` and `run --load` run an edit back in your program
([below](#load-an-edited-kernel-back-into-your-program)).

`enable()` does not import any DSL. Each DSL is hooked when your program
first imports it (`kscope-capture hooks` lists which are installed).

`push` reads every file the cubin's line table names from its own path;
`--source` supplies a file's text when the path differs on this machine
(matched by full path, then by the one relative line-table path its path
ends in, then by the one with its file name; two that fit alike are refused). A build that writes its paths
relative, so that its bytes do not depend on where it ran, needs `--src-root
DIR` for each folder they start in (say, the build's output folder and its
source tree): `push` reads a relative path from the one folder that holds it,
and ships a placeholder that says why when none does, or when two hold
different files under it.

## What happens on a build

1. The hook gets the build: the cubin and what the DSL knows.
2. The bundle is made at once, while the source files are as they were
   built. A file the line table names but that cannot be read (deleted,
   moved, over the size caps) ships as a one-line placeholder saying why, and
   you get one warning. The SASS still shows.
3. The bundle is sent on a background thread, so a slow or dead CUDA Explorer
   never slows your program. A cubin sent once is not sent again by the same
   process.

A capture never raises into your program. A failure is one warning per
kernel on stderr, prefixed `[kscope_capture]`, with no secret in it.

## Per DSL

**Triton.** The public `triton.knobs.compilation.listener` sees every build,
the JIT's included, with its cache files: `.source`, `.ttir`, `.ttgir`,
`.llir` (the IR ladder), `.ptx` and `.cubin`. The bundle records the JIT's
specialisation (`tt.divisibility`…), the constexprs and the hidden scratch
parameters. A listener you set before still runs. Autotuning builds one
cubin per config, and each becomes a version.

Triton's cache key ignores the source *path*. If you move a file, a cache hit
can carry a line table naming the old path; that file then ships as a
placeholder. Clear `TRITON_CACHE_DIR` to rebuild.

**CuTe DSL.** There is no public hook, so `cute.compile` is wrapped (every
form of it: `cute.compile(...)`, `cute.compile[...](...)`). For that one
compile it turns line info on and keeps the PTX, the cubin and the
`ir-debug` MLIR in a private temp directory, then puts every setting back.
Line info changes only debug sections: the kernel's code is byte-identical
with and without it (checked by `tests/test_capture.py`). The compiled
object you get back is the same as without the capture. Block, cluster and
dynamic shared memory come from the MLIR's launch facts.

Not captured: a `@cute.jit` function you call directly without
`cute.compile` (its JIT cache would have to be switched off). Compile it
with `cute.compile` to see it.

**cuTile.** `cuda.tile._compile.compile_tile` is wrapped (when `cuda.tile`
is imported), which covers both `ct.launch` (the JIT) and `export_kernel`. It is a private function, tested
with cuda-tile 1.6. If a later version removes it, the capture says so once
and watches the compiler's temp directory (`CUDA_TILE_TEMP_DIR`) instead;
that fallback misses builds served from cuTile's disk cache. Line info is
always on, and the Tile IR text comes out of the cubin itself.

**Anything else.** `kscope-capture push`, with `--dsl other`.

## Launches

CUDA Explorer runs an imported kernel by **replaying one real launch**: the
kernel's whole parameter buffer as the DSL passed it, byte for byte, with
only the 8-byte words that held a device address re-pointed at its own
buffers (a plain pointer, or a CUtensorMap's address field). Grid, block,
dynamic shared memory and cluster are the captured ones. Nothing is
re-encoded from the DSL. The record is `lineinfo-split/import-launch@1`
and `kscope_capture.launch_schema.validate_launch` is its
one validator, shared with the serve.

**How it is recorded.** A CUPTI driver-API callback (through `ctypes`, no
native code) sees each launch of a kernel from a cubin this process captured
and copies what the driver is about to receive. Torch's own kernels are
never recorded. The callback reads host memory only and calls no CUDA
function; your launch runs untouched, on your stream, the first (compiling)
call included. Everything that needs the GPU runs after the call returns:

* **the pointer map:** each 8-aligned parameter word that lies inside a known
  allocation (your call's tensors, a torch caching-allocator block, a driver
  allocation) becomes a patch `{at, buffer, offset}`. Two views of one
  tensor share one buffer; a pointer into the middle keeps its offset; the
  captured alignment is kept. A word that is a device address the capture
  cannot size (managed or host memory, a freed block) is listed as
  `unresolved`, and CUDA Explorer will not run it.
* **pointer tables:** every buffer a patch points into is scanned for words
  that are live device addresses (a grouped GEMM's `ptr_A[]`). A hit is
  listed in `pointer_tables`; CUDA Explorer refuses to run until you say it is
  a coincidence (`[param_bytes] not_pointer_tables`).
* **roles and content:** your call's buffers are digested before and after
  the call (`read` / `written`; one only the launch shows is `unknown`), and
  integer or bool buffers of at most 256 KiB (1 MiB in all) ship their
  pre-call bytes (index and offset arrays). Not int8 or uint8 buffers, nor one
  whose allocation overlaps an argument of another type, nor one whose extent
  is unknown (sized by its allocator block or driver allocation, as a CuTe DSL
  tensor is): those ship only their geometry, and the pointer-table scan above
  reads such a buffer over its whole block, recording only the offsets of the
  words that look like addresses.

That costs one synchronize and one copy (or digest) of your call's buffers,
once per recorded launch. With the default `first` policy the capture then
unsubscribes from CUPTI until a new cubin appears.

**Which call is recorded, and how buffers are named:**

| DSL | Wrapped | Buffer names from |
|---|---|---|
| Triton | `JITFunction.run` (`kernel[grid](…)`) | the kernel's signature; torch tensors, a `TensorDescriptor`'s `base` |
| CuTe DSL | the compiled object's `__call__` | the `@cute.jit` signature; `from_dlpack` tensors and `make_ptr` pointers (the size comes from the allocator, so their contents never ship) |
| cuTile | `cuda.tile.launch` | the kernel's signature and the `args` tuple |
| anything else | nothing | `alloc_<n>`, roles `unknown` |

If a wrapper breaks (a DSL release changes its internals), CUPTI still
records the launch; the buffers are then named `alloc_<n>` and their roles
are `unknown`.

**When CUPTI is taken.** CUPTI allows one subscriber, and nsys, ncu and
`torch.profiler` each take it. The capture then says so once and records by
**stream capture**: the call runs once on a private stream in capture mode
(nothing executes) and once for real. That needs a call whose stream the
capture can choose: Triton (torch's current stream), cuTile
(`ct.launch(stream, …)`), and CuTe DSL functions that take a `CUstream`
argument. A CuTe DSL call with no stream argument runs on the legacy stream;
its launch is then not recorded, and the capture says so. The reverse holds
too: while a launch is still pending the capture holds CUPTI, so a
`torch.profiler` started in that window loses its CUDA events.
`KSCOPE_LAUNCH=off` avoids both.

**Where launches go.** Over HTTPS, `POST <KSCOPE_URL>/api/import_launch`
with the same login and TLS rules as bundles; a launch is queued after its
bundle and retried while the serve is still importing that bundle. To a
directory, as `<subject>.<sha12>.launch.<id12>/`.

**Not recorded, by design:** pointers stored at a non-8-byte offset, and
pointers into memory outside every known allocation. A kernel that
keeps state across launches (counters, semaphores) replays from its
captured inputs only.

## Library files

Files under `site-packages/` or `dist-packages/` that the line table names
(`triton/language/standard.py`, …) ship as read-only library files, shown by
their package path. They are capped at 64 files and 4 MiB in all; beyond
that they ship as placeholders.

## Tests

The package's tests come with the KernelScope test suite. Those that need no GPU run with the rest of the CPU tests
(`uv run tests/extra.py`). The DSL hook tests need a Python with the DSLs installed, named by
`KSCOPE_DSL_PYTHON=/path/to/dsl-venv/bin/python`, and the launch recording tests need a CUDA device.
`examples/load_harness.py` is the end-to-end check of loading an edit back on a GPU through KernelBox's
`run_harness`.
