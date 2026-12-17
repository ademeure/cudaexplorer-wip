# The CUDA toolchain pin

**One constant decides the toolchain: `VERSION` in
[`core/rsi_core/toolkit.py`](../../../core/rsi_core/toolkit.py).**
Everything else reads it, most of it through
[`kerneltools/cuda_toolchain.py`](../../kerneltools/python/kerneltools/cuda_toolchain.py), which
re-exports it beside the verification hashes. The constant sits in its own stdlib-only module, so
the ptxas lookup that builds the dither and GPU-state kernels (`kerneltools/ptx_build.py`) reads
the same pin.

**The current pin is 13.5.37, the CUDA 13.5.0 release.** Every compiler component (local nvcc and
ptxas, the NVRTC that kernelbox preloads, the Modal slim images' wheels and the devel images' CUDA
13.5.0 base) is expected at this exact version, and `make cuda-verify` proves it by the recorded hashes and a codegen fingerprint.

**The ISA oracle is nvdisasm 13.5.37 too.** nvdisasm is pinned apart, at `ORACLE_VERSION` in
`core/rsi_core/toolkit.py`, because it moves with the evidence and not with the compilers: the
13.5 nvdisasm prints different listing text from 13.4's for every cubin (labels for nvinfo
`@srel` offsets, `EIATTR_UNKNOWN`), and the schemas, the corpus and their evidence have been
earned under 13.5.37 since 2026-11-13. The oracle stayed on 13.4.92 until it followed them on
2026-12-17. An nvdisasm found in another release's install yields to the oracle release's own
install (`toolkit.prefer_oracle`), and the images install it at the oracle's version. A machine
that keeps 13.4's nvdisasm as its oracle says so with `KG_ORACLE_BUILD=13.4.92`. cuobjdump
follows the compilers, because the older cuobjdump's `-elf` refuses a 13.5-built cubin.

The stress noise cubin also keeps the nvcc its pin was recorded on
(`kernelbox/stress/plan.py:PIN_NVCC_ROOT`), so a host that runs `kbox stress` keeps that
toolkit installed beside the pinned one.

## Bumping to a new CUDA

```bash
# 1. Install the new toolkit system-wide (that install IS the local compile
#    path -- see "Where NVRTC comes from" below).
# 2. Edit VERSION in core/rsi_core/toolkit.py (PTX_ISA and ORACLE_* move with the corpus, not
#    with the compilers), COMPONENT_VERSIONS for any wheel not numbered like the toolkit, and
#    EXPECTED_TOOL_SHA256 and EXPECTED_NVRTC_CUBIN_SHA256 in
#    studio/kerneltools/python/kerneltools/cuda_toolchain.py.  Nothing else -- do NOT add the
#    version to pyproject.toml (see below).
make -C studio/kernelbox check-cuda      # does the box actually have it? (2s)
make -C studio/kernelbox cuda-verify     # prove it, by hash (Error 97: a component went unchecked)
make -C studio/kernelbox smoke           # prove it by compiling
python -m kernelbox.deploy deploy --env <env>  # rebuild and redeploy the Modal images
```

Then run `cuda-verify` again **inside** a Modal container (see `cuda_toolchain.verify()`), because
local success proves nothing about the remote images.

## Why it needs to be one constant

A tree with several pins can run several toolchains at once with no error. This one once did: the
Modal compilers came from the base image tag, NVRTC (local and on Modal) came from `cuda-python`'s
wheel, and the local nvcc, schemas and oracle came from the system install, three different CUDA
releases in all. Every version banner looked fine. The divergence showed only in the artifacts,
because two NVRTC releases emit **different cubin bytes** for identical source at sm_120a.

## Where NVRTC comes from

`kernelbox.nvrtc` compiles through `from cuda.bindings import nvrtc`, and cuda-python resolves
that library through `cuda.pathfinder`, whose search order is **pip wheels first,
`$CUDA_PATH`/`$CUDA_HOME` last**. Left alone, whatever wheel happens to be in site-packages is
your compiler.

A dependency cannot fix that, because torch forbids it. A torch build pins its own
`nvidia-cuda-nvrtc` through `cuda-toolkit`, so an exact NVRTC pin in kernelbox's `pyproject.toml`
makes the environment unsatisfiable whenever torch was built for another CUDA. The pyproject
therefore asks only for the loose range `nvidia-cuda-nvrtc>=13,<14`.

**So the priority is inverted instead.** `cuda_toolchain.preload_system_nvrtc()`, called at
`import kernelbox`, `dlopen`s the system toolkit's `libnvrtc.so.<major>` (`$KBOX_CUDA_HOME`,
`$CUDA_PATH`, `$CUDA_HOME`, `/usr/local/cuda`, `/usr/local/cuda-<maj>.<min>`). pathfinder's own
`dlopen(soname, RTLD_NOLOAD)` step then adopts it and reports `was-already-loaded-from-elsewhere`,
and `ensure_nvrtc()`, called by `nvrtc.nvrtc_compile` before every compile, verifies the result.
The consequences:

- The pinned system toolkit install owns NVRTC beside nvcc and ptxas (with `nvdisasm` at
  `ORACLE_VERSION`). There is one instrument and one source of truth.
- pip resolves freely. torch keeps its own NVRTC wheels for its own use, and nothing has to agree
  with anything.
- A wrong compiler cannot be silent under strict pinning: `ensure_nvrtc()` asks cuda-python what
  actually loaded and raises `NvrtcMismatch`, naming the fixes.
- Standalone external installs are strict too, like every checkout, release and image. Only an
  explicit `KBOX_CUDA_STRICT=0` (ignored under `KG_TOOLKIT_EPOCH`) asks for best effort. Then
  `find_system_nvrtc()` may preload the newest system `libnvrtc.so.*` of another major.minor when
  no pinned NVRTC wheel is installed, `ensure_nvrtc()` warns instead of raising `NvrtcMismatch`,
  and `rsi_core.toolkit.prefer_oracle()` falls back to the host's installed `nvdisasm` when the
  oracle release is absent (`rsi_core.toolkit.cuda_best_effort`).
- Wheel-only environments (containers with no toolkit, and the Modal images) still work. With no
  system library to adopt, the wheel is used, and it is verified the same way. That is why
  `modal_shared._pin_cuda_python_nvrtc` exists and must run after every layer that installs
  cuda-python.

The system library and the wheel of the same release compile to the same cubin bytes, while a
wheel of another release does not. The fingerprint compile gives the same result from any working
directory, because its program name is absolute on purpose: with a relative one,
`--generate-line-info` bakes the working directory into the cubin and the identity hash becomes
specific to one checkout.

### Why the preload happens at `import kernelbox`, not at first compile

Both libraries can be resident at once in the same global ELF scope, because torch publishes its
own under the supported `TORCH_USE_RTLD_GLOBAL=1`, and then **load order decides**. This was
measured:

| | torch imported first | kernelbox imported first |
|---|---|---|
| default torch import | pinned system NVRTC | pinned system NVRTC |
| `TORCH_USE_RTLD_GLOBAL=1` | torch's NVRTC (refused in strict mode) | pinned system NVRTC |

`import kernelbox` therefore preloads (about 6 ms, with no cuda-python import, and a no-op where
there is no system CUDA), which puts every entry point through the package on the right side of
that table. `kernelbox.dev` imports torch, but the package `__init__` runs first. A hand-written
script that imports torch before kernelbox under `TORCH_USE_RTLD_GLOBAL=1` still fails **closed**,
and the message names that cause.

### No system CUDA at all (containers)

```bash
KBOX_NVRTC_SOURCE=wheel make -C studio/kernelbox setup
```

`check-cuda` skips the system probe, setup runs `cuda-pin` after installing so that the wheel IS
the pin, and `smoke` verifies it (nvdisasm is advisory there, because a box without a toolkit has
none, and the SASS tools already fail closed). `KBOX_SKIP_CUDA_CHECK=1` is the other escape: it
provisions the Python side and downgrades `smoke` to advisory, and compiles keep refusing until
NVRTC matches.

## Where the version is spelled, and what keeps them honest

| Place | Role |
|---|---|
| `rsi_core.toolkit.VERSION` (re-exported as `cuda_toolchain.TOOLKIT_VERSION`) | **source of truth** |
| the system CUDA install | **the local compile path**; `ensure_nvrtc()` adopts it, `check-cuda` asserts it |
| `modal_shared._add_cuda_toolkit_slim` / `_pin_cuda_python_nvrtc` | import it (in the slim images the wheel IS the toolchain) |
| `Makefile` `check-cuda` / `cuda-verify` / `cuda-pin` / `cuda-version` / `smoke` | shell into it |
| `python/pyproject.toml` | must **not** repeat it, because an exact pin is unsatisfiable next to torch; it keeps the loose `>=13,<14` range so that a fallback library is available |
| `modal_shared.CUDA_BASE` (`nvidia/cuda:13.5.0-devel-ubuntu24.04`) | the devel images' base, whose own toolkit they run; `finish_cuda_base` fails their build unless its tools are the pins, so a new toolkit is a new tag here |

`EXPECTED_NVRTC_CUBIN_SHA256` is the NVRTC counterpart of `EXPECTED_TOOL_SHA256`. libnvrtc itself
cannot be hashed the way nvdisasm and ptxas are, because the system library and the wheel of one
release can be different files that compile identically. So the recorded artifact is the cubin
they emit for a fixed source with no headers, and `make smoke` checks it.

**An exact version does not pin the bytes.** NVIDIA has withdrawn a release channel before, and a
re-uploaded artifact under the same version would be a new instrument with the same name.
`EXPECTED_TOOL_SHA256` is the backstop: `cuda-verify` hashes what it finds, so such a change shows
up as a failure instead of passing silently. Record hashes for any new version, because the gate
fails if you don't.

Known gap, kept on purpose: the slim images' CCCL is versioned on its own
(`KBOX_CUDA_CCCL_VERSION`), and it is required, or nvcc cannot compile `cuda_fp16.h` and
`cuda_fp8.h`. The devel images run their base's own CCCL, `cuda_toolchain.CCCL_PIN`, and refuse
another.
