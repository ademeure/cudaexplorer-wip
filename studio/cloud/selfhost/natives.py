#!/usr/bin/env python3
"""Portable builds of CUDA Explorer's native binaries for the self-host bundle (docs/self-hosting.md,
"Build a bundle"). Each one needs glibc 2.28 or older, so the bundle runs on Ubuntu 20.04 and RHEL 8 too.

usage:
  uv run studio/cloud/selfhost/natives.py build --env ENV --out DIR [--sha S]
  uv run studio/cloud/selfhost/natives.py pack --out DIR
  uv run studio/cloud/selfhost/natives.py verify --out DIR --nvrtc-dir D --pinned-cuda-edit P
      [--sched-data D --arch A]

`build` runs one Modal CPU function (app kg-easy-deploy-natives, in the environment ENV) on a
manylinux_2_28 image pinned by digest, with the Rust toolchain that scripts/build_runtime.py pins.
From `git archive` of commit S (default HEAD) it builds cuda-edit, the native libraries of
scripts/native_libs.py (libcfgwalk.so, libstallwalk.so, libtracedec.so, libidwalk.so, libregflow.so,
libcudaparsers_ffi.so, libsassrw.so, libviewerstore.so, libtiming.so and the Rust scheduler's
libsass_sched_rs.so, which the scheduler loads while SASS_SCHED_RS is on), the nvdisasm fork server
of core/native/nvdisasm_forkserver (nvfs.so, nvdisasm_warm), the KernelBox worker (kbox_worker_daemon,
with an RPATH of $ORIGIN/../cuda/lib64, and the kbox CLI), the seed mix library (libkbox_seedmix.so),
kg-edge, the gateway in Rust, and zstd from its release tarball, linked against glibc like the rest.
It runs cudaparsers' and the native walks' cargo tests there too. It refuses, naming the step and its
log, unless every build and test passed and every binary needs glibc 2.28 or older. It writes DIR/natives-<sha12>.tar.gz
(deterministic: sorted entries, the commit's time, root ownership, gzip without a timestamp) with
MANIFEST.json at its root (each file by name: its path in the tarball, sha256, size and highest
GLIBC_ version, plus the build inputs), the same MANIFEST.json beside it, the tarball's sha256 in
DIR/natives-<sha12>.tar.gz.sha256, the build record DIR/build.json and each step's log in DIR/logs/.
`pack` checks and packs DIR again from build.json without building. The `sass` assembler is not built
here, because scripts/build_runtime.py --native already builds it static.

`verify` runs on a Linux x86-64 box and checks the set in DIR: the glibc versions by objdump,
byte-identical cuda-edit outputs over every tracked cubin and fatbin against a reference cuda-edit
(`make cuda-edit` on that box), that every native library (scripts/native_libs.py) and the seed mix
library load through the repo's own loaders, the fork server's smoke check, and the worker's
libraries in the release layout (`D` holds the NVRTC that layout puts in cuda/lib64).
"""
from __future__ import annotations

import argparse
import ast
import concurrent.futures
import gzip
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
for _p in (REPO / "core", REPO / "studio" / "kernelbox" / "python",
           REPO / "studio" / "kerneltools" / "python"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

APP_NAME = "kg-easy-deploy-natives"
GLIBC_CEILING = (2, 28)
# manylinux_2_28 (AlmaLinux 8, glibc 2.28, gcc-toolset-14), resolved with `crane digest` on
# 2026-10-20 from the tag latest; a single linux/amd64 manifest.
BASE_IMAGE = ("quay.io/pypa/manylinux_2_28_x86_64@sha256:"
              "1e7b8460ad8fb3fb0fbe1cd818845159ac896b4fd17452d56e892c291f3b97a8")
ZSTD = {"version": "1.5.7",
        "url": "https://github.com/facebook/zstd/releases/download/v1.5.7/zstd-1.5.7.tar.gz",
        # equal to the release's own zstd-1.5.7.tar.gz.sha256, and its .sig verified with the
        # Zstandard release key 4EF4 AC63 455F C9F4 545D 9B7D EF8F E995 28B5 2FFD (2026-10-20)
        "sha256": "eb33e51f49a15e023950cd7825ca74a4a2b43db8354825ac24fc1b7ee09e6fa3"}
# The worker's libcuda link stub. No CUDA wheel ships one, so it comes from NVIDIA's cuda_cudart
# redist archive of the same version (sha256 from redistrib_13.5.0.json).
CUDART_REDIST = {
    "13.5.37": {"url": "https://developer.download.nvidia.com/compute/cuda/redist/cuda_cudart/"
                       "linux-x86_64/cuda_cudart-linux-x86_64-13.5.37-archive.tar.xz",
                "sha256": "26ca1b8963ce1b73e0e77113c711730545cacaaee7233c0526477d96d4c621fe"}}
# sha256 of each x86_64 wheel the build reads, by requirement (pypi.org and pypi.nvidia.com serve
# the same files). cuda.h comes from the runtime, nvrtc.h and libnvrtc from nvrtc, and
# cudaProfiler.h from profiler-api, which pin_requirements() does not list; nvdisasm and cuobjdump
# only let cudaparsers' tests that need them run.
WHEEL_SHA256 = {
    "nvidia-cuda-runtime==13.5.37":
        "df2b79a8852f10d1fef8c848489c49eebb5754051bf870202a862831412b179d",
    "nvidia-cuda-nvrtc==13.5.37":
        "86b4d68058807988b7d9af5b44917a0601e9c337f35ccd657bfb3c759ff8d8bc",
    "nvidia-cuda-profiler-api==13.5.25":
        "1b4c77ff668bdb7bc55331b0b3fb853d3cd13810b19a1b77648e71d11cd360f9",
    "nvidia-cuda-cuobjdump==13.5.37":
        "38780fee50863252a0b8926357faa91615ca1c8346490563f33a06100cd73f58",
    "nvidia-cuda-nvdisasm==13.5.37":
        "d3fdbdd49fa53e2e4aacd3db8259d052bd2b049ececdcb69e92e083c6728e7ca",
}
WHEEL_PKGS = ("nvidia-cuda-runtime", "nvidia-cuda-nvrtc", "nvidia-cuda-profiler-api",
              "nvidia-cuda-nvdisasm", "nvidia-cuda-cuobjdump")
# The nvdisasm the build reads. It only lets cudaparsers' tests run, so it is fixed here and a KG_ORACLE_BUILD or
# KG_TOOLKIT_EPOCH in the building shell never moves the natives' inputs. It is the oracle a self-hosted release
# installs (rsi_core.toolkit.ORACLE_VERSION, which build_bundle.nvidia_pins locks), CUDA 13.5 throughout.
NVDISASM_PIN = "nvidia-cuda-nvdisasm==13.5.37"
# What `git archive <sha>` takes: only the native sources and their build files. Of the Rust scheduler's folder
# that is the workspace's two manifests and its crates, which is all the library's stamp reads
# (sched_rs_bridge.workspace_stamp), so a change to the folder's bridge_checks.py alone needs no natives build.
SOURCE_PATHS = ("cudaparsers", "sass-isa/native", "sass-isa/sched_rs/Cargo.toml", "sass-isa/sched_rs/Cargo.lock",
                "sass-isa/sched_rs/crates", "core/native/idwalk",
                "studio/kernelscope/native/tracedec",
                "core/native/nvdisasm_forkserver",
                "studio/kernelbox/Makefile", "studio/kernelbox/src", "studio/kernelbox/tools/kbox.c",
                "studio/kernelbox/tools/kbox_worker_daemon.c",
                "studio/kernelbox/tools/kbox_protocol.h",
                "studio/kernelbox/tools/kbox_protocol_gen.h",
                "studio/kerneltools/Makefile", "studio/kerneltools/src", "studio/gateway/kg-edge")
WORKER_RPATH = "$ORIGIN/../cuda/lib64"
# The Modal function's timeout; the steps share it less 300 s for unpacking and returning.
FUNCTION_TIMEOUT = 3600
# The libraries a shipped binary may need: glibc's own, libgcc_s (Rust), and the worker's
# libcuda (the driver's) and libnvrtc (the release's cuda/lib64).
ALLOWED_NEEDED = frozenset((
    "libc.so.6", "libm.so.6", "libdl.so.2", "libpthread.so.0", "librt.so.1",
    "ld-linux-x86-64.so.2", "libgcc_s.so.1", "libcuda.so.1", "libnvrtc.so.13"))
# verify's positive control: at most this share of the cuda-edit commands may be refused (the
# battery's own edge cases; the pinned build refused 6.3% of 5,453 on 2026-10-20)
MAX_REFUSED_SHARE = 0.15

# The build steps, run in this order under `bash -c` with `set -euo pipefail`, each from its
# directory under /work (src = the commit's tree). Every step runs even after one fails, so one
# run names every failure. The remaps keep build paths out of the bytes.
_RF = "--remap-path-prefix=/work/src=/src --remap-path-prefix=/work/cargo=/cargo"
STEPS = (
    ("toolchain", ".", "rustc -V; cargo -V; gcc --version | sed -n 1p; ld --version | sed -n 1p; "
                       "ldd --version | sed -n 1p; rpm -q glibc; cat /etc/redhat-release"),
    ("cuda-edit", "src/cudaparsers",
     f"RUSTFLAGS='{_RF}' cargo build --release --locked --bin cuda-edit"),
    ("cuda-edit-test", "src/cudaparsers",
     f"RUSTFLAGS='{_RF}' NVDISASM=/opt/kg/testbin/nvdisasm cargo test --release --locked"),
    ("cfgwalk", "src/sass-isa/native/cfgwalk",
     f"RUSTFLAGS='{_RF}' cargo build --release --locked --offline"),
    ("cfgwalk-test", "src/sass-isa/native/cfgwalk",
     f"RUSTFLAGS='{_RF}' cargo test --release --locked --offline"),
    ("stallwalk", "src/sass-isa/native/stallwalk",
     f"RUSTFLAGS='{_RF}' cargo build --release --locked --offline"),
    ("stallwalk-test", "src/sass-isa/native/stallwalk",
     f"RUSTFLAGS='{_RF}' cargo test --release --locked --offline"),
    # the other native libraries the Python loads by default (scripts/native_libs.py LIBS). cudaparsers-ffi
    # depends on the zstd crate, which this step downloads, pinned by its Cargo.lock, into /work/cargo, and whose
    # zstd-sys builds the zstd it vendors with gcc; sassrw (below) downloads its four crates the same way, and
    # the others depend on no crates.io crate
    ("tracedec", "src/studio/kernelscope/native/tracedec", f"RUSTFLAGS='{_RF}' cargo build --release --locked"),
    ("idwalk", "src/core/native/idwalk", f"RUSTFLAGS='{_RF}' cargo build --release --locked"),
    ("regflow", "src/sass-isa/native/regflow", f"RUSTFLAGS='{_RF}' cargo build --release --locked"),
    ("cudaparsers-ffi", "src/cudaparsers/ffi", f"RUSTFLAGS='{_RF}' cargo build --release --locked"),
    # sass_rw's classify and operand_roles, with four crates.io crates pinned by its Cargo.lock
    ("sassrw", "src/sass-isa/native/sassrw", f"RUSTFLAGS='{_RF}' cargo build --release --locked"),
    ("sassrw-test", "src/sass-isa/native/sassrw", f"RUSTFLAGS='{_RF}' cargo test --release --locked"),
    ("viewerstore", "src/sass-isa/native/viewerstore", f"RUSTFLAGS='{_RF}' cargo build --release --locked"),
    ("timing", "src/sass-isa/native/timing", f"RUSTFLAGS='{_RF}' cargo build --release --locked"),
    # the Rust scheduler's library, one package of its workspace, with the crates.io crates its Cargo.lock pins,
    # downloaded as sassrw's are. The library embeds a stamp of the workspace's sources, and the bridge refuses one
    # whose stamp is not the release tree's (sched_rs_bridge.workspace_stamp), so it is built from this same commit.
    ("sched-rs", "src/sass-isa/sched_rs", f"RUSTFLAGS='{_RF}' cargo build --release --locked -p sass-sched-ffi"),
    # the gateway in Rust, which proxy.py execs from beside itself (studio/gateway/README.md)
    ("kg-edge", "src/studio/gateway/kg-edge", f"RUSTFLAGS='{_RF}' cargo build --release --locked"),
    ("forkserver", "src/core/native/nvdisasm_forkserver", "CC=gcc bash build.sh"),
    ("seedmix", "src/studio/kerneltools", "make seedmix CC=gcc"),
    # make reads $$ as $, and the single quotes keep the recipe's shell from expanding $ORIGIN;
    # DT_RPATH (not RUNPATH), so the release's pinned NVRTC wins over a host LD_LIBRARY_PATH
    ("worker", "src/studio/kernelbox",
     "make build/tools/kbox build/tools/kbox_worker_daemon CC=gcc CUDA_HOME=/opt/kg/cuda "
     "\"LDFLAGS=-L/opt/kg/cuda/lib64 -L/opt/kg/cuda/lib64/stubs -Wl,--disable-new-dtags "
     "-Wl,-rpath,'\\$\\$ORIGIN/../cuda/lib64' -lcuda -lnvrtc -ldl\"\n"
     "readelf -d build/tools/kbox_worker_daemon | grep -F '(RPATH)' | grep -qF "
     "'[$ORIGIN/../cuda/lib64]' || { echo 'the worker has no $ORIGIN RPATH'; exit 1; }"),
    ("zstd", ".",
     f"rm -rf zstd && mkdir zstd && tar -xzf /opt/kg/inputs/zstd-{ZSTD['version']}.tar.gz -C zstd\n"
     # linked against the image's glibc 2.28, not statically: a static glibc would bind the bundle to
     # the LGPL's terms for redistributing it
     f"make -C zstd/zstd-{ZSTD['version']}/programs -j8 zstd-release CC=gcc "
     "HAVE_ZLIB=0 HAVE_LZMA=0 HAVE_LZ4=0\n"
     f"z=zstd/zstd-{ZSTD['version']}/programs/zstd\n"
     "$z -V; head -c 4000000 /dev/urandom > r; $z -q -19 r -o r.zst; $z -q -d r.zst -o r2; cmp r r2"),
)
# Release layout path -> its build output under /work.
COLLECT = {
    "bin/cuda-edit": "src/cudaparsers/target/release/cuda-edit",
    "bin/kbox_worker_daemon": "src/studio/kernelbox/build/tools/kbox_worker_daemon",
    "bin/kbox": "src/studio/kernelbox/build/tools/kbox",
    "bin/zstd": f"zstd/zstd-{ZSTD['version']}/programs/zstd",
    "bin/kg-edge": "src/studio/gateway/kg-edge/target/release/kg-edge",
    # one directory, as NVDISASM_WARM names it (rsi_core.nvdisasm.forkserver_dir)
    "forkserver/nvfs.so": "src/core/native/nvdisasm_forkserver/nvfs.so",
    "forkserver/nvdisasm_warm": "src/core/native/nvdisasm_forkserver/nvdisasm_warm",
    "lib/libcfgwalk.so": "src/sass-isa/native/cfgwalk/target/release/libcfgwalk.so",
    "lib/libstallwalk.so": "src/sass-isa/native/stallwalk/target/release/libstallwalk.so",
    "lib/libtracedec.so": "src/studio/kernelscope/native/tracedec/target/release/libtracedec.so",
    "lib/libidwalk.so": "src/core/native/idwalk/target/release/libidwalk.so",
    "lib/libregflow.so": "src/sass-isa/native/regflow/target/release/libregflow.so",
    "lib/libcudaparsers_ffi.so": "src/cudaparsers/ffi/target/release/libcudaparsers_ffi.so",
    "lib/libsassrw.so": "src/sass-isa/native/sassrw/target/release/libsassrw.so",
    "lib/libviewerstore.so": "src/sass-isa/native/viewerstore/target/release/libviewerstore.so",
    "lib/libtiming.so": "src/sass-isa/native/timing/target/release/libtiming.so",
    "lib/libsass_sched_rs.so": "src/sass-isa/sched_rs/target/release/libsass_sched_rs.so",
    "lib/libkbox_seedmix.so": "src/studio/kerneltools/build/lib/libkbox_seedmix.so",
}


class Refused(SystemExit):
    """The producer's refusal: the message names what failed."""


def _git(*args: str, binary: bool = False):
    out = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, check=True).stdout
    return out if binary else out.decode().strip()


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# the Rust components the build installs, by their names in scripts/build_runtime.py's DOWNLOADS
RUST_COMPONENTS = ("rustc", "cargo", "rust-std")


def _rust_pins() -> dict:
    """The Rust toolchain scripts/build_runtime.py pins, read by AST so its import never runs: the release and its
    archives {stem: [url, sha256]} for rustc, cargo and the GNU target's standard library. One pin for the assembler
    and this build."""
    tree = ast.parse((REPO / "scripts" / "build_runtime.py").read_text())
    ns: dict = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            name = getattr(node.targets[0], "id", None)
            if name in ("RUST", "GNU", "MUSL", "ZIG", "RUST_DIST", "ZIG_WHEEL", "DOWNLOADS"):
                ns[name] = eval(compile(ast.Expression(node.value), "build_runtime.py", "eval"), {}, ns)
    if "DOWNLOADS" not in ns or "RUST" not in ns:
        raise Refused("scripts/build_runtime.py no longer defines RUST and DOWNLOADS: update natives.py")
    want = [f"{c}-{ns['RUST']}-{ns['GNU']}" for c in RUST_COMPONENTS]
    got = {stem: [url, digest] for stem, url, digest in ns["DOWNLOADS"] if stem in want}
    if set(got) != set(want):
        raise Refused(f"scripts/build_runtime.py pins no {sorted(set(want) - set(got))}")
    return {"rust": ns["RUST"], "archives": got}


def _wheel_requirements() -> list:
    """`pkg==ver --hash=sha256:...` lines for the wheels the build reads, at the pinned toolkit."""
    from kerneltools import cuda_toolchain as tc
    pins = {r.split("==")[0]: r for r in tc.pin_requirements()}
    pins["nvidia-cuda-nvdisasm"] = NVDISASM_PIN
    reqs = []
    for pkg in WHEEL_PKGS:
        # profiler-api is not in the pin list (nothing at run time needs it): its own version
        req = pins.get(pkg, f"{pkg}=={tc.package_version(pkg)}")
        sha = WHEEL_SHA256.get(req)
        if not sha:
            raise Refused(f"no sha256 is pinned for {req}: add it to WHEEL_SHA256 "
                          "(the file's sha256 on pypi.org)")
        reqs.append(f"{req} --hash=sha256:{sha}")
    return reqs


def recipe_sha256() -> str:
    """One hash of what shapes the binaries besides the sources: this file (its image, steps,
    collected outputs and remote build), the Rust pins and the wheels at the pinned toolkit. build_bundle.py runs `natives.py recipe` from the shipped commit's own tree
    and refuses a set whose MANIFEST.json carries another one."""
    return _sha256_bytes(json.dumps({"natives.py": _sha256(Path(__file__)), "rust": _rust_pins(),
                                     "wheels": _wheel_requirements()}, sort_keys=True).encode())


def _image_commands(rust_pins: dict, reqs: list) -> list:
    """The image's build steps after the base: Rust and the
    pinned inputs, each checked by sha256 before anything in it runs."""
    from kerneltools import cuda_toolchain as tc
    cudart = CUDART_REDIST.get(tc.TOOLKIT_VERSION)
    if cudart is None:
        raise Refused(f"no cuda_cudart redist archive is pinned for {tc.TOOLKIT_VERSION}")
    # each component's archive checked, then installed by its own install.sh
    rust = "set -euo pipefail; T=/opt/kg/rust-dl; mkdir -p $T; " + "".join(
        f"curl -sSfL -o $T/{stem}.tar.xz {url}; echo '{digest}  '$T/{stem}.tar.xz | sha256sum -c -; "
        f"tar -xJf $T/{stem}.tar.xz -C $T; $T/{stem}/install.sh --prefix=/opt/kg/rust --disable-ldconfig; "
        for stem, (url, digest) in sorted(rust_pins["archives"].items())) + "rm -rf $T; /opt/kg/rust/bin/rustc -V"
    x = ("import zipfile,sys,glob; z=zipfile.ZipFile(glob.glob(sys.argv[1])[0]); "
         "open(sys.argv[3],'wb').write(z.read(sys.argv[2]))")
    w = "/opt/kg/inputs/wheels"
    inputs = " && ".join([
        "set -euo pipefail",
        "mkdir -p /opt/kg/inputs/wheels /opt/kg/cuda/include /opt/kg/cuda/lib64/stubs "
        "/opt/kg/testbin",
        "printf '%s\\n' " + " ".join(f"'{r}'" for r in reqs) + " > /opt/kg/inputs/req.txt",
        f"python -m pip download -q --no-deps --require-hashes --only-binary=:all: --dest {w} "
        f"--extra-index-url {tc.WHEEL_INDEX} -r /opt/kg/inputs/req.txt",
        f"X=\"{x}\"",
        f"python -c \"$X\" '{w}/nvidia_cuda_runtime-*.whl' nvidia/cu13/include/cuda.h "
        "/opt/kg/cuda/include/cuda.h",
        f"python -c \"$X\" '{w}/nvidia_cuda_profiler_api-*.whl' nvidia/cu13/include/cudaProfiler.h "
        "/opt/kg/cuda/include/cudaProfiler.h",
        f"python -c \"$X\" '{w}/nvidia_cuda_nvrtc-*.whl' nvidia/cu13/include/nvrtc.h "
        "/opt/kg/cuda/include/nvrtc.h",
        f"python -c \"$X\" '{w}/nvidia_cuda_nvrtc-*.whl' nvidia/cu13/lib/libnvrtc.so.13 "
        "/opt/kg/cuda/lib64/libnvrtc.so.13",
        "ln -sf libnvrtc.so.13 /opt/kg/cuda/lib64/libnvrtc.so",
        f"python -c \"$X\" '{w}/nvidia_cuda_nvdisasm-*.whl' nvidia/cu13/bin/nvdisasm "
        "/opt/kg/testbin/nvdisasm",
        f"python -c \"$X\" '{w}/nvidia_cuda_cuobjdump-*.whl' nvidia/cu13/bin/cuobjdump "
        "/opt/kg/testbin/cuobjdump",
        "chmod 0755 /opt/kg/testbin/nvdisasm /opt/kg/testbin/cuobjdump",
        f"curl -sSfL -o /opt/kg/inputs/cudart.tar.xz {cudart['url']}",
        f"echo '{cudart['sha256']}  /opt/kg/inputs/cudart.tar.xz' | sha256sum -c -",
        "tar -xJf /opt/kg/inputs/cudart.tar.xz -C /opt/kg/inputs --wildcards '*/lib/stubs/libcuda.so'",
        "mv /opt/kg/inputs/cuda_cudart-*/lib/stubs/libcuda.so /opt/kg/cuda/lib64/stubs/libcuda.so",
        f"curl -sSfL -o /opt/kg/inputs/zstd-{ZSTD['version']}.tar.gz {ZSTD['url']}",
        f"echo '{ZSTD['sha256']}  /opt/kg/inputs/zstd-{ZSTD['version']}.tar.gz' | sha256sum -c -",
        "sha256sum /opt/kg/cuda/include/* /opt/kg/cuda/lib64/libnvrtc.so.13 "
        "/opt/kg/cuda/lib64/stubs/libcuda.so /opt/kg/testbin/*",
    ])
    return [rust, inputs]


def _remote_build(src_tar: bytes, steps: list, collect: dict, budget: int) -> dict:
    """The container side: unpack the tree, run every step, return the logs and the outputs."""
    import io as _io
    import os as _os
    import subprocess as _sp
    import tarfile as _tar
    import time as _time
    w = "/work"
    for d in ("src", "cargo"):
        _os.makedirs(f"{w}/{d}", exist_ok=True)
    _tar.open(fileobj=_io.BytesIO(src_tar)).extractall(f"{w}/src", filter="tar")
    env = dict(_os.environ, PATH="/opt/kg/rust/bin:/opt/kg/testbin:" + _os.environ["PATH"],
               CARGO_HOME=f"{w}/cargo", CC="gcc", CARGO_TERM_COLOR="never",
               CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER="gcc", CARGO_INCREMENTAL="0")
    import signal as _sig
    results = []
    # every step shares one budget inside the function's timeout, so a slow step costs its
    # own log and the steps after it, never the logs already made
    deadline = _time.time() + budget
    for name, cwd, cmd in steps:
        t0 = _time.time()
        left = deadline - t0
        if left <= 0:
            results.append({"name": name, "rc": -1, "seconds": 0.0,
                            "log": f"[natives] not run: the {budget} s budget was spent\n"})
            continue
        p = _sp.Popen(["bash", "-c", "set -euo pipefail\n" + cmd], cwd=f"{w}/{cwd}", env=env,
                      stdout=_sp.PIPE, stderr=_sp.STDOUT, start_new_session=True)
        try:
            log, _ = p.communicate(timeout=left)
            rc = p.returncode
        except _sp.TimeoutExpired:
            # the whole group: cargo's and make's children would hold the pipe open
            try:
                _os.killpg(p.pid, _sig.SIGKILL)
            except ProcessLookupError:
                pass
            log, _ = p.communicate()
            rc, log = -1, log + f"\n[natives] timed out after {round(left)} s\n".encode()
        results.append({"name": name, "rc": rc, "seconds": round(_time.time() - t0, 1),
                        "log": log.decode("utf-8", "replace")})
    files = {}
    for rel, src in collect.items():
        p = f"{w}/{src}"
        if _os.path.isfile(p):
            with open(p, "rb") as f:
                files[rel] = f.read()
    return {"steps": results, "files": files}


def _run_modal(env: str, rust_pins: dict, reqs: list, src_tar: bytes) -> dict:
    import modal
    image = modal.Image.from_registry(
        BASE_IMAGE,
        # Modal runs the function with `python`; manylinux keeps its CPython builds in /opt/python
        setup_dockerfile_commands=[
            "RUN ln -sf /opt/python/cp312-cp312/bin/python3.12 /usr/local/bin/python"])
    for cmd in _image_commands(rust_pins, reqs):
        image = image.run_commands(cmd)
    app = modal.App(APP_NAME)
    # A Function, not a Sandbox: Modal bills a Sandbox's CPU at three times a Function's.
    fn = app.function(image=image, cpu=8, memory=12288, timeout=FUNCTION_TIMEOUT,
                      serialized=True, name="build")(_remote_build)
    with modal.enable_output():
        # an ephemeral app: it stops when this block exits, failed or not
        with app.run(environment_name=env):
            return fn.remote(src_tar, [list(s) for s in STEPS], COLLECT, FUNCTION_TIMEOUT - 300)


def _glibc_max(path) -> dict:
    from kernelbox import modal_bins
    info = modal_bins.elf_needs(path)
    return {"glibc_max": info["glibc_max"], "static": info["static"], "needed": info["needed"]}


def _version(s):
    return tuple(int(p) for p in s.split(".")) if s else (0,)


def pack(staging: Path, tarball: Path, mtime: int) -> None:
    """A deterministic tar.gz of staging: sorted paths, one mtime, root ownership, 0755 for
    files that were executable and 0644 for the rest, and a gzip header without a timestamp."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.USTAR_FORMAT) as tf:
        paths = sorted(p for p in staging.rglob("*"))
        for p in paths:
            rel = p.relative_to(staging).as_posix()
            ti = tarfile.TarInfo(rel)
            ti.mtime, ti.uid, ti.gid, ti.uname, ti.gname = mtime, 0, 0, "root", "root"
            if p.is_dir():
                ti.type, ti.mode = tarfile.DIRTYPE, 0o755
                tf.addfile(ti)
            else:
                data = p.read_bytes()
                ti.size, ti.mode = len(data), 0o755 if os.access(p, os.X_OK) else 0o644
                tf.addfile(ti, io.BytesIO(data))
    with open(tarball, "wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=9) as gz:
            gz.write(buf.getvalue())


def cmd_build(a) -> int:
    from rsi_core import deploy_guard
    from kerneltools import cuda_toolchain as tc
    try:
        env = deploy_guard.select(deploy_guard.environment(a.env))
    except deploy_guard.Refused as e:
        raise Refused(str(e))
    sha = _git("rev-parse", "--verify", f"{a.sha}^{{commit}}")
    out = Path(a.out).resolve()
    if out == REPO or REPO in out.parents:
        raise Refused(f"--out {out} is inside the repo: put the build outside it")
    rust_pins = _rust_pins()
    reqs = _wheel_requirements()
    cp_tree = _git("rev-parse", f"{sha}:cudaparsers")
    src_tar = _git("archive", "--format=tar", sha, "--", *SOURCE_PATHS, binary=True)
    print(f"[natives] {sha[:12]} ({len(src_tar) >> 10} KiB of sources), Modal environment {env}", flush=True)
    t0 = time.time()
    res = _run_modal(env, rust_pins, reqs, src_tar)
    out.mkdir(parents=True, exist_ok=True)
    logs = out / "logs"
    logs.mkdir(exist_ok=True)
    for st in res["steps"]:
        (logs / f"{st['name']}.log").write_text(st["log"])
    staging = out / f"natives-{sha[:12]}"
    if staging.exists():
        shutil.rmtree(staging)
    for rel, data in sorted(res["files"].items()):
        p = staging / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        p.chmod(0o755)
    # what made the set; MANIFEST.json takes the inputs from here, never the timings
    record = {
        "commit": sha, "commit_time": int(_git("show", "-s", "--format=%ct", sha)),
        "recipe_sha256": recipe_sha256(),
        "modal_environment": env, "modal_app": APP_NAME,
        "modal_wall_seconds": round(time.time() - t0, 1),
        "cudaparsers": {"tree": cp_tree},
        "inputs": {
            "rust": rust_pins,
            "zstd": ZSTD, "cudart_stub": CUDART_REDIST[tc.TOOLKIT_VERSION],
            "wheels": reqs, "wheel_index": tc.WHEEL_INDEX},
        "steps": [{k: st[k] for k in ("name", "rc", "seconds")} for st in res["steps"]],
        "toolchain": next((st["log"].splitlines() for st in res["steps"]
                           if st["name"] == "toolchain"), []),
        "files": sorted(res["files"]),
    }
    (out / "build.json").write_text(json.dumps(record, indent=1) + "\n")
    return finish(out)


def finish(out: Path) -> int:
    """Check one build (out/build.json, the staged files, out/logs) and pack it: refuse, naming
    each failed step and its log, a missing output or a glibc need above the ceiling; else write
    the tarball with MANIFEST.json inside, the same MANIFEST.json beside it and the tarball's
    sha256 in <tarball>.sha256."""
    record = json.loads((out / "build.json").read_text())
    sha = record["commit"]
    staging = out / f"natives-{sha[:12]}"
    tarball = out / f"natives-{sha[:12]}.tar.gz"
    # an earlier pack's results, and a verify of them, never stand beside a refused one
    for old in (out / "MANIFEST.json", tarball, out / f"{tarball.name}.sha256",
                staging / "MANIFEST.json"):
        old.unlink(missing_ok=True)
    if (out / "verify").exists():
        shutil.rmtree(out / "verify")
    problems = []
    stray = sorted({q.relative_to(staging).as_posix() for q in staging.rglob("*") if q.is_file()}
                   - set(COLLECT)) if staging.is_dir() else []
    if stray:
        problems.append(f"{staging} holds files the build did not make: {stray}")
    for st in record["steps"]:
        print(f"[natives] {st['name']}: rc {st['rc']} in {st['seconds']} s", flush=True)
        if st["rc"] != 0:
            log = out / "logs" / f"{st['name']}.log"
            tail = "\n    ".join(log.read_text().rstrip().splitlines()[-12:])
            problems.append(f"step {st['name']} failed (rc {st['rc']}, {log}):\n    {tail}")
    missing = sorted(set(COLLECT) - set(record["files"]))
    if missing:
        problems.append(f"the build made no {', '.join(missing)}")
    files = {}
    for rel in sorted(set(COLLECT) & set(record["files"])):
        p = staging / rel
        info = _glibc_max(p)
        if _version(info["glibc_max"]) > GLIBC_CEILING:
            problems.append(f"{rel} needs GLIBC_{info['glibc_max']}, above the ceiling "
                            f"{'.'.join(map(str, GLIBC_CEILING))}")
        if set(info["needed"]) - ALLOWED_NEEDED:
            problems.append(f"{rel} needs {sorted(set(info['needed']) - ALLOWED_NEEDED)}, which "
                            "an old host may not have")
        files[p.name] = {"path": rel, "sha256": _sha256(p), "size": p.stat().st_size, **info,
                         "source": COLLECT[rel]}
    if len(files) != len(set(COLLECT) & set(record["files"])):
        problems.append("two outputs share a name, so MANIFEST.json cannot key them by name")
    if problems:
        print("\n".join(f"[natives] REFUSED: {p}" for p in problems), file=sys.stderr)
        print(f"[natives] nothing was packed; the logs are in {out / 'logs'}", file=sys.stderr)
        return 1
    manifest = {
        "format": "kernelgod-natives@1",
        "commit": sha, "source_paths": list(SOURCE_PATHS),
        "recipe_sha256": record.get("recipe_sha256"),
        "cudaparsers": record["cudaparsers"],
        "glibc_ceiling": ".".join(map(str, GLIBC_CEILING)),
        "image": BASE_IMAGE, "toolchain": record["toolchain"], "inputs": record["inputs"],
        "worker_rpath": WORKER_RPATH,
        "files": files,
    }
    text = json.dumps(manifest, indent=1, sort_keys=True) + "\n"
    (staging / "MANIFEST.json").write_text(text)
    (staging / "MANIFEST.json").chmod(0o644)
    pack(staging, tarball, record["commit_time"])
    (out / "MANIFEST.json").write_text(text)
    digest = _sha256(tarball)
    (out / f"{tarball.name}.sha256").write_text(f"{digest}  {tarball.name}\n")
    print(f"[natives] ok: {tarball} ({tarball.stat().st_size} bytes, sha256 {digest[:12]}), "
          f"{out / 'MANIFEST.json'}")
    for name, f in files.items():
        print(f"  {f['path']:28s} glibc {f['glibc_max'] or 'none (static)':8s} {f['size']:>9} B")
    return 0


# ---- verify: equivalence with a reference build on a box that runs both ----------------------

def _run(argv, cwd=None, env=None, timeout=120):
    try:
        p = subprocess.run(argv, cwd=cwd, env=env, capture_output=True, timeout=timeout)
        return p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired:
        return None, b"", b"timed out"


def _tree(root: Path) -> dict:
    return {p.relative_to(root).as_posix(): _sha256(p) for p in sorted(root.rglob("*"))
            if p.is_file()}


def _prep(pinned: Path, src: Path, work: Path) -> dict:
    """The pinned binary's dump of one input: its kernels (cubin 0, first two) and their bytes."""
    work.mkdir(parents=True)
    rc, _o, _e = _run([str(pinned), "dump", str(src), str(work / "d"), "--no-disasm"])
    if rc != 0:
        return {"kernels": [], "words": {}, "ok": False}
    m = json.loads((work / "d" / "manifest.json").read_text())
    kernels, words = [], {}
    for c in m["cubins"]:
        for k in c["kernels"]:
            b = (work / "d" / c["dir"] / k["bin"]).read_bytes()
            words.setdefault(c["sm"], []).extend(b[i:i + 16] for i in range(0, len(b) - 15, 16))
            if c["idx"] == 0 and len(kernels) < 2:
                kernels.append({"name": k["name"], "bin": f"{c['dir']}/{k['bin']}",
                                "len": k["orig_len"], "head": b[:32]})
    return {"kernels": kernels, "words": words, "ok": True}


def _battery(binp: Path, cwd: Path, src: Path, prep: dict) -> list:
    """Every cuda-edit command on one input, from cwd with relative paths -> [(argv, rc, out, err)]."""
    cwd.mkdir(parents=True, exist_ok=False)
    kind = "fatbin" if src.suffix == ".fatbin" else "cubin"
    shutil.copyfile(src, cwd / f"in.{kind}")
    i = f"in.{kind}"
    acts = [["dump", i, "d", "--no-disasm"], ["dump", i, "dd"], ["list", "d", "--json"],
            ["list", "d"], ["apply", "d", "o.apply"], ["dump", i, "e", "--no-disasm"], "edit"]
    for n, k in enumerate(prep["kernels"]):
        acts += [["apply", "e", f"o.edit{n}"]] if n == 0 else []
        if kind != "cubin":
            continue
        w0 = int.from_bytes(k["head"][:16], "little")
        w1 = int.from_bytes(k["head"][16:32], "little") if len(k["head"]) == 32 else w0
        (cwd / f"p{n}.txt").write_text(f"0 {w0:x} {w0 ^ 1:x}\n10 {w1:x} {w1:x}\n")
        rows = [{"new_addr": a, "old_addr": a} for a in range(0, k["len"], 16)]
        (cwd / f"m{n}.json").write_text(json.dumps({
            "schema": "cuda-edit/line-map@1", "kernel": k["name"], "text_len": k["len"],
            "rows": rows}))
        kn = k["name"]
        acts += [["regcount", i, kn, "128", f"o.rc128.{n}"],
                 ["regcount", i, kn, "8", f"o.rc8.{n}", "--allow-shrink"],
                 ["frame-grow", i, kn, "64", f"o.fg.{n}"],
                 ["param-append", i, kn, f"o.pa.{n}"],
                 ["cluster-dims", i, kn, "2", "1", "1", f"o.cd.{n}"],
                 ["patch-words", i, kn, f"o.pw.{n}", f"p{n}.txt"],
                 ["line-map", i, f"o.lm.{n}", "--map", f"m{n}.json"]]
    got = []
    for act in acts:
        if act == "edit":
            # one changed byte in the first kernel's second word, so apply has an edit to write
            if prep["kernels"]:
                p = cwd / "e" / prep["kernels"][0]["bin"]
                if p.is_file() and p.stat().st_size >= 32:
                    b = bytearray(p.read_bytes())
                    b[16] ^= 1
                    p.write_bytes(bytes(b))
            continue
        rc, o, e = _run([str(binp), *act], cwd=cwd)
        got.append((act, rc, o, e))
    return got


def verify_cuda_edit(portable: Path, pinned: Path, work: Path) -> dict:
    inputs = [REPO / p for p in _git("ls-files", "-z", "--", "*.cubin", "*.fatbin").split("\0") if p]
    words: dict = {}

    def one(n, src):
        prep = _prep(pinned, src, work / "prep" / f"{n:04d}")
        # cuda-edit writes the input's absolute path into its manifests, so both run in the same
        # directory, one after the other, and each one's outputs are moved aside after
        got = []
        for side, binp in (("pinned", pinned), ("portable", portable)):
            cwd = work / "run" / f"{n:04d}"
            got.append(_battery(binp, cwd, src, prep))
            (work / side).mkdir(parents=True, exist_ok=True)
            cwd.rename(work / side / f"{n:04d}")
        return src, prep, got[0], got[1]

    diffs, cmds, fails, undumped = [], 0, 0, []
    # four at a time: each dump with a listing runs an nvdisasm of about 150 MB
    with concurrent.futures.ThreadPoolExecutor(4) as ex:
        for src, prep, a, b in ex.map(lambda t: one(*t), enumerate(inputs)):
            for sm, ws in prep["words"].items():
                words.setdefault(sm, []).extend(ws)
            cmds += len(a)
            fails += sum(1 for r in a if r[1] != 0)
            # a failed prep dump would leave no kernels, so no edit command would run
            if not prep["ok"] or not a or a[0][1] != 0:
                undumped.append(str(src.relative_to(REPO)))
            for ra, rb in zip(a, b):
                if ra[1] is None or rb[1] is None:
                    # a timeout is never an answer, so two of them are never equal
                    diffs.append(f"{src.relative_to(REPO)}: cuda-edit {' '.join(ra[0])} timed out")
                elif ra[1:] != rb[1:]:
                    diffs.append(f"{src.relative_to(REPO)}: cuda-edit {' '.join(ra[0])}: rc "
                                 f"{ra[1]} vs {rb[1]}")
            if len(a) != len(b):
                diffs.append(f"{src.relative_to(REPO)}: {len(a)} vs {len(b)} commands")
    # the positive control: identical refusals prove nothing, so most commands must succeed
    # and every input must dump
    if not inputs or fails > cmds * MAX_REFUSED_SHARE:
        diffs.append(f"only {cmds - fails} of {cmds} cuda-edit commands succeeded")
    if undumped:
        diffs.append(f"the pinned cuda-edit could not dump {len(undumped)} inputs: {undumped[:5]}")
    ta, tb = _tree(work / "pinned"), _tree(work / "portable")
    for rel in sorted(set(ta) | set(tb)):
        if ta.get(rel) != tb.get(rel):
            diffs.append(f"output {rel}: " + ("only one has it" if rel not in ta or rel not in tb
                                              else "bytes differ"))
    nbytes = sum((work / "pinned" / r).stat().st_size for r in ta)
    return {"inputs": len(inputs), "commands": cmds, "nonzero_exits": fails, "undumped": undumped,
            "output_files": len(ta), "output_bytes": nbytes, "diffs": diffs, "words": words}


def verify_loaders(staging: Path, sched_data, arch) -> dict:
    py = sys.executable
    stall = REPO / "sass-isa" / "tools" / "stall"
    env = dict(os.environ, SASS_NATIVE_WALK_LIB=str(staging / "lib/libstallwalk.so"),
               VB_NATIVE_LIB=str(staging / "lib/libcfgwalk.so"),
               SASSRW_NATIVE_LIB=str(staging / "lib/libsassrw.so"),
               KBOX_SEEDMIX_LIB=str(staging / "lib/libkbox_seedmix.so"),
               PYTHONPATH=str(REPO / "studio/kerneltools/python"))
    # every native library the registry lists (--list), from the set, through its own loader, each one by name:
    # the Rust scheduler's too, whatever SASS_SCHED_RS says in the shell that verifies the set
    tool = str(REPO / "scripts/native_libs.py")
    rc, o, e = _run([py, tool, "--list"], env=env)
    only = ",".join("lib" + ln.split()[1] for ln in o.decode().splitlines())
    if rc == 0 and only:
        rc, o, e = _run([py, tool, "--lib-dir", str(staging / "lib"), "--only", only], env=env)
    else:   # no list is a failure, not a check of fewer libraries
        rc, e = rc or 1, e + b"\nnative_libs.py --list named no library, so none was checked"
    out = {"libs_rc": rc, "libs": (o + e).decode().strip().splitlines()}
    sm = ("import json; from kerneltools import seed_mix as m; print(json.dumps(m.backend()))")
    rc, o, e = _run([py, "-c", sm], env=env)
    out.update(seedmix_rc=rc, seedmix=(o + e).decode().strip())
    if sched_data:
        argv = [py, str(stall / "native_smoke.py"), "--data", str(sched_data)]
        argv += ["--arch", arch] if arch else []
        rc, o, e = _run(argv, env=env, timeout=1800)
        out.update(smoke_rc=rc, smoke=(o + e).decode().strip().splitlines()[-40:])
    return out


def verify_forkserver(staging: Path, work: Path) -> dict:
    d = work / "forkserver"
    shutil.copytree(staging / "forkserver", d)
    env = dict(os.environ, NVDISASM_WARM=str(d))
    smoke = REPO / "core/native/nvdisasm_forkserver/smoke.py"
    rc, o, e = _run([sys.executable, str(smoke), "--arch", "sm_103a", "--n", "3"], env=env,
                    timeout=300)
    # the daemons this check started map our nvfs.so: stop exactly those, never by name
    stopped = []
    for proc in Path("/proc").iterdir():
        if proc.name.isdigit():
            try:
                if str(d / "nvfs.so") in (proc / "maps").read_text():
                    os.kill(int(proc.name), 15)
                    stopped.append(int(proc.name))
            except (OSError, ProcessLookupError):
                pass
    return {"smoke_rc": rc, "smoke": (o + e).decode().strip().splitlines(), "stopped": stopped}


def verify_layout(staging: Path, work: Path, nvrtc_dir: Path) -> dict:
    rel = work / "release"
    (rel / "bin").mkdir(parents=True)
    (rel / "cuda" / "lib64").mkdir(parents=True)
    for name in ("kbox_worker_daemon", "kbox", "zstd"):
        shutil.copy2(staging / "bin" / name, rel / "bin" / name)
    for lib in sorted(nvrtc_dir.glob("libnvrtc*.so*")):
        shutil.copy2(lib, rel / "cuda" / "lib64" / lib.name)
    out = {}
    for name in ("kbox_worker_daemon", "kbox", "zstd"):
        _rc, o, e = _run(["ldd", str(rel / "bin" / name)])
        out[f"ldd {name}"] = [ln.strip() for ln in (o + e).decode().splitlines() if ln.strip()]
    _rc, o, _e = _run(["readelf", "-d", str(rel / "bin" / "kbox_worker_daemon")])
    out["readelf"] = [ln.strip() for ln in o.decode().splitlines()
                      if "RPATH" in ln or "RUNPATH" in ln or "NEEDED" in ln]
    z = rel / "bin" / "zstd"
    blob = os.urandom(1 << 20) + b"cudaexplorer " * 100000
    (work / "z.bin").write_bytes(blob)
    rc1, *_ = _run([str(z), "-q", "-19", str(work / "z.bin"), "-o", str(work / "z.zst")])
    sysz = shutil.which("zstd")
    rc2, o2, _ = _run([sysz, "-q", "-d", "-c", str(work / "z.zst")]) if sysz else (None, b"", b"")
    rc3, *_ = (_run([sysz, "-q", "-19", str(work / "z.bin"), "-o", str(work / "zs.zst")])
               if sysz else (None,))
    rc4, o4, _ = _run([str(z), "-q", "-d", "-c", str(work / "zs.zst")]) if sysz else (None, b"", b"")
    out["zstd"] = {"version": _run([str(z), "-V"])[1].decode().strip(), "system_zstd": sysz,
                   "portable_to_system": rc1 == 0 and rc2 == 0 and o2 == blob,
                   "system_to_portable": rc3 == 0 and rc4 == 0 and o4 == blob}
    pk = REPO / "studio/kernelbox/build/tools/kbox"
    if pk.is_file():
        mine, theirs = _run([str(rel / "bin/kbox"), "--help"]), _run([str(pk), "--help"])
        # two failures (or timeouts) are not two equal answers
        out["kbox --help identical to this checkout's build"] = (
            mine[0] == 0 and theirs[0] == 0 and mine == theirs)
    problems = []
    want = os.path.realpath(rel / "cuda/lib64/libnvrtc.so.13")
    got = [os.path.realpath(ln.split("=>", 1)[1].split(" (")[0].strip())
           for ln in out["ldd kbox_worker_daemon"] if ln.startswith("libnvrtc.so.13 =>")
           and "not found" not in ln]
    if got != [want]:
        problems.append(f"the worker loads NVRTC from {got}, not the release's {want}")
    if (f"Library rpath: [{WORKER_RPATH}]" not in " ".join(out["readelf"])
            or any("RUNPATH" in ln for ln in out["readelf"])):
        problems.append(f"the worker's DT_RPATH is not exactly {WORKER_RPATH}")
    # libcuda.so.1 comes from the driver: "not found" is right only on a host without one
    ldc = shutil.which("ldconfig") or "/sbin/ldconfig"
    has_driver = b"libcuda.so.1 " in subprocess.run([ldc, "-p"], capture_output=True).stdout
    missing = [ln for ln in out["ldd kbox_worker_daemon"] if "not found" in ln
               and not (ln.startswith("libcuda.so.1 ") and not has_driver)]
    if missing:
        problems.append(f"the worker cannot find {missing}")
    out["host_has_libcuda"] = has_driver
    zmissing = [ln for ln in out["ldd zstd"] if "not found" in ln]
    if zmissing:
        problems.append(f"zstd cannot find {zmissing}")
    if not sysz:
        problems.append("no system zstd to compare the portable one with")
    elif not (out["zstd"]["portable_to_system"] and out["zstd"]["system_to_portable"]):
        problems.append("the zstd round trip failed")
    # 7: a comparison that could not run is not a pass
    kb = out.get("kbox --help identical to this checkout's build")
    if kb is None:
        problems.append(f"kbox not compared: {pk} is not built (make -C studio/kernelbox tools)")
    elif kb is False:
        problems.append("kbox --help differs from this checkout's build")
    out["problems"] = problems
    return out


def cmd_verify(a) -> int:
    out = Path(a.out).resolve()
    for need in (out / "MANIFEST.json",):
        if not need.is_file() or not need.stat().st_size:
            raise Refused(f"{need} is missing or empty: build or pack {out} first")
    beside = (out / "MANIFEST.json").read_bytes()
    tarball = out / f"natives-{json.loads(beside)['commit'][:12]}.tar.gz"
    for need in (tarball, out / f"{tarball.name}.sha256"):
        if not need.is_file() or not need.stat().st_size:
            raise Refused(f"{need} is missing or empty: build or pack {out} first")
    work = out / "verify"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir()
    # what ships is the tarball: check its sha256, unpack it and verify its members
    want_sha = (out / f"{tarball.name}.sha256").read_text().split()[0]
    if _sha256(tarball) != want_sha:
        raise Refused(f"{tarball} is not the build's tarball (sha256 {want_sha[:12]})")
    staging = work / "unpacked"
    with tarfile.open(tarball) as tf:
        tf.extractall(staging, filter="data")
    if (staging / "MANIFEST.json").read_bytes() != beside:
        raise Refused(f"the MANIFEST.json in {tarball.name} is not the one beside it")
    m = json.loads(beside)
    problems, report = [], {"tarball": {"name": tarball.name, "sha256": want_sha}}
    extra = sorted({p.relative_to(staging).as_posix() for p in staging.rglob("*") if p.is_file()}
                   - {f["path"] for f in m["files"].values()} - {"MANIFEST.json"})
    if extra:
        problems.append(f"the tarball holds files its manifest does not name: {extra}")
    named = {f["path"] for f in m["files"].values()}
    if named != set(COLLECT) or not all((staging / q).is_file() for q in named):
        raise Refused(f"{tarball.name} is not a whole set: its manifest names "
                      f"{sorted(named ^ set(COLLECT))} beyond or short of the producer's, or a "
                      "named file is not in the tarball")
    # 1. glibc, by objdump -T as well as the manifest's ELF reader
    rows = []
    for f in m["files"].values():
        p = staging / f["path"]
        if _sha256(p) != f["sha256"]:
            problems.append(f"{f['path']}: not the manifest's bytes")
        rc, o, _e = _run(["objdump", "-T", str(p)])
        vs = sorted({w.removeprefix("(").removesuffix(")") for w in o.decode().split()
                     if "GLIBC_2." in w}, key=lambda s: _version(s.split("GLIBC_")[1]))
        top = vs[-1].split("GLIBC_")[1] if vs else None
        rows.append((f["path"], top, f["glibc_max"]))
        if top != f["glibc_max"] or _version(top) > GLIBC_CEILING:
            problems.append(f"{f['path']}: objdump says GLIBC_{top}, manifest {f['glibc_max']}")
    report["glibc"] = rows
    # 2. cuda-edit, against the reference build
    pinned_ce = Path(a.pinned_cuda_edit)
    if not pinned_ce.is_file():
        raise Refused(f"{pinned_ce} is not a file: build a reference with make cuda-edit")
    ce = verify_cuda_edit(staging / "bin/cuda-edit", pinned_ce, work / "cuda-edit")
    ce.pop("words")
    report["cuda_edit"] = ce
    problems += ce["diffs"]
    # 3. loaders, 4. fork server, 5. layout
    ld = verify_loaders(staging, a.sched_data, a.arch)
    report["loaders"] = ld
    if ld["libs_rc"] != 0:
        problems.append("a native library did not load with its stamp from the set: "
                        + "; ".join(ln for ln in ld["libs"] if "DOES NOT LOAD" in ln))
    if '"path": "c"' not in ld["seedmix"]:
        problems.append(f"the seed mix library did not pass its self-check: {ld['seedmix']}")
    if a.sched_data and ld.get("smoke_rc") != 0:
        problems.append("native_smoke.py failed")
    fs = verify_forkserver(staging, work)
    report["forkserver"] = fs
    if fs["smoke_rc"] != 0:
        problems.append("the fork server's smoke check failed")
    lay = verify_layout(staging, work, Path(a.nvrtc_dir))
    report["layout"] = lay
    problems += lay["problems"]
    report["problems"] = problems
    (work / "verify.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
    print(json.dumps(report, indent=1, default=str))
    print(f"[natives] verify: {'ok' if not problems else 'FAILED'} ({work / 'verify.json'})")
    return 1 if problems else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="build the set on Modal and pack it")
    b.add_argument("--env", help="the Modal environment (never Modal's default)")
    b.add_argument("--out", required=True, help="output directory, outside the repo")
    b.add_argument("--sha", default="HEAD", help="the commit to build (default HEAD)")
    v = sub.add_parser("verify", help="check a built set on this box against a reference cuda-edit")
    v.add_argument("--out", required=True, help="the build's output directory")
    v.add_argument("--nvrtc-dir", required=True,
                   help="a directory with libnvrtc.so.13, as the release's cuda/lib64 holds it")
    v.add_argument("--pinned-cuda-edit", required=True,
                   help="a reference cuda-edit to compare with (make cuda-edit builds one)")
    v.add_argument("--sched-data", help="a scheduler bundle, to run native_smoke.py")
    v.add_argument("--arch", help="native_smoke.py's --arch")
    k = sub.add_parser("pack", help="check and pack a build again from DIR/build.json")
    k.add_argument("--out", required=True, help="the build's output directory")
    sub.add_parser("recipe", help="print this tree's recipe_sha256 as JSON (build_bundle.py reads it)")
    a = ap.parse_args(argv)
    if a.cmd == "pack":
        return finish(Path(a.out).resolve())
    if a.cmd == "recipe":
        print(json.dumps({"recipe_sha256": recipe_sha256()}))
        return 0
    return cmd_build(a) if a.cmd == "build" else cmd_verify(a)


if __name__ == "__main__":
    sys.exit(main())
