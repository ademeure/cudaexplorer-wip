#!/usr/bin/env python3
"""The full package's GPU image diet: toolkit files no KernelBox feature reads.

FULL's GPU image (the devel base with the 13.4 wheels and full torch) was 6.77 GB gzipped, all
imported before an install's first result; about 3.35 GB raw goes without losing a feature:
every static archive but :data:`KEEP_STATIC` (2.40 GB; later archives go too), Nsight Compute's
GUI, Tegra target, docs and ``ncu-ui`` (the CLI, injection libraries, sections and rules stay),
and ``tileiras``, ``cuda-gdbserver`` and the ``cuda-gdb-python*-tui`` builds, which cannot start
under Modal's standalone Python; ``cuda-gdb-minimal`` stays for the coredump summary. Kept:
``$CUDA_HOME/compat``, every shared library, headers, nvvm, compute-sanitizer and all of
site-packages. Applied under ``KBOX_PACKAGE=full`` only, before the bytecode layer;
:data:`CHECK` runs after, so a removal that breaks ncu, nvcc's link or torch fails the build.
The published image is a flattened export, so the bytes do leave."""
from __future__ import annotations

import re
import shlex
import sys

# nvcc's default link (static cudart, cudadevrt, culibos) and cu++filt.
KEEP_STATIC = ("libcudart_static.a", "libcudadevrt.a", "libculibos.a", "libcufilt.a")

# Relative to Nsight Compute's version directory.
NCU_REMOVE = ("host/linux-desktop-glibc_2_11_3-x64", "target/linux-desktop-t210-a64", "docs", "ncu-ui")

# What stays there: the CLI and what a profile reads (rules/ in 2026.2, sections/*.py in 2026.3).
NCU_KEEP = ("ncu", "target/linux-desktop-glibc_2_11_3-x64", "sections")

# Relative to ``$CUDA_HOME/bin`` (globs).
CUDA_BIN_REMOVE = ("tileiras", "cuda-gdbserver", "cuda-gdb-python*-tui", "ncu-ui")

# The launcher runs ``cuda-gdb-minimal`` when no Python build is there.
CUDA_GDB_KEEP = ("cuda-gdb", "cuda-gdb-minimal")

STATIC_DIR = "targets/x86_64-linux/lib"

CHECK = "python -m kernelbox._gpu_full_diet verify"


def script(cuda_home="/usr/local/cuda", ncu_root="/opt/nvidia/nsight-compute", root=None) -> str:
    """The shell step, ``set -eu`` on one line (a RUN with newlines splits into instructions).
    ``root`` prefixes every path for tests; missing paths are skipped."""
    pre = (root or "").rstrip("/")
    lib = shlex.quote(f"{pre}{cuda_home}/{STATIC_DIR}")
    ncu = shlex.quote(f"{pre}{ncu_root}")
    bin_ = shlex.quote(f"{pre}{cuda_home}/bin")
    home = shlex.quote(f"{pre}{cuda_home}")
    keep = " ".join(f"! -name {n}" for n in KEEP_STATIC)
    return "; ".join([
        "set -eu",
        # The trailing slash: $CUDA_HOME may be a symlink.
        f"if [ -d {lib} ]; then find {lib}/ -maxdepth 1 -name '*.a' ! -type d {keep} -exec rm -f {{}} +; fi",
        f"for d in {ncu}/*/; do if [ -d \"$d\" ]; then "
        + " ".join(f"rm -rf \"$d\"{p};" for p in NCU_REMOVE) + " fi; done",
        "rm -rf " + " ".join(f"{bin_}/{n}" for n in CUDA_BIN_REMOVE),
        # Not a removal: the 13.4 overlay's nvcc.profile links from $(TOP)/lib, which
        # devel lacks, so ``nvcc -o exe`` failed in every published FULL image (the
        # slim image makes the same link).
        f"if [ -d {home}/lib64 ]; then if [ ! -e {home}/lib ]; then ln -s lib64 {home}/lib; fi; fi",
    ])


def image_commands() -> list:
    return [script(), CHECK]


# nvcc's default link: a kernel and its launch.
_PROBE_DEFAULT_CU = r"""
__global__ void k(int *p) { *p = 1; }
int main(int argc, char **) { if (argc > 99) k<<<1, 1>>>(nullptr); return 0; }
"""

# The math libraries' shared link must resolve (never runs).
_PROBE_MATH_CU = r"""
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cufft.h>
int main(int argc, char **) {
    if (argc > 99) {
        cublasHandle_t h; cublasLtHandle_t lt; cufftHandle plan;
        cublasCreate(&h); cublasLtCreate(&lt); cufftPlan1d(&plan, 8, CUFFT_C2C, 1);
    }
    return 0;
}
"""


def _ncu_version_dirs(ncu_root):
    return sorted(d for d in ncu_root.iterdir() if d.is_dir()) if ncu_root.is_dir() else []


def verify(root=None, cuda_home="/usr/local/cuda", ncu_root="/opt/nvidia/nsight-compute") -> list:
    """The removed files are gone and what stays works -> problems. With ``root`` only the
    structural checks; without, the tools run too (no GPU needed)."""
    from pathlib import Path
    probs = []
    pre = Path(root or "/")
    home = pre / cuda_home.lstrip("/")
    lib = home / STATIC_DIR
    for f in sorted(lib.glob("*.a")) if lib.is_dir() else ():
        if f.name not in KEEP_STATIC:
            probs.append(f"{cuda_home}/{STATIC_DIR}/{f.name} is still there (a static archive)")
    for n in KEEP_STATIC:
        if not (lib / n).is_file():
            probs.append(f"{cuda_home}/{STATIC_DIR}/{n} is missing (nvcc's default link or cu++filt reads it)")
    for pat in CUDA_BIN_REMOVE:
        for f in sorted((home / "bin").glob(pat)) if (home / "bin").is_dir() else ():
            probs.append(f"{cuda_home}/bin/{f.name} is still there")
    for n in CUDA_GDB_KEEP:
        if not (home / "bin" / n).exists():
            probs.append(f"{cuda_home}/bin/{n} is missing (the coredump summary runs cuda-gdb)")
    ncu = pre / ncu_root.lstrip("/")
    versions = _ncu_version_dirs(ncu)
    if not versions:
        probs.append(f"{ncu_root}/<version> is missing (no Nsight Compute: profile_cubin needs ncu)")
    for d in versions:
        for rel in NCU_REMOVE:
            if (d / rel).exists() or (d / rel).is_symlink():
                probs.append(f"{ncu_root}/{d.name}/{rel} is still there")
        for rel in NCU_KEEP:
            if not (d / rel).exists():
                probs.append(f"{ncu_root}/{d.name}/{rel} is missing (the ncu CLI needs it)")
        # A real rule, not just the NvRules helper.
        rules = [f for sub in ("rules", "sections") for f in (d / sub).glob("*.py") if f.is_file() and f.name != "NvRules.py"]
        if not rules:
            probs.append(f"{ncu_root}/{d.name}: an analysis rule is missing (no rules/*.py or sections/*.py "
                         "besides NvRules.py)")
        if not (d / "sections" / "SpeedOfLight.section").is_file():
            probs.append(f"{ncu_root}/{d.name}/sections/SpeedOfLight.section is missing (the sol preset)")
    if root is not None:                # a test tree: the structural checks only
        return probs
    probs += _run_checks(cuda_home)
    return probs


def _run_checks(cuda_home) -> list:
    import os
    import shutil
    import subprocess
    import tempfile
    from pathlib import Path
    probs = []
    bin_ = Path(cuda_home) / "bin"

    def run(cmd, what, cwd=None, env=None):
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=300, cwd=cwd, env=env)
        except (OSError, subprocess.TimeoutExpired) as exc:
            probs.append(f"{what}: {type(exc).__name__}: {exc}")
            return None
        if r.returncode != 0:
            probs.append(f"{what}: exit {r.returncode}: {(r.stderr or r.stdout).strip()[-400:]}")
            return None
        return r.stdout

    ncu = shutil.which("ncu")
    if ncu is None:
        probs.append("ncu is not on PATH")
    else:
        # ncu keeps its own log and its lock files under TMPDIR (TMPDIR, TMP, TEMP, TEMPDIR, in
        # that order; on Linux the lock is nvidia/nsight_compute/lock.<GPU UUID>). Run here with
        # a TMPDIR of their own, removed with all in it, so that the image keeps none of them in
        # the shared temp dirs: a warm TrustedGpu's profiles run ncu with a private TMPDIR, and
        # its profile guard requires the shared temp dirs to stay exactly as they were, so an ncu
        # file the image kept there would sit in every look, and one that anything changed would
        # retire the container.
        with tempfile.TemporaryDirectory(prefix="kbox_image_ncu_check_") as ncu_tmp:
            env = {**os.environ, "TMPDIR": ncu_tmp}
            run([ncu, "--version"], "ncu --version", env=env)
            out = run([ncu, "--list-sections"], "ncu --list-sections", env=env)
        # Exactly SpeedOfLight, not SpeedOfLight_RooflineChart.
        if out is not None and not re.search(r"(?m)^\s*SpeedOfLight\s", out):
            probs.append("ncu --list-sections does not list the SpeedOfLight section")
    for tool in ("compute-sanitizer", "nvcc", "nvdisasm", "cuobjdump"):
        run([str(bin_ / tool), "--version"], f"{tool} --version")
    # The banner, not just exit 0: a broken Python build can still exit 0.
    out = run([str(bin_ / "cuda-gdb"), "--version"], "cuda-gdb --version")
    if out is not None and "NVIDIA (R) cuda-gdb" not in out:
        probs.append("cuda-gdb --version does not print its banner: " + out.strip()[-300:])
    with tempfile.TemporaryDirectory(prefix="kbox_full_diet_") as tmp:
        (Path(tmp) / "default.cu").write_text(_PROBE_DEFAULT_CU)
        (Path(tmp) / "mathlibs.cu").write_text(_PROBE_MATH_CU)
        nvcc = str(bin_ / "nvcc")
        run([nvcc, "-o", "default", "default.cu"], "nvcc default (static cudart) link", cwd=tmp)
        if run([nvcc, "-o", "mathlibs", "mathlibs.cu", "-lcublas", "-lcublasLt", "-lcufft"],
               "nvcc link with -lcublas -lcublasLt -lcufft", cwd=tmp) is not None:
            out = run(["ldd", str(Path(tmp) / "mathlibs")], "ldd on the math-library probe")
            for line in (out or "").splitlines():
                if "not found" in line:
                    probs.append(f"ldd on the math-library probe: {line.strip()}")
    run([sys.executable, "-c", "import torch"], "import torch")
    return probs


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv != ["verify"]:
        print("usage: python -m kernelbox._gpu_full_diet verify", file=sys.stderr)
        return 2
    probs = verify()
    for p in probs:
        print(f"[gpu_full_diet] {p}", file=sys.stderr)
    print("[gpu_full_diet] OK" if not probs else f"[gpu_full_diet] {len(probs)} problem(s)")
    return 1 if probs else 0


if __name__ == "__main__":
    sys.exit(main())
