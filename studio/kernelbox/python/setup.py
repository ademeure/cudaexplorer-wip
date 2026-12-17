from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py as _build_py


def _find_cuda_home() -> Path | None:
    for env in ("CUDA_HOME", "CUDA_PATH"):
        val = os.environ.get(env)
        if val and (Path(val) / "include" / "cuda.h").is_file():
            return Path(val)
    nvcc = shutil.which("nvcc")
    if nvcc:
        for base in (Path(nvcc).resolve().parent.parent, Path(nvcc).parent.parent):
            if (base / "include" / "cuda.h").is_file():
                return base
    default = Path("/usr/local/cuda")
    if (default / "include" / "cuda.h").is_file():
        return default
    return None


class build_py(_build_py):
    """Bundle kbox and kbox_worker_daemon into kernelbox/_native/ on Linux when available."""

    def run(self) -> None:
        super().run()
        if sys.platform != "linux":
            return
        unit_dir = Path(__file__).resolve().parent.parent
        out_dir = Path(self.build_lib) / "kernelbox" / "_native"

        # Reuse existing compiled binaries if present beside the package.
        prebuilt_daemon = unit_dir / "build" / "tools" / "kbox_worker_daemon"
        prebuilt_kbox = unit_dir / "build" / "tools" / "kbox"
        if prebuilt_daemon.is_file() and os.access(prebuilt_daemon, os.X_OK):
            out_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(prebuilt_daemon, out_dir / "kbox_worker_daemon")
            if prebuilt_kbox.is_file() and os.access(prebuilt_kbox, os.X_OK):
                shutil.copy2(prebuilt_kbox, out_dir / "kbox")
            return

        # CC may name a launcher before the compiler, such as "ccache gcc", so it is split as a shell would.
        cc = shlex.split(os.environ.get("CC", ""))
        if not cc:
            found = shutil.which("gcc") or shutil.which("cc")
            cc = [found] if found else []
        cuda_home = _find_cuda_home()
        daemon_src = unit_dir / "tools" / "kbox_worker_daemon.c"
        kbox_src = unit_dir / "tools" / "kbox.c"
        if not (cc and cuda_home and daemon_src.is_file() and (cuda_home / "include" / "nvrtc.h").is_file()):
            return

        core_srcs = [
            unit_dir / "src" / name
            for name in ("cuda_check.c", "ipc.c", "vmm.c", "multigpu.c", "kparams.c", "oom.c", "confine.c")
            if (unit_dir / "src" / name).is_file()
        ]
        worker_srcs = sorted((unit_dir / "src" / "worker").glob("*.c"))
        if not core_srcs or not worker_srcs:
            return

        # the Makefile's HARDEN_CFLAGS and HARDEN_LDFLAGS: position-independent by request, as there
        harden_cflags = ["-fstack-protector-strong", "-fPIE", "-U_FORTIFY_SOURCE", "-D_FORTIFY_SOURCE=2"]
        harden_ldflags = ["-Wl,-z,relro,-z,now", "-Wl,-z,noexecstack", "-pie"]
        cflags = [
            "-Wall", "-Wextra", "-O2", "-g",
            f"-I{cuda_home / 'include'}",
            f"-I{unit_dir / 'src'}",
            f"-I{unit_dir / 'src' / 'worker'}",
            f"-I{unit_dir / 'tools'}",
            *harden_cflags,
        ]
        ldflags = [
            "-lcuda", "-lnvrtc", "-ldl",
            f"-L{cuda_home / 'lib64'}",
            f"-L{cuda_home / 'lib64' / 'stubs'}",
            *harden_ldflags,
            # the Makefile's WORKER_LDFLAGS: the worker's own ioctl() is the one libcuda calls (src/worker/worker_uvm.c)
            "-Wl,--export-dynamic-symbol=ioctl",
        ]

        out_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="kbox-build-") as tmp:
            daemon_out = Path(tmp) / "kbox_worker_daemon"
            # A compiler that cannot start, such as a missing one, counts as a failed build, so each binary
            # is skipped with a warning and the install goes on.
            cmd = [*cc, *cflags, str(daemon_src), *(str(s) for s in core_srcs), *(str(s) for s in worker_srcs), "-o", str(daemon_out), *ldflags]
            try:
                res = subprocess.run(cmd, capture_output=True, text=True)
            except OSError as exc:
                print(f"[kernelbox] warning: kbox_worker_daemon build skipped ({exc})")
            else:
                if res.returncode == 0 and daemon_out.is_file():
                    shutil.copy2(daemon_out, out_dir / "kbox_worker_daemon")
                else:
                    print(f"[kernelbox] warning: kbox_worker_daemon build skipped ({res.returncode}): {res.stderr.strip()}")
            if kbox_src.is_file():
                kbox_out = Path(tmp) / "kbox"
                try:
                    res2 = subprocess.run([*cc, "-Wall", "-Wextra", "-O2", "-g", *harden_cflags, str(kbox_src), "-o", str(kbox_out), *harden_ldflags], capture_output=True, text=True)
                except OSError as exc:
                    print(f"[kernelbox] warning: kbox build skipped ({exc})")
                else:
                    if res2.returncode == 0 and kbox_out.is_file():
                        shutil.copy2(kbox_out, out_dir / "kbox")


setup(cmdclass={"build_py": build_py})
