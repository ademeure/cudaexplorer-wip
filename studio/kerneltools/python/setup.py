from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py as _build_py


class build_py(_build_py):
    """Compile libkbox_seedmix.so into kerneltools/_native/ when C sources are present."""

    def run(self) -> None:
        super().run()
        unit_dir = Path(__file__).resolve().parent.parent
        src = unit_dir / "src" / "seedmix.c"
        out_dir = Path(self.build_lib) / "kerneltools" / "_native"
        out_so = out_dir / "libkbox_seedmix.so"

        # CC may name a launcher before the compiler, such as "ccache gcc", so it is split as a shell would.
        cc = shlex.split(os.environ.get("CC", ""))
        if not cc:
            found = shutil.which("cc") or shutil.which("gcc")
            cc = [found] if found else []
        if src.is_file() and cc:
            out_dir.mkdir(parents=True, exist_ok=True)
            cmd = [
                *cc, "-O3", "-fPIC", "-shared", "-ffp-contract=off",
                "-pthread", "-Wall", "-Wextra",
            ]
            if sys.platform == "linux":
                cmd.extend([
                    "-U_FORTIFY_SOURCE", "-D_FORTIFY_SOURCE=2",
                    "-fstack-protector-strong",
                    "-Wl,-z,relro,-z,now", "-Wl,-z,noexecstack",
                ])
            cmd.extend([str(src), "-o", str(out_so), "-lm"])
            try:
                res = subprocess.run(cmd, capture_output=True, text=True)
            except OSError as exc:
                # A compiler that cannot start, such as a missing one, counts as a failed build, so the
                # prebuilt fallback below still runs and the install goes on.
                print(f"[kerneltools] warning: seedmix build skipped ({exc})")
            else:
                if res.returncode == 0 and out_so.is_file():
                    return
                print(f"[kerneltools] warning: seedmix build skipped ({res.returncode}): {res.stderr.strip()}")

        prebuilt = unit_dir / "build" / "lib" / "libkbox_seedmix.so"
        if prebuilt.is_file():
            out_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(prebuilt, out_so)


setup(cmdclass={"build_py": build_py})
