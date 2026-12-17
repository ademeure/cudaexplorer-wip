#!/usr/bin/env python3
"""cuda-gdb for the slim-base GPU images, for the opt-in coredump summary (``run_cubin``
``coredump: true`` reads the cudacore with ``cuda-gdb -batch``). FULL's devel base has it; no
wheel carries it, so slim images reported ``captured: true`` with no summary. One ``RUN``
fetches NVIDIA's sha256-pinned Debian 13 .deb for 13.5 and copies only :data:`KEEP` (~16 MB);
the Python TUI builds could not run here anyway. ``cuda-gdb-minimal`` needs only libc, libstdc++
and libgmp; the layer fails the build if ``ldd`` finds one missing or the banner is absent."""
from __future__ import annotations

import shlex

# cuda-gdb for 13.5 from the trixie repository's Packages index (read 2026-11-07). NVIDIA numbers
# it 13.5.25 while the compilers are 13.5.37, so it matches the toolkit's release, not its build.
DEB_VERSION = "13.5.25-1"
DEB_URL = ("https://developer.download.nvidia.com/compute/cuda/repos/debian13/x86_64/"
           f"cuda-gdb-13-5_{DEB_VERSION}_amd64.deb")
DEB_SHA256 = "6306788075333fe17d3863678068d797f8a515e6cec6c185ae1a98771ee51a86"
# Install prefix inside the .deb.
DEB_ROOT = "usr/local/cuda-13.5"
# What FULL keeps (``_gpu_full_diet.CUDA_GDB_KEEP`` plus its data dir).
KEEP = ("bin/cuda-gdb", "bin/cuda-gdb-minimal", "share/gdb")
BANNER = "NVIDIA (R) cuda-gdb"


def script(cuda_home: str = "/usr/local/cuda") -> str:
    """The layer's one shell command (tests run it against a scratch ``cuda_home``)."""
    q = shlex.quote
    copies = " && ".join(
        f"mkdir -p {q(cuda_home + '/' + k.rsplit('/', 1)[0])} && "
        f"cp -a \"$t/x/{DEB_ROOT}/{k}\" {q(cuda_home + '/' + k.rsplit('/', 1)[0])}/"
        for k in KEEP)
    gdb = q(cuda_home + "/bin/cuda-gdb")
    return (
        "set -e; t=$(mktemp -d); "
        "python3 -c 'import shutil, sys, urllib.request; r = urllib.request.urlopen(sys.argv[1], timeout=300); "
        "shutil.copyfileobj(r, open(sys.argv[2], \"wb\"))' "
        f"{q(DEB_URL)} \"$t/cuda-gdb.deb\"; "
        f"echo {q(DEB_SHA256 + '  ')}\"$t/cuda-gdb.deb\" | sha256sum -c --quiet || "
        f"{{ echo 'cuda-gdb {DEB_VERSION} .deb: sha256 mismatch against the pin' >&2; exit 1; }}; "
        f"dpkg-deb -x \"$t/cuda-gdb.deb\" \"$t/x\"; {copies}; rm -rf \"$t\"; "
        f"if ldd {q(cuda_home + '/bin/cuda-gdb-minimal')} | grep -q 'not found'; then "
        f"ldd {q(cuda_home + '/bin/cuda-gdb-minimal')} >&2; echo 'cuda-gdb-minimal {DEB_VERSION}: a library is missing' >&2; "
        "exit 1; fi; "
        f"{gdb} --version | grep -q {q(BANNER)} || "
        f"{{ {gdb} --version >&2; echo 'cuda-gdb {DEB_VERSION}: --version does not print "
        f"its banner' >&2; exit 1; }}")


def image_commands(cuda_home: str = "/usr/local/cuda") -> list:
    return [script(cuda_home)]
