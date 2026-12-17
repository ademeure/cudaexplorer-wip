"""``python -m kernelbox.remote_cuda install <home>`` / ``check [<home>]``. ``install``
makes ``<home>`` a CUDA home: ``bin/`` shims pinned to the deployed tools' sha256 (plus
``bin/timeout`` on macOS), ``include/`` headers from the Linux wheels
(platform-independent, for libclang), and ``env.sh``. The shims call the app in the Modal
environment the install ran with (``MODAL_ENVIRONMENT``) and import this package from where the
install found it, because a compiler's environment is filtered (rsi_core.proc.tool_env).
``check`` compiles, dumps and disassembles a tiny kernel through the shims."""
from __future__ import annotations

import argparse
import io
import json
import os
import shlex
import subprocess
import sys
import tempfile
import urllib.request
import zipfile

from . import APP_NAME, TOOLS
from kerneltools.cuda_toolchain import CCCL_VERSION, TOOLKIT_VERSION

# Wheels whose ``nvidia/cu13/include`` forms the header tree.
HEADER_WHEELS = (
    ("nvidia-cuda-runtime", TOOLKIT_VERSION),
    ("nvidia-cuda-crt", TOOLKIT_VERSION),
    ("nvidia-cuda-nvcc", TOOLKIT_VERSION),
    ("nvidia-cuda-cccl", CCCL_VERSION),
)
_PLATFORM_TAG = "manylinux"
_ARCH_TAG = "x86_64"


def _wheel_url(pkg: str, version: str) -> str:
    with urllib.request.urlopen(f"https://pypi.org/pypi/{pkg}/{version}/json",
                                timeout=60) as r:
        meta = json.load(r)
    wheels = [u for u in meta["urls"] if u["filename"].endswith(".whl")]
    for u in wheels:
        if _PLATFORM_TAG in u["filename"] and _ARCH_TAG in u["filename"]:
            return u["url"]
    for u in wheels:
        if u["filename"].endswith("-none-any.whl"):
            return u["url"]
    raise SystemExit(f"no Linux x86_64 wheel for {pkg}=={version} on PyPI")


def install_headers(home: str) -> int:
    dest = os.path.join(home, "include")
    n = 0
    for pkg, ver in HEADER_WHEELS:
        url = _wheel_url(pkg, ver)
        print(f"  {pkg}=={ver}: {url.rsplit('/', 1)[-1]}")
        with urllib.request.urlopen(url, timeout=600) as r:
            blob = r.read()
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            for name in z.namelist():
                marker = "/include/"
                if name.endswith("/") or marker not in name:
                    continue
                rel = name.split(marker, 1)[1]
                if not rel or rel.startswith("/") or ".." in rel.split("/"):
                    continue
                out = os.path.join(dest, rel)
                os.makedirs(os.path.dirname(out), exist_ok=True)
                with z.open(name) as src, open(out, "wb") as f:
                    f.write(src.read())
                n += 1
    with open(os.path.join(home, "version.json"), "w") as f:
        json.dump({"cuda": TOOLKIT_VERSION, "cccl": CCCL_VERSION,
                   "remote_app": APP_NAME}, f, indent=1)
    return n


def remote_tool_shas() -> dict:
    """{tool: sha256} of the deployed app's tools (its ``ping``)."""
    import modal
    return modal.Function.from_name(APP_NAME, "ping").remote().get("sha256") or {}


def shim_settings() -> str:
    """The variables every shim sets before Python starts: where this package and its two
    sibling packages were imported from, and the Modal environment, if one is named."""
    import kernelbox
    import kerneltools
    import rsi_core
    roots = [os.path.dirname(os.path.dirname(os.path.realpath(package.__file__)))
             for package in (kernelbox, kerneltools, rsi_core)]
    settings = {"PYTHONPATH": os.pathsep.join(dict.fromkeys(roots))}
    if os.environ.get("MODAL_ENVIRONMENT"):
        settings["MODAL_ENVIRONMENT"] = os.environ["MODAL_ENVIRONMENT"]
    return "".join(f"{name}={shlex.quote(value)} " for name, value in settings.items())


def write_script(path: str, text: str) -> None:
    """Replace the file only when its text changes, so a running build never sees half a shim."""
    try:
        with open(path) as f:
            if f.read() == text:
                return
    except OSError:
        pass
    from rsi_core.io import atomic_write_text
    atomic_write_text(path, text, mode=0o755)


def install_shims(home: str, python: str, shas: dict) -> None:
    """One shim per tool naming the remote tool's sha256, so the remote refuses another and the
    shim's bytes (hashed by the nvdisasm caches) change with the toolkit. A shim runs in the
    build's directory, so ``-P`` keeps that directory off ``sys.path``: a project's own
    ``json.py`` or ``modal.py`` is never imported in its place."""
    bindir = os.path.join(home, "bin")
    os.makedirs(bindir, exist_ok=True)
    settings = shim_settings()
    for tool in TOOLS:
        pin = shas.get(tool, "")
        write_script(os.path.join(bindir, tool),
                     "#!/bin/sh\n"
                     "# remote-cuda shim: runs the pinned CUDA tool on Modal "
                     "(kernelbox.remote_cuda).\n"
                     f"{settings}KG_REMOTE_CUDA_HOME={shlex.quote(home)} "
                     f"KG_REMOTE_CUDA_EXPECT_SHA256={shlex.quote(pin)} exec "
                     f"{shlex.quote(python)} -P -m kernelbox.remote_cuda.shim "
                     f"{tool} \"$@\"\n")
    if sys.platform != "darwin":
        return
    # macOS has no timeout(1), which the capped nvdisasm calls exec.
    write_script(os.path.join(bindir, "timeout"),
                 "#!/bin/sh\n# timeout(1) for macOS (kernelbox.remote_cuda._timeout)\n"
                 f"{settings}exec {shlex.quote(python)} -P -m kernelbox.remote_cuda._timeout \"$@\"\n")


def env_lines(home: str) -> list[str]:
    q = shlex.quote
    b = os.path.join(home, "bin")
    return [
        f"export KG_REMOTE_CUDA_HOME={q(home)}",
        f"export CUDA_HOME={q(home)}",
        f"export CUDA_PATH={q(home)}",
        f"export CUDA_BIN={q(b)}",
        f"export NVDISASM={q(os.path.join(b, 'nvdisasm'))}",
        f"export CUOBJDUMP={q(os.path.join(b, 'cuobjdump'))}",
        f"export LINEINFO_SPLIT_CUDA_PATH={q(home)}",
        f'export PATH={q(b)}:"$PATH"',
    ]


def cmd_install(a) -> int:
    home = os.path.abspath(os.path.expanduser(a.home))
    os.makedirs(home, exist_ok=True)
    shas = {} if a.no_pin else remote_tool_shas()
    install_shims(home, os.path.abspath(a.python), shas)
    print(f"shims: {home}/bin ({', '.join(TOOLS)}); "
          + (f"pinned to {APP_NAME}'s tools" if shas else "NOT pinned (--no-pin)"))
    if not a.no_headers:
        n = install_headers(home)
        print(f"headers: {n} files in {home}/include")
    with open(os.path.join(home, "env.sh"), "w") as f:
        f.write("# source me: points the CUDA Explorer tools at the remote CUDA home\n")
        f.write("\n".join(env_lines(home)) + "\n")
    print(f"env: source {home}/env.sh")
    return 0


def cmd_check(a) -> int:
    import modal
    if not a.home:
        raise SystemExit("check: name the CUDA home (or set KG_REMOTE_CUDA_HOME)")
    home = os.path.abspath(os.path.expanduser(a.home))
    ping = modal.Function.from_name(APP_NAME, "ping").remote()
    print(json.dumps(ping, indent=1))
    b = os.path.join(home, "bin")
    with tempfile.TemporaryDirectory(prefix="remote-cuda-check-") as d:
        d = os.path.realpath(d)
        src = os.path.join(d, "k.cu")
        with open(src, "w") as f:
            f.write('#include "k.h"\n__global__ void k(float *x) { x[threadIdx.x] += ONE; }\n')
        with open(os.path.join(d, "k.h"), "w") as f:
            f.write("#define ONE 1.0f\n")
        cubin = os.path.join(d, "k.cubin")
        subprocess.run([os.path.join(b, "nvcc"), "-arch=sm_90a", "-lineinfo", "-cubin",
                        src, "-o", cubin], check=True, cwd=d)
        out = subprocess.run([os.path.join(b, "nvdisasm"), "-c", "-g", cubin],
                             check=True, capture_output=True, text=True, cwd=d).stdout
        assert "FADD" in out and "k.cu" in out, out
        subprocess.run([os.path.join(b, "cuobjdump"), "-elf", cubin], check=True,
                       capture_output=True, cwd=d)
        print(f"ok: nvcc -> {os.path.getsize(cubin)} byte cubin; nvdisasm shows "
              f"FADD with k.cu line info; cuobjdump -elf ran")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m kernelbox.remote_cuda")
    sub = p.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("install", help="write shims, headers and env.sh into a CUDA home")
    i.add_argument("home")
    i.add_argument("--python", default=sys.executable,
                   help="interpreter the shims run (needs kernelbox and modal)")
    i.add_argument("--no-headers", action="store_true")
    i.add_argument("--no-pin", action="store_true",
                   help="skip asking the deployed app for its tool sha256s "
                        "(shims then accept any toolkit)")
    c = sub.add_parser("check", help="ping the app and compile + disassemble through the shims")
    c.add_argument("home", nargs="?", default=os.environ.get("KG_REMOTE_CUDA_HOME", ""))
    a = p.parse_args(argv)
    return {"install": cmd_install, "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
