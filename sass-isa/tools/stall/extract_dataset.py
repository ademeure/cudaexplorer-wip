"""Read kernels from a cubin."""

import os

import re

import shutil

import subprocess

from rsi_core import toolkit  # noqa: E402

CUOBJDUMP = os.environ.get("CUOBJDUMP") or toolkit.cuda_tool("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"

FUNC_RE = re.compile(r"^\s*Function : (\S+)")

ARCH_RE = re.compile(r"^\s*code for (\S+)")

INST_RE = re.compile(r"/\*([0-9a-f]+)\*/\s+(.*?)\s*;\s*/\* (0x[0-9a-f]{16}) \*/")

HI_RE = re.compile(r"^\s*/\* (0x[0-9a-f]{16}) \*/\s*$")

PTXAS_VER_RE = re.compile(rb"V(\d+\.\d+\.\d+)")

def cubin_toolkit_version(path):
    """The ptxas version embedded in the cubin ELF, e.g. '13.3.33'; None if absent."""
    try:
        with open(path, "rb") as f:
            head = f.read(500_000)
        m = PTXAS_VER_RE.search(head)
        return m.group(1).decode() if m else None
    except OSError:
        return None

def parse_cubin(path):
    """(path, kernels, err): per kernel, arch, name, addrs, texts, los, his and
    'ptxas', in instruction order."""
    refused = toolkit.epoch_refusal(shutil.which(CUOBJDUMP) or CUOBJDUMP, "cuobjdump")
    if refused:
        return (path, [], refused)
    try:
        proc = subprocess.run(
            [CUOBJDUMP, "-sass", path], capture_output=True, text=True, timeout=900
        )
    except subprocess.TimeoutExpired:
        return (path, [], "timeout")
    if proc.returncode != 0:
        return (path, [], (proc.stderr or "cuobjdump failed")[:300])

    kernels = []
    arch = None
    cur = None
    pending = None  # (addr, text, lo) awaiting its high word

    def flush_pending():
        nonlocal pending
        if pending is not None:
            # the high word never arrived: drop the instruction
            pending = None

    for line in proc.stdout.splitlines():
        if pending is not None:
            m = HI_RE.match(line)
            if m:
                addr, text, lo = pending
                pending = None
                if cur is not None:
                    cur["addrs"].append(addr)
                    cur["texts"].append(text)
                    cur["los"].append(lo)
                    cur["his"].append(int(m.group(1), 16))
                continue
            flush_pending()
        m = INST_RE.search(line)
        if m:
            pending = (int(m.group(1), 16), m.group(2).strip(), int(m.group(3), 16))
            continue
        m = FUNC_RE.match(line)
        if m:
            flush_pending()
            cur = {
                "arch": arch,
                "name": m.group(1),
                "addrs": [],
                "texts": [],
                "los": [],
                "his": [],
            }
            kernels.append(cur)
            continue
        m = ARCH_RE.match(line)
        if m:
            arch = m.group(1)

    kernels = [k for k in kernels if k["addrs"]]
    ver = cubin_toolkit_version(path)
    for k in kernels:
        k["ptxas"] = ver
    return (path, kernels, None)
