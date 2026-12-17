"""The producer of KernelBox's generated fatbins, one for each name in ``NAMES``: ``<name>.fatbin``
holds the kernels of ``<name>.cu``, and ``<name>.json`` is its record. Each fatbin holds machine
code (SASS) for each architecture in ``ARCHS`` and no PTX, so no driver ever compiles its kernels at
their first use. (After the first use of torch's kernels in a process took 11.0 s on a B200 on
2026-11-24, a ruling forbade first-use costs; ``_torch_warm`` later found that cost to be the
driver loading torch's modules rather than compiling them.) SASS for sm_XY also runs on a later
minor of its major (sm_89 runs sm_86, sm_103 runs sm_100, sm_121 runs sm_120); any other GPU fails
the load, and the code that loads the fatbin takes its other route there.

- ``seed_mix_fill``: the device randbytes mix fill's kernel, loaded by ``kernelbox._seed_device``.
- ``bytes_check``: the benchmark's byte fingerprint and probe-row gather, loaded by
  ``kernelbox._bytes_check``.
- ``worker_l2``: the C worker's L2 read kernel, embedded in the worker by the generated
  ``src/worker/worker_l2_fatbin.h``, which this producer writes and checks beside the fatbin.

Run it with the toolkit ``rsi_core.toolkit`` pins, where nvcc runs; it refuses any other nvcc, so a
record never names a toolkit other than the pin::

    python -m kernelbox._fatbins            # build each twice, refuse unless the two agree, write the files
    python -m kernelbox._fatbins --check    # build each once and compare with the committed fatbin

The cpu tier's ``tests/test_fatbins.py`` rebuilds each the way ``--check`` does."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = ("seed_mix_fill", "bytes_check", "worker_l2")
ARCHS = (75, 80, 86, 90, 100, 120)
_WORKER_L2_HEADER = os.path.join(os.path.dirname(os.path.dirname(HERE)), "src", "worker", "worker_l2_fatbin.h")


def paths(name: str) -> tuple:
    """``(source, fatbin, record)``: the paths of fatbin ``name``'s three files."""
    return tuple(os.path.join(HERE, name + ext) for ext in (".cu", ".fatbin", ".json"))


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build(nvcc: str, name: str) -> bytes:
    """``<name>.cu`` built by ``nvcc`` into a fatbin of SASS alone for each of ``ARCHS``. It compiles
    in this directory under the file's own name, so no temporary path reaches the bytes."""
    with tempfile.TemporaryDirectory(prefix=f"{name}_fatbin_") as d:
        out = os.path.join(d, name + ".fatbin")
        gencode = [f"-gencode=arch=compute_{a},code=sm_{a}" for a in ARCHS]
        r = subprocess.run([nvcc, "-fatbin", *gencode, "-o", out, name + ".cu"], cwd=HERE,
                           capture_output=True, text=True, timeout=300, env=dict(os.environ, TMPDIR=d))
        if r.returncode:
            raise RuntimeError(f"{nvcc} failed (rc {r.returncode}): {r.stderr.strip()[-2000:]}")
        with open(out, "rb") as fh:
            return fh.read()


def record(nvcc_version: str, name: str, image: bytes) -> dict:
    with open(paths(name)[0], "rb") as fh:
        source = fh.read()
    return {"source_sha256": sha256(source), "fatbin_sha256": sha256(image), "nvcc": nvcc_version,
            "archs": [f"sm_{a}" for a in ARCHS]}


def worker_l2_header_text(source: bytes, image: bytes) -> str:
    """Render ``src/worker/worker_l2_fatbin.h`` from ``worker_l2.cu`` and its built fatbin."""
    lines = [
        "/* GENERATED FILE -- DO NOT EDIT BY HAND.",
        " * Source: python/kernelbox/worker_l2.cu via python -m kernelbox._fatbins.",
        " */",
        "#ifndef WORKER_L2_FATBIN_H",
        "#define WORKER_L2_FATBIN_H",
        "",
        "#include <stddef.h>",
        "",
        "static const char g_l2_read_src[] =",
    ]
    for raw_line in source.decode("utf-8").splitlines(keepends=True):
        esc = raw_line.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
        lines.append(f'"{esc}"')
    lines[-1] += ";"
    lines.extend(["", "static const unsigned char g_worker_l2_fatbin[] = {"])
    for i in range(0, len(image), 12):
        chunk = ", ".join(f"0x{b:02x}" for b in image[i:i + 12])
        lines.append(f"    {chunk},")
    lines.extend([
        "};",
        "static const size_t g_worker_l2_fatbin_len = sizeof(g_worker_l2_fatbin);",
        "",
        "#endif /* WORKER_L2_FATBIN_H */",
        "",
    ])
    return "\n".join(lines)


def _check(nvcc: str, version: str, name: str) -> bool:
    image = build(nvcc, name)
    print(f"{name}: nvcc {nvcc} ({version}): {len(image)} bytes, sha256 {sha256(image)}")
    fatbin = paths(name)[1]
    if not os.path.exists(fatbin):
        print(f"{name}: there is no committed fatbin at {fatbin}; run the producer without --check")
        return False
    with open(fatbin, "rb") as fh:
        same = fh.read() == image
    if same and name == "worker_l2" and os.path.isdir(os.path.dirname(_WORKER_L2_HEADER)):
        with open(paths(name)[0], "rb") as fh:
            want_h = worker_l2_header_text(fh.read(), image)
        have_h = open(_WORKER_L2_HEADER, "r", encoding="utf-8").read() if os.path.exists(_WORKER_L2_HEADER) else None
        same = have_h == want_h
    print(f"{name}: the committed fatbin is this build" if same
          else f"{name}: the committed fatbin is NOT this build")
    return same


def _write(nvcc: str, version: str, name: str) -> bool:
    image = build(nvcc, name)
    print(f"{name}: nvcc {nvcc} ({version}): {len(image)} bytes, sha256 {sha256(image)}")
    again = build(nvcc, name)
    if again != image:
        print(f"{name}: refused: a second build differs (sha256 {sha256(again)}), so the build is "
              "not deterministic")
        return False
    _source, fatbin, rec = paths(name)
    with open(fatbin, "wb") as fh:
        fh.write(image)
    with open(rec, "w") as fh:
        json.dump(record(version, name, image), fh, indent=1)
        fh.write("\n")
    if name == "worker_l2":
        with open(_source, "rb") as fh:
            hdr = worker_l2_header_text(fh.read(), image)
        with open(_WORKER_L2_HEADER, "w", encoding="utf-8") as fh:
            fh.write(hdr)
    print(f"{name}: wrote {fatbin} and {rec}; a second build gave the same bytes")
    return True


def main(argv=None) -> int:
    from rsi_core import toolkit
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="compare each build with the committed fatbin")
    args = ap.parse_args(argv)
    nvcc = toolkit.cuda_tool("nvcc")
    if nvcc is None:
        print(f"refused: no nvcc (rsi_core.toolkit.cuda_tool): install the pinned toolkit "
              f"{toolkit.VERSION} under {toolkit.ROOT}")
        return 2
    version = toolkit.tool_version(nvcc)
    if version != toolkit.VERSION:     # cuda_tool falls back to PATH and the other toolkits
        print(f"refused: {nvcc} is nvcc {version}, not the pinned {toolkit.VERSION} "
              f"(rsi_core.toolkit.VERSION): install the pinned toolkit under {toolkit.ROOT}")
        return 2
    step = _check if args.check else _write
    # every name is built, so one run reports each fatbin that differs
    return 0 if all([step(nvcc, version, name) for name in NAMES]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
