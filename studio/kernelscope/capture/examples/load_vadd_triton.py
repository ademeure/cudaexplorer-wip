"""A Triton program that runs a KernelScope SASS edit of its own kernel (an example).

It computes ``out = x + 2 y`` on float32 vectors with a ``@triton.jit`` kernel launched the
usual way (``vadd_kernel[grid](...)``), checks the result against torch, times the kernel with
CUDA events and prints one JSON line. On a GPU::

    python load_vadd_triton.py                                          # the kernel as built
    python -m kscope_capture run --load kscope_load load_vadd_triton.py  # with the edit loaded

``loaded_cubin_sha256`` is the cubin Triton handed the driver: the edit's sha256 when the loader
swapped it, ``built_cubin_sha256`` otherwise. ``driver_images`` names the cubin each kernel
launch ran, as the driver itself reports it (``driver_images.py``, through CUPTI), which does not
depend on the loader's word. ``--changed`` builds a kernel with other code under the
same name (``x + 3 y``), which the loader must refuse.

``--build-only --arch sm_100a`` builds the kernel as the GPU run's JIT does, with no GPU, so the
build can be captured and imported into KernelScope on a machine without one::

    KSCOPE_URL=... python -m kscope_capture run load_vadd_triton.py --build-only --arch sm_100a

Import a build made with the same Triton version as the GPU run, or the loader refuses it
because the code differs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys

import triton
import triton.language as tl

BLOCK = 1024
CHANGED = "--changed" in sys.argv
SCALE = 3.0 if CHANGED else 2.0

if CHANGED:
    @triton.jit
    def vadd_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
        offs = tl.program_id(axis=0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        y = tl.load(y_ptr + offs, mask=mask)
        tl.store(out_ptr + offs, x + y * 3.0, mask=mask)
else:
    @triton.jit
    def vadd_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
        offs = tl.program_id(axis=0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        y = tl.load(y_ptr + offs, mask=mask)
        tl.store(out_ptr + offs, x + y * 2.0, mask=mask)


def _sha(data) -> str | None:
    return hashlib.sha256(bytes(data)).hexdigest() if isinstance(data, (bytes, bytearray)) \
        else None


def _loaded_edits() -> list[str]:
    """The edits kscope_capture's loader swapped in, when it runs in this process."""
    kc = sys.modules.get("kscope_capture")
    loader = kc.get_loader() if kc is not None else None
    return [f"{r['subject']} p{r['patch_id']}" for r in (loader.report() if loader else [])
            if r["loaded"]]


def _driver_images():
    """Start recording the cubins the driver is given (driver_images.py, beside this file): the
    proof of what ran that does not ask the loader."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    try:
        import driver_images
    except ImportError as e:
        return None, f"driver_images.py is not importable ({e})"
    rec = driver_images.DriverImages()
    why = rec.start()
    return (None, why) if why else (rec, None)


def build_only(n: int, arch: str) -> dict:
    """Build the kernel the JIT builds for ``arch`` without a GPU. The JIT asks the driver for
    the target and the device, so a stand-in driver names them, and stand-in arguments carry the
    dtype and 16-byte alignment that the GPU run's tensors have."""
    from triton.backends.compiler import GPUTarget
    from triton.runtime import driver
    cc = int(re.fullmatch(r"sm_(\d+)[af]?", arch).group(1))

    class _Driver:
        def get_current_target(self):
            return GPUTarget("cuda", cc, 32)

        def get_current_device(self):
            return 0

        def get_current_stream(self, device=None):
            return 0

    class _Ptr:
        dtype = tl.float32

        def __init__(self, addr):
            self.addr = addr

        def data_ptr(self):
            return self.addr

    driver.set_active(_Driver())
    k = vadd_kernel.warmup(_Ptr(1 << 20), _Ptr(2 << 20), _Ptr(3 << 20), n, BLOCK=BLOCK,
                           grid=(triton.cdiv(n, BLOCK),))
    return {"program": "load_vadd_triton", "build_only": True, "arch": arch,
            "triton": triton.__version__, "built_cubin_sha256": _sha(k.asm["cubin"]),
            "ok": True}


def run_gpu(n: int, iters: int) -> dict:
    images, why = _driver_images()       # before the first kernel loads
    import torch
    x = torch.randn(n, device="cuda")
    y = torch.randn(n, device="cuda")
    out = torch.empty_like(x)
    grid = (triton.cdiv(n, BLOCK),)
    k = vadd_kernel[grid](x, y, out, n, BLOCK=BLOCK)
    torch.cuda.synchronize()
    ref = x + y * SCALE
    err = (out - ref).abs().max().item()
    for _ in range(10):
        vadd_kernel[grid](x, y, out, n, BLOCK=BLOCK)
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        vadd_kernel[grid](x, y, out, n, BLOCK=BLOCK)
    stop.record()
    torch.cuda.synchronize()
    us = start.elapsed_time(stop) * 1000.0 / iters
    major, minor = torch.cuda.get_device_capability()
    return {"program": "load_vadd_triton", "changed": CHANGED, "gpu": torch.cuda.get_device_name(),
            "arch": f"sm_{major}{minor}", "triton": triton.__version__, "n": n,
            "ok": err <= 1e-5, "max_abs_err": err, "us_per_launch": round(us, 3),
            "gbps": round(3 * 4 * n / us / 1e3, 1),
            "built_cubin_sha256": _sha(k.asm["cubin"]),
            "loaded_cubin_sha256": _sha(k.kernel), "loaded_edits": _loaded_edits(),
            "driver_images": images.report() if images else {"error": why}}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=1 << 26, help="elements (a multiple of 16)")
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--build-only", action="store_true", help="build for --arch, no GPU")
    ap.add_argument("--arch", default="sm_100a")
    ap.add_argument("--changed", action="store_true", help="other code under the same name")
    a = ap.parse_args()
    rec = build_only(a.n, a.arch) if a.build_only else run_gpu(a.n, a.iters)
    print(json.dumps(rec), flush=True)
    return 0 if rec["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
