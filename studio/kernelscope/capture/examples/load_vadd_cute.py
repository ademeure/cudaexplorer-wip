"""A CuTe DSL program that runs a KernelScope SASS edit of its own kernel (an example).

It computes ``c = a + 2 b`` on float32 vectors with a ``@cute.kernel``, compiled once with
``cute.compile`` from pointer and size types (as GPU MODE submissions do) and called with torch
tensors' addresses. It checks the result against torch, times the kernel with CUDA events and
prints one JSON line. On a GPU::

    python load_vadd_cute.py                                          # the kernel as built
    python -m kscope_capture run --load kscope_load load_vadd_cute.py  # with the edit loaded

``loaded_edits`` names the edits the loader swapped in, and ``driver_images`` the cubin each
kernel launch ran, as the driver itself reports it (``driver_images.py``, through CUPTI), which
does not depend on the loader's word. ``--changed`` builds a kernel with other code under the
same name (``a + 3 b``), which the loader must refuse. ``--tvm-ffi`` compiles it as a TVM FFI
function (``options="--enable-tvm-ffi"``, which needs ``apache-tvm-ffi``), whose host code
CuTe DSL exports again to an object file, so the edit must reach that path too.

``--build-only --arch sm_100a`` runs the same ``cute.compile`` with no GPU, so the build can be
captured and imported into KernelScope on a machine without one::

    KSCOPE_URL=... python -m kscope_capture run load_vadd_cute.py --build-only --arch sm_100a

Import a build made with the same nvidia-cutlass-dsl version as the GPU run, or the loader
refuses it because the code differs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

if "--build-only" in sys.argv and not os.environ.get("CUTE_DSL_ARCH"):
    # with no GPU, CuTe DSL builds for the arch this names (read when cutlass is imported)
    _a = sys.argv[sys.argv.index("--arch") + 1] if "--arch" in sys.argv else "sm_100a"
    os.environ["CUTE_DSL_ARCH"] = _a

import cutlass                                   # noqa: E402
import cutlass.cute as cute                      # noqa: E402
from cutlass.cute.runtime import make_ptr        # noqa: E402

THREADS = 128
CHANGED = "--changed" in sys.argv
TVM_FFI = "--tvm-ffi" in sys.argv
SCALE = 3.0 if CHANGED else 2.0

if CHANGED:
    @cute.kernel
    def vadd_kernel(gA: cute.Tensor, gB: cute.Tensor, gC: cute.Tensor, n: cutlass.Int32):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        i = bidx * THREADS + tidx
        if i < n:
            gC[i] = gA[i] + gB[i] * 3.0
else:
    @cute.kernel
    def vadd_kernel(gA: cute.Tensor, gB: cute.Tensor, gC: cute.Tensor, n: cutlass.Int32):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        i = bidx * THREADS + tidx
        if i < n:
            gC[i] = gA[i] + gB[i] * 2.0


@cute.jit
def vadd(a: cute.Pointer, b: cute.Pointer, c: cute.Pointer, n: cutlass.Int32):
    layout = cute.make_layout(n)
    vadd_kernel(cute.make_tensor(a, layout), cute.make_tensor(b, layout),
                cute.make_tensor(c, layout), n).launch(
        grid=((n + THREADS - 1) // THREADS, 1, 1), block=(THREADS, 1, 1))


def _ptr(addr: int):
    return make_ptr(cutlass.Float32, addr, cute.AddressSpace.gmem, assumed_align=16)


def compile_vadd():
    """One build for every size and address: the pointers and n are runtime values."""
    if TVM_FFI:
        return cute.compile(vadd, _ptr(0), _ptr(0), _ptr(0), cutlass.Int32(1),
                            options="--enable-tvm-ffi")
    return cute.compile(vadd, _ptr(0), _ptr(0), _ptr(0), cutlass.Int32(1))


def _built_sha(compiled) -> dict:
    """``{"built_cubin_sha256": …}`` read from the compiled module, which keeps the cubin CuTe DSL
    built (needs kscope_capture, which reads the fatbin it sits in), or
    ``{"built_cubin_error": …}`` saying why it cannot be read."""
    try:
        from cutlass._mlir import ir
        from kscope_capture import load as L
        from kscope_capture.hooks.cutedsl_load import binary_globals
        found = list(binary_globals(compiled.ir_module, ir))
        if len(found) != 1:
            return {"built_cubin_error": f"the module holds {len(found)} binaries, not one"}
        data = found[0][1]
        elfs = [data] if data[:4] == L.ELF_MAGIC else L.fatbin_cubins(data)[0]
        if len(elfs) != 1:
            return {"built_cubin_error": f"the binary holds {len(elfs)} cubins, not one"}
        return {"built_cubin_sha256": hashlib.sha256(elfs[0]).hexdigest()}
    except Exception as e:       # noqa: BLE001 - a report field, not the result
        return {"built_cubin_error": f"{type(e).__name__}: {e}"}


def _tvm_ffi_version() -> str | None:
    try:
        from importlib.metadata import version
        return version("apache-tvm-ffi")
    except Exception:            # noqa: BLE001
        return None


def _loaded_edits() -> list[str]:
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


def _version() -> str:
    try:
        from importlib.metadata import version
        return version("nvidia-cutlass-dsl")
    except Exception:            # noqa: BLE001
        return "unknown"


def build_only(arch: str) -> dict:
    compiled = compile_vadd()
    built = _built_sha(compiled)
    return {"program": _program(), "build_only": True, "arch": arch, "cutlass_dsl": _version(),
            **built, "ok": "built_cubin_sha256" in built}


def run_gpu(n: int, iters: int) -> dict:
    images, why = _driver_images()       # before the first kernel loads
    import torch
    compiled = compile_vadd()
    a = torch.randn(n, device="cuda")
    b = torch.randn(n, device="cuda")
    c = torch.empty_like(a)
    # a TVM FFI function takes the size as a plain int, and converts the pointers itself
    args = (_ptr(a.data_ptr()), _ptr(b.data_ptr()), _ptr(c.data_ptr()),
            n if TVM_FFI else cutlass.Int32(n))
    compiled(*args)              # no stream argument: the legacy default stream, torch's too
    torch.cuda.synchronize()
    err = (c - (a + b * SCALE)).abs().max().item()
    for _ in range(10):
        compiled(*args)
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        compiled(*args)
    stop.record()
    torch.cuda.synchronize()
    us = start.elapsed_time(stop) * 1000.0 / iters
    major, minor = torch.cuda.get_device_capability()
    return {"program": _program(), "changed": CHANGED, "gpu": torch.cuda.get_device_name(),
            "arch": f"sm_{major}{minor}", "cutlass_dsl": _version(),
            "tvm_ffi": _tvm_ffi_version() if TVM_FFI else None, "n": n,
            "ok": err <= 1e-5, "max_abs_err": err, "us_per_launch": round(us, 3),
            "gbps": round(3 * 4 * n / us / 1e3, 1), **_built_sha(compiled),
            "loaded_edits": _loaded_edits(),
            "driver_images": images.report() if images else {"error": why}}


def _program() -> str:
    return "load_vadd_cute_tvm_ffi" if TVM_FFI else "load_vadd_cute"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=1 << 26, help="elements")
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--build-only", action="store_true", help="build for --arch, no GPU")
    ap.add_argument("--arch", default="sm_100a")
    ap.add_argument("--changed", action="store_true", help="other code under the same name")
    ap.add_argument("--tvm-ffi", action="store_true",
                    help="compile as a TVM FFI function (needs apache-tvm-ffi)")
    a = ap.parse_args()
    rec = build_only(a.arch) if a.build_only else run_gpu(a.n, a.iters)
    print(json.dumps(rec), flush=True)
    return 0 if rec["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
