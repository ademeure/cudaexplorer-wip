"""Triton: the public compilation listener (``triton.knobs.compilation.listener``).

Triton calls it after every ``triton.compile`` with the build's cache files, so the capture sees
exactly what the JIT built and rebuilds nothing; a user's earlier listener still runs first.
Cache hits are captured too (the serve dedups); the cache key ignores the source path, so a moved
file ships as a placeholder with one warning (clear ``TRITON_CACHE_DIR`` to rebuild).

Launches (docs §8.2): ``JITFunction.run`` is wrapped, opening a recorded-call window that names
buffers from the bound signature (tensors, a ``TensorDescriptor``'s ``base``), hands the
stream-capture fallback torch's stream, and learns the function handle (``launch_enter_hook``
sees neither arguments nor grid, F9).
"""
from __future__ import annotations

import re

NAME = "triton"
_STAGES = (("source", "mlir"), ("ttir", "mlir"), ("ttgir", "mlir"), ("llir", "llvm"))
_TD = re.compile(r"^tensordesc<\w+\[([0-9, ]+)\]")


def param_spec(signature: dict, n_kparams: int) -> list[dict] | None:
    """The DSL params in ABI order, or None for an unknown type; hidden trailing pointers are
    named by the cubin's surplus (Triton 3.7+: global then profile scratch)."""
    spec: list[dict] = []
    for name, ty in signature.items():
        ty = str(ty)
        if ty == "constexpr":
            continue
        if ty.startswith("*"):
            spec.append({"name": name, "kind": "ptr", "elem": ty.lstrip("*k")})
        elif ty.startswith("tensordesc"):
            m = _TD.match(ty)
            if not m:
                return None
            nd = len(m.group(1).split(","))
            # a host TensorDescriptor: the 128 B CUtensorMap, then shape and strides
            spec.append({"name": name, "kind": "tensormap", "bytes": 128})
            spec += [{"name": f"{name}.shape{d}", "kind": "scalar", "elem": "i32"}
                     for d in range(nd)]
            spec += [{"name": f"{name}.stride{d}", "kind": "scalar", "elem": "i64"}
                     for d in range(nd)]
        elif re.fullmatch(r"[iu](1|8|16|32|64)|fp(16|32|64)|bf16", ty):
            spec.append({"name": name, "kind": "scalar", "elem": ty})
        else:
            return None
    extra = n_kparams - len(spec)
    if extra not in (0, 1, 2):
        return None
    for hname in ("global_scratch", "profile_scratch")[:extra]:
        spec.append({"name": hname, "kind": "ptr", "hidden": True})
    return spec


def spec_options(src) -> dict:
    """The JIT's specialisation and constexprs, keyed by parameter name, as the bundle records
    them (``specialization``, ``constexprs``); the loader compares a build's against them."""
    from .. import assemble
    out = {}
    names = list(sig) if isinstance(sig := getattr(src, "signature", None), dict) else []

    def key(k):
        path = k if isinstance(k, tuple) else (k,)
        if len(path) == 1 and isinstance(path[0], int) and path[0] < len(names):
            return names[path[0]]
        return ",".join(map(str, path))
    for field, opt in (("attrs", "specialization"), ("constants", "constexprs")):
        d = getattr(src, field, None)
        if d:
            out[opt] = {key(k): assemble.json_safe(v) for k, v in d.items()}
    return out


def _md(metadata) -> dict:
    if isinstance(metadata, dict):
        return metadata
    if hasattr(metadata, "_asdict"):
        return metadata._asdict()
    return dict(vars(metadata))


def on_build(rt, *, src, metadata, metadata_group, cache_hit) -> None:
    from .. import assemble, cubin as C
    md = _md(metadata)
    name = md.get("name") or "kernel"
    cubin_file = next((p for f, p in metadata_group.items() if f.endswith(".cubin")), None)
    if cubin_file is None:
        return                      # another backend (hsaco), or binary not kept
    with open(cubin_file, "rb") as fh:
        cubin = fh.read()

    def text(ext):
        p = metadata_group.get(f"{name}.{ext}")
        if p is None:
            p = next((q for f, q in metadata_group.items() if f.endswith("." + ext)), None)
        if p is None:
            return None
        with open(p, encoding="utf-8", errors="replace") as fh:
            return fh.read()

    ir = [(st, dia, text(st)) for st, dia in _STAGES]
    facts = C.kernels(cubin)
    meta = {}
    if name in facts:
        spec = None
        sig = getattr(src, "signature", None)
        if isinstance(sig, dict):
            spec = param_spec(sig, len(facts[name]["params"]))
        if spec:
            for p in spec:
                if p.get("name") == "global_scratch":
                    p["buffer_bytes"] = int(md.get("global_scratch_size") or 0)
                elif p.get("name") == "profile_scratch":
                    p["buffer_bytes"] = int(md.get("profile_scratch_size") or 0)
        warp = int(md.get("warp_size") or 32)
        meta[name] = {"name": name, "spec": spec, "smem_dynamic": md.get("shared"),
                      "block": [int(md.get("num_warps") or 4) * warp, 1, 1]}
    options = {k: md[k] for k in ("num_warps", "num_ctas", "num_stages", "maxnreg",
                                  "enable_fp_fusion", "arch", "shared", "tmem_size",
                                  "launch_pdl", "launch_cooperative_grid", "hash")
               if k in md}
    options["cache_hit"] = bool(cache_hit)
    options.update(spec_options(src))
    rt.capture(cubin=cubin, subject=assemble.subject("triton", name), dsl="triton",
               version=str(md.get("triton_version") or _version()), kernel_meta=meta,
               ptx=text("ptx"), ir=ir, options=options, env_prefixes=("TRITON_",))


def _warn(rt, metadata, e) -> None:
    try:
        name = _md(metadata).get("name", "?")
    except Exception:            # noqa: BLE001
        name = "?"
    msg = f"capture failed: {type(e).__name__}: {e}"
    if rt is not None:
        rt.warn_once(f"triton.{name}", "hook", msg)
    else:
        from ..runtime import say
        say(f"triton.{name}: {msg}")


def _version() -> str:
    try:
        import triton
        return triton.__version__
    except Exception:            # noqa: BLE001
        return "unknown"


def install(get_rt) -> str:
    """Chain our listener onto ``triton.knobs.compilation.listener``."""
    import triton
    knobs = triton.knobs.compilation
    prev = knobs.listener
    if getattr(prev, "_kscope_capture", False):
        return "already installed"

    def listener(*, src, metadata, metadata_group, times, cache_hit):
        if prev is not None:
            prev(src=src, metadata=metadata, metadata_group=metadata_group, times=times,
                 cache_hit=cache_hit)
        rt = None
        try:
            rt = get_rt()
            if rt is None:
                return
            on_build(rt, src=src, metadata=metadata, metadata_group=metadata_group,
                     cache_hit=cache_hit)
        except Exception as e:   # noqa: BLE001 - never into the user's compile
            _warn(rt, metadata, e)

    listener._kscope_capture = True
    listener._kscope_prev = prev
    knobs.listener = listener
    what = f"triton {_version()}: compilation listener"
    try:
        _wrap_run(get_rt)
        what += " + JITFunction.run launch window"
    except Exception as e:       # noqa: BLE001 - builds are still captured
        from ..runtime import say
        say(f"triton: launch window not installed ({type(e).__name__}: {e}); CUPTI "
            "still records launches, with allocator names")
    return what


def _wrap_run(get_rt) -> None:
    import hashlib
    import inspect
    from triton.runtime.jit import JITFunction
    orig = JITFunction.run
    if getattr(orig, "_kscope_capture", False):
        return

    def run(self, *args, grid=None, warmup=False, **kwargs):
        try:
            rt = get_rt()
            lc = rt.launches if rt is not None else None
        except Exception:        # noqa: BLE001
            lc = None
        if lc is None or warmup:
            return orig(self, *args, grid=grid, warmup=warmup, **kwargs)
        from .. import assemble, launch as L
        fn = getattr(self, "fn", None)
        name = getattr(fn, "__name__", None) or "kernel"

        def named():
            sig = inspect.signature(fn)
            kw = {k: v for k, v in kwargs.items() if k in sig.parameters}
            bound = sig.bind_partial(*args, **kw)
            out = []
            for k, v in bound.arguments.items():
                out += L.named_from(k, v)
            return out

        def run_on_stream(s):
            import torch
            with torch.cuda.stream(torch.cuda.ExternalStream(s)):
                return orig(self, *args, grid=grid, warmup=warmup, **kwargs)

        def after(kernel):
            cub = (getattr(kernel, "asm", None) or {}).get("cubin")
            h = getattr(kernel, "function", None)
            if isinstance(cub, (bytes, bytearray)) and isinstance(h, int):
                return [(h, hashlib.sha256(cub).hexdigest())]
            return []

        torch_ok = "torch" in __import__("sys").modules
        return lc.call("JITFunction.run",
                       lambda: orig(self, *args, grid=grid, warmup=warmup, **kwargs),
                       named=named, subject=assemble.subject("triton", name),
                       run_on_stream=run_on_stream if torch_ok else None, after=after)

    run._kscope_capture = True
    run._kscope_orig = orig
    run.__wrapped__ = orig
    JITFunction.run = run


def uninstall() -> None:
    import triton
    knobs = triton.knobs.compilation
    cur = knobs.listener
    if getattr(cur, "_kscope_capture", False):
        knobs.listener = cur._kscope_prev
    try:
        from triton.runtime.jit import JITFunction
        if getattr(JITFunction.run, "_kscope_capture", False):
            JITFunction.run = JITFunction.run._kscope_orig
    except Exception:            # noqa: BLE001
        pass
