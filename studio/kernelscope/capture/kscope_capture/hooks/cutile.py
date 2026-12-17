"""cuTile (cuda-tile): wrap ``cuda.tile._compile.compile_tile``.

The JIT and the AOT export both import ``compile_tile`` from its module at call time, so
replacing the attribute sees every build. It is private: the wrapper passes everything through
and reads only ``cubin`` and ``kernel_signatures`` (tested on cuda-tile 1.6). Without it the
capture says so once and polls ``CUDA_TILE_TEMP_DIR`` for new cubins (missing disk-cache hits).
The Tile IR comes from the cubin's ``.nv.tileir.debug_txt``; line info is always on.

Launches (docs §8.2): ``cuda.tile.launch`` is wrapped in its namespace; the window names buffers
from the Python signature and ``args``. cuTile's parameters are flat and its TMA maps are built
from them in ``.nv.host`` code, so patching pointers is the whole replay (F8). A ``launch`` bound
by name before enabling runs unwrapped, still recorded by CUPTI.
"""
from __future__ import annotations

import os
import threading
import time

NAME = "cutile"


def _dt(d) -> str:
    s = str(d)
    return s.rsplit(".", 1)[-1] if s else "?"


def param_spec(signature, pyfunc=None) -> list[dict] | None:
    """cuTile's flat ABI: per array a pointer then shapes and strides (index dtype), scalars as
    themselves, constants folded away; None for an unknown parameter kind."""
    params = getattr(signature, "parameters", None)
    if params is None:
        return None
    try:
        import inspect
        names = list(inspect.signature(pyfunc).parameters) if pyfunc else []
    except (TypeError, ValueError):
        names = []
    spec: list[dict] = []
    for i, p in enumerate(params):
        name = names[i] if i < len(names) else f"arg{i}"
        kind = type(p).__name__
        if kind == "ArrayConstraint":
            iw = "i64" if "64" in _dt(p.index_dtype) else "i32"
            spec.append({"name": name, "kind": "ptr", "elem": _dt(p.dtype)})
            spec += [{"name": f"{name}.shape{d}", "kind": "scalar", "elem": iw}
                     for d in range(p.ndim)]
            spec += [{"name": f"{name}.stride{d}", "kind": "scalar", "elem": iw}
                     for d in range(p.ndim)]
        elif kind == "ScalarConstraint":
            spec.append({"name": name, "kind": "scalar", "elem": _dt(p.dtype)})
        elif kind == "ConstantConstraint" or isinstance(p, (int, float, bool)):
            continue
        else:
            return None
    return spec


def on_result(rt, ann_func, signatures, sm_arch, result) -> None:
    from .. import assemble, cubin as C
    cubin = getattr(result, "cubin", None)
    if not cubin:
        return
    cubin = bytes(cubin)
    pyfunc = getattr(ann_func, "pyfunc", ann_func)
    name = getattr(pyfunc, "__name__", None) or "kernel"
    sigs = list(getattr(result, "kernel_signatures", None) or signatures or [])
    facts = C.kernels(cubin)
    meta = {}
    for sig in sigs:
        sym = getattr(sig, "symbol", None)
        if sym in facts:
            spec = param_spec(sig, pyfunc)
            meta[sym] = {"name": name, "spec": spec, "smem_dynamic": 0}
    tir = C.tileir_text(cubin)
    rt.capture(cubin=cubin, subject=assemble.subject("cutile", name), dsl="cutile",
               version=_version(), kernel_meta=meta,
               ir=[("tileir", "tileir", tir)] if tir else [],
               options={"sm_arch": sm_arch}, env_prefixes=("CUDA_TILE_",))


def _version() -> str:
    try:
        from importlib.metadata import version
        return version("cuda-tile")
    except Exception:            # noqa: BLE001
        try:
            import cuda.tile as ct
            return str(getattr(ct, "__version__", "unknown"))
        except Exception:        # noqa: BLE001
            return "unknown"


def install(get_rt) -> str:
    import cuda.tile._compile as mod
    orig = getattr(mod, "compile_tile", None)
    if orig is None or not callable(orig):
        return _fallback(get_rt)
    if getattr(orig, "_kscope_capture", False):
        return "already installed"

    def compile_tile(ann_func, signatures, sm_arch=None, *args, **kwargs):
        result = orig(ann_func, signatures, sm_arch, *args, **kwargs)
        try:
            rt = get_rt()
            if rt is not None:
                try:
                    on_result(rt, ann_func, signatures, sm_arch, result)
                except Exception as e:   # noqa: BLE001
                    nm = getattr(getattr(ann_func, "pyfunc", ann_func), "__name__", "?")
                    rt.warn_once(f"cutile.{nm}", "hook",
                                 f"capture failed: {type(e).__name__}: {e}")
        except Exception:        # noqa: BLE001 - never into the user's compile
            pass
        return result

    compile_tile._kscope_capture = True
    compile_tile._kscope_orig = orig
    mod.compile_tile = compile_tile
    what = f"cutile {_version()}: compile_tile wrapper"
    try:
        if _wrap_launch(get_rt):
            what += " + cuda.tile.launch window"
    except Exception as e:       # noqa: BLE001
        from ..runtime import say
        say(f"cutile: launch window not installed ({type(e).__name__}: {e}); CUPTI "
            "still records launches, with allocator names")
    return what


_launch_orig = None


def _wrap_launch(get_rt) -> bool:
    """Wrap ``cuda.tile.launch`` in the package namespace (installed right after import)."""
    import sys
    global _launch_orig
    ct = sys.modules.get("cuda.tile")
    orig = getattr(ct, "launch", None) if ct is not None else None
    if orig is None or getattr(orig, "_kscope_capture", False):
        return False

    def launch(stream, grid, kernel, kernel_args, *rest, **kw):
        try:
            rt = get_rt()
            lc = rt.launches if rt is not None else None
        except Exception:        # noqa: BLE001
            lc = None
        if lc is None:
            return orig(stream, grid, kernel, kernel_args, *rest, **kw)
        import inspect
        from .. import assemble, launch as L
        pyfunc = (getattr(kernel, "_pyfunc", None) or getattr(kernel, "pyfunc", None)
                  or kernel)
        name = getattr(pyfunc, "__name__", None) or "kernel"

        def named():
            try:
                names = [n for n, p in inspect.signature(pyfunc).parameters.items()
                         if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]
            except (TypeError, ValueError):
                names = []
            out = []
            for i, a in enumerate(kernel_args if isinstance(kernel_args, (tuple, list))
                                  else ()):
                out += L.named_from(names[i] if i < len(names) else f"arg{i}", a)
            return out

        def run_on_stream(s):
            torch = sys.modules.get("torch")
            st = torch.cuda.ExternalStream(s) if torch is not None and isinstance(
                stream, torch.cuda.Stream) else s
            return orig(st, grid, kernel, kernel_args, *rest, **kw)

        return lc.call("cuda.tile.launch",
                       lambda: orig(stream, grid, kernel, kernel_args, *rest, **kw),
                       named=named, subject=assemble.subject("cutile", name),
                       run_on_stream=run_on_stream)

    launch._kscope_capture = True
    launch._kscope_orig = orig
    ct.launch = launch
    _launch_orig = orig
    return True


def uninstall() -> None:
    import sys
    import cuda.tile._compile as mod
    cur = getattr(mod, "compile_tile", None)
    if getattr(cur, "_kscope_capture", False):
        mod.compile_tile = cur._kscope_orig
    ct = sys.modules.get("cuda.tile")
    if ct is not None and getattr(getattr(ct, "launch", None), "_kscope_capture", False):
        ct.launch = ct.launch._kscope_orig
    _Poller.stop_all()


# the fallback: poll the temp directory
class _Poller(threading.Thread):
    instances: list["_Poller"] = []

    def __init__(self, get_rt, path: str, every: float = 0.5):
        super().__init__(name="kscope_capture-cutile", daemon=True)
        self.get_rt, self.path, self.every = get_rt, path, every
        self.seen: set[str] = set()
        self._stop_evt = threading.Event()
        try:
            self.seen = {f for f in os.listdir(path) if f.endswith(".cubin")}
        except OSError:
            pass

    def run(self):
        while not self._stop_evt.wait(self.every):
            self.scan()

    def scan(self):
        from .. import assemble
        rt = self.get_rt()
        try:
            names = sorted(f for f in os.listdir(self.path) if f.endswith(".cubin"))
        except OSError:
            return
        for f in names:
            if f in self.seen:
                continue
            p = os.path.join(self.path, f)
            try:
                s1 = os.path.getsize(p)
                time.sleep(0.05)
                if os.path.getsize(p) != s1 or s1 == 0:
                    continue
                with open(p, "rb") as fh:
                    cubin = fh.read()
            except OSError:
                continue
            self.seen.add(f)
            if rt is None:
                continue
            from .. import cubin as C
            syms = sorted(C.kernels(cubin)) if cubin[:4] == b"\x7fELF" else []
            if not syms:
                continue
            name = syms[0].split("_Kt")[0] if "_Kt" in syms[0] else syms[0]
            tir = C.tileir_text(cubin)
            rt.capture(cubin=cubin, subject=assemble.subject("cutile", name), dsl="cutile",
                       version=_version(), ir=[("tileir", "tileir", tir)] if tir else [],
                       options={"captured_by": "temp-dir poll"}, env_prefixes=("CUDA_TILE_",))

    def stop(self):
        self._stop_evt.set()

    @classmethod
    def stop_all(cls):
        for p in cls.instances:
            p.stop()
        cls.instances.clear()


def _fallback(get_rt) -> str:
    rt = get_rt()
    path = os.environ.get("CUDA_TILE_TEMP_DIR")
    if not path:
        try:
            from cuda.tile._context import default_tile_context
            path = default_tile_context.config.temp_dir
        except Exception:        # noqa: BLE001
            path = None
    msg = ("cuda.tile._compile.compile_tile is missing in cuda-tile "
           f"{_version()}; falling back to watching the temp dir")
    if rt is not None:
        rt.warn_once("cutile", "fallback", msg + (f" {path}" if path else
                                                  " (none found: cuTile builds are not captured)"))
    if not path:
        return "cutile: not captured (no compile_tile, no temp dir)"
    p = _Poller(get_rt, path)
    _Poller.instances.append(p)
    p.start()
    return f"cutile {_version()}: temp-dir poll {path}"
