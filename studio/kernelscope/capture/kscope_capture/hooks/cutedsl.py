"""CuTe DSL (nvidia-cutlass-dsl): wrap ``cute.compile``.

There is no public build hook; every ``cute.compile`` goes through
``CompileCallable._compile`` (always fresh), which the capture wraps for one call: it turns on
``--generate-line-info`` (debug sections only; ``tests/test_capture.py`` compares the SASS),
asks for PTX, cubin and ``ir-debug`` MLIR in a private temp dir, then restores every option and
collects the files. A ``KEEP`` artifact the user asked for is read where they asked for it.

Launch facts come from the MLIR (``cutlass_launch_facts``: block, cluster; a constant
``dynamicSmemBytes``). A ``@cute.jit`` function called directly is not captured (forcing
artifacts would disable its JIT cache). Launches (docs §8.2): the compiled class gets a
``__call__`` wrapper opening a recorded-call window that names buffers from the signature and,
for the stream-capture fallback, swaps a ``CUstream``; a call without one launches on the legacy
stream, which only CUPTI records (F10).
"""
from __future__ import annotations

import os
import re
import shutil
import tempfile
import threading

NAME = "cutedsl"
_lock = threading.RLock()
_active = threading.local()


# launch facts from the ir-debug MLIR
_KERNEL_RE = re.compile(r"cuda\.kernel @([A-Za-z0-9_$.]+)\(")
_FACT_RE = re.compile(r"(exact_block_dim|exact_cluster_dim) = array<i64: ([0-9, ]+)>")
_LAUNCH_RE = re.compile(r"cuda\.launch_ex @(?:[A-Za-z0-9_]+::)?@([A-Za-z0-9_$.]+)<(%[A-Za-z0-9_]+)>")
_DEF_RE = r"^\s*{} = (.*)$"


def _const(lines: list[str], ssa: str, before: int, depth: int = 0) -> int | None:
    m = re.fullmatch(r"%c(-?[0-9]+)(?:_[a-z0-9]+)?(?:_[0-9]+)?", ssa)
    if m:
        return int(m.group(1))
    if depth > 4:
        return None
    pat = re.compile(_DEF_RE.format(re.escape(ssa)))
    for i in range(before - 1, -1, -1):
        d = pat.match(lines[i])
        if not d:
            continue
        rhs = d.group(1)
        c = re.match(r"arith\.constant (-?[0-9]+)\b", rhs)
        if c:
            return int(c.group(1))
        c = re.match(r"arith\.(?:extsi|extui|trunci|index_cast\w*) (%[A-Za-z0-9_]+)", rhs)
        if c:
            return _const(lines, c.group(1), i, depth + 1)
        return None
    return None


def launch_facts(mlir: str) -> dict[str, dict]:
    out: dict[str, dict] = {}
    lines = mlir.splitlines()
    for line in lines:
        k = _KERNEL_RE.search(line)
        if not k:
            continue
        f = out.setdefault(k.group(1), {})
        for key, vals in _FACT_RE.findall(line):
            dims = [int(x) for x in vals.split(",")]
            f["block" if key == "exact_block_dim" else "cluster"] = (dims + [1, 1])[:3]
    for i, line in enumerate(lines):
        m = _LAUNCH_RE.search(line)
        if not m:
            continue
        sym, cfg = m.groups()
        for j in range(i - 1, max(-1, i - 400), -1):
            if re.match(_DEF_RE.format(re.escape(cfg)), lines[j]) and \
                    "launch_cfg.create" in lines[j]:
                f = out.setdefault(sym, {})
                s = re.search(r"dynamicSmemBytes = (%[A-Za-z0-9_]+)", lines[j])
                if s:
                    v = _const(lines, s.group(1), j)
                    if v is not None:
                        f["smem_dynamic"] = v
                # before 4.6: block from the create's blockDim, cluster from cluster_dim
                if "block" not in f:
                    d = _dims(lines, re.search(r"blockDim = \(([^)]*)\)", lines[j]), j)
                    if d:
                        f["block"] = d
                if "cluster" not in f:
                    pat = re.compile(r"cuda\.launch_cfg\.cluster_dim\[" + re.escape(cfg)
                                     + r"\] \(([^)]*)\)")
                    for k in range(j + 1, i):
                        d = _dims(lines, pat.search(lines[k]), k)
                        if d:
                            f["cluster"] = d
                            break
                break
    return out


def _dims(lines: list[str], m, at: int) -> list[int] | None:
    if not m:
        return None
    vals = [_const(lines, v.strip(), at) for v in m.group(1).split(",")]
    if len(vals) != 3 or any(v is None for v in vals):
        return None
    return vals


def kernel_name(symbol: str, candidates: set[str]) -> str | None:
    """The longest user function name fitting CuTe's ``kernel_cutlass_<name>_<types>_N``."""
    body = symbol[len("kernel_"):] if symbol.startswith("kernel_") else symbol
    body = body[len("cutlass_"):] if body.startswith("cutlass_") else body
    best = None
    for c in candidates:
        if (body == c or body.startswith(c + "_")) and (best is None or len(c) > len(best)):
            best = c
    return best


# the wrapper
def _dsl_singletons():
    try:
        from cutlass.base_dsl.dsl import DSLSingletonMeta
        return [d for d in list(DSLSingletonMeta._instances.values())
                if hasattr(d, "envar")]
    except Exception:            # noqa: BLE001
        return []


def set_dump_paths(opts_cls, o, d: str, function_name: str, arch, ext: str,
                   full: str) -> None:
    """Point a Keep option at ``<d>/<function_name>`` and its ``full_<ext>_path`` at
    ``<d>/<function_name>.<arch>.<ext>`` as CuTe DSL does (``_set_artifact_dump_paths`` from 4.6,
    else inline)."""
    setter = getattr(opts_cls, "_set_artifact_dump_paths", None)
    if setter is not None:
        setter(o, d, function_name, arch, ext, full)
        return
    o.dump_path = os.path.join(d, f"{function_name}")
    setattr(o, full, os.path.join(d, f"{function_name}.{arch}.{ext}"))


class _Forced:

    def __init__(self):
        self.dir = tempfile.mkdtemp(prefix="kscope-cute-")
        self.envar_saved: list[tuple[object, str, object]] = []
        self.opt_saved: list[tuple[object, object, object]] = []
        self.owned: set[str] = set()      # artifacts we asked for (ptx, cubin, ir)
        self.user_keep: bool = False
        self.user_lineinfo: bool = False
        self.ir_where: tuple[str, str] | None = None   # (dump dir, function name)
        self.ir_before: dict[str, tuple] = {}          # the IR files already in the user's own dump dir

    def enter(self):
        for dsl in _dsl_singletons():
            ev = dsl.envar
            user_keep = any(getattr(ev, a, False) for a in
                            ("keep_ir", "keep_ir_clean", "keep_ptx", "keep_cubin", "keep_sass"))
            self.user_keep |= user_keep
            self.user_lineinfo |= bool(getattr(ev, "lineinfo", False))
            changes = {"lineinfo": True}
            if not getattr(ev, "keep_ir", False):
                changes["keep_ir"] = True
                self.owned.add("ir")
            if user_keep:
                self.ir_before.update(_ir_files(getattr(ev, "dump_dir", None) or self.dir))
            else:
                changes["dump_dir"] = self.dir
            for attr, val in changes.items():
                self.envar_saved.append((ev, attr, getattr(ev, attr, None)))
                setattr(ev, attr, val)

    def force_options(self, opts, envar, function_name):
        """Called right after ``apply_envar_settings`` with its arguments, so dump paths match CuTe's."""
        from cutlass.base_dsl import compiler as cc
        self.ir_where = (getattr(envar, "dump_dir", None) or self.dir, function_name)
        arch = opts.options[cc.GPUArch].value or getattr(envar, "arch", "") or ""
        for cls, ext, full in ((cc.KeepPTX, "ptx", "full_ptx_path"),
                               (cc.KeepCUBIN, "cubin", "full_cubin_path")):
            o = opts.options[cls]
            if o.value:
                continue                      # the user asked for it: leave it
            self.opt_saved.append((o, "value", o.value))
            self.opt_saved.append((o, "dump_path", getattr(o, "dump_path", None)))
            self.opt_saved.append((o, full, getattr(o, full, "")))
            # paths before the switch: an option on without a path fails the compile
            set_dump_paths(type(opts), o, self.dir, function_name, arch, ext, full)
            o.value = True
            self.owned.add(ext)
        li = opts.options[cc.GenerateLineInfo]
        if not li.value:
            self.opt_saved.append((li, "value", li.value))
            li.value = True

    def exit(self):
        for obj, attr, val in reversed(self.opt_saved):
            try:
                setattr(obj, attr, val)
            except Exception:    # noqa: BLE001
                pass
        for ev, attr, val in reversed(self.envar_saved):
            setattr(ev, attr, val)

    def cleanup(self):
        shutil.rmtree(self.dir, ignore_errors=True)


def _ir_files(d: str) -> dict[str, tuple]:
    """{path: (last written, changed, size)} of the IR files CuTe DSL has dumped into ``d``; a file that goes while it is
    read is left out."""
    out = {}
    try:
        with os.scandir(d) as entries:
            for e in entries:
                if not e.name.endswith(".mlir") or e.name.endswith("_clean.mlir"):
                    continue
                try:
                    st = e.stat()
                except OSError:
                    continue
                out[os.path.join(d, e.name)] = (st.st_mtime_ns, st.st_ctime_ns, st.st_size)
    except OSError:
        pass
    return out


def _ir_debug(forced: _Forced) -> str | None:
    """The IR this compile dumped: of the function's files, the newest one this compile wrote or changed. A file that was
    there before and is unchanged is another build's. Nothing is removed from the person's own dump folder: another
    process may share it, so an IR file the capture asked for stays there beside theirs."""
    if forced.ir_where is None:
        return None
    d, fn = forced.ir_where
    mine = [(stamp, p) for p, stamp in _ir_files(d).items()
            if p.endswith(f"_{fn}.mlir") and forced.ir_before.get(p) != stamp]
    for _stamp, p in sorted(mine, reverse=True):
        try:
            with open(p, encoding="utf-8", errors="replace") as fh:
                return fh.read()
        except OSError:
            continue
    return None


def collect(rt, compiled, forced: _Forced, func) -> None:
    from .. import assemble, bundle as B
    art = getattr(compiled, "artifacts", None)
    cubin = getattr(art, "CUBIN", None)
    ptx = getattr(art, "PTX", None)
    if art is not None:
        for field, ext in (("CUBIN", "cubin"), ("PTX", "ptx")):
            if ext in forced.owned:
                try:
                    setattr(art, field, None)
                except Exception:    # noqa: BLE001
                    pass
        if "ir" in forced.owned and getattr(art, "MLIR", None) is not None \
                and not forced.user_keep:
            try:
                art.MLIR = None
            except Exception:        # noqa: BLE001
                pass
    if isinstance(cubin, str):
        cubin = cubin.encode("latin-1")
    if not isinstance(cubin, (bytes, bytearray)) or cubin[:4] != b"\x7fELF":
        return                                     # e.g. a DeviceTarget .o build
    cubin = bytes(cubin)
    if isinstance(ptx, bytes):
        ptx = ptx.decode("utf-8", "replace")
    if not isinstance(ptx, str):
        ptx = None
    mlir = _ir_debug(forced)
    facts = launch_facts(mlir) if mlir else {}
    fn_names: set[str] = set()
    for origin in B.line_table_files(cubin):
        text, _ = assemble.read_source(origin)
        if text:
            fn_names |= set(re.findall(r"^\s*def\s+([A-Za-z_][A-Za-z0-9_]*)", text, re.M))
    from .. import cubin as C
    syms = sorted(C.kernels(cubin))
    meta = {}
    for sym in syms:
        f = dict(facts.get(sym, {}))
        f["name"] = kernel_name(sym, fn_names)
        meta[sym] = f
    host = getattr(func, "__name__", None) or getattr(compiled, "function_name", "kernel")
    if len(syms) == 1 and meta[syms[0]]["name"]:
        name = meta[syms[0]]["name"]
    else:
        name = host
    subject = assemble.subject("cutedsl", name)
    _mark_compiled(compiled, func, subject, cubin)
    rt.capture(cubin=cubin, subject=subject, dsl="cutedsl",
               version=_version(), kernel_meta=meta, ptx=ptx,
               ir=[("cute_mlir", "mlir", mlir)] if mlir else [],
               options={"host_function": host,
                        "line_info": "on (CUTE_DSL_LINEINFO)" if forced.user_lineinfo
                        else "forced on by kscope_capture"},
               env_prefixes=("CUTE_DSL_",))


# launches: the compiled object's __call__
_compiled_info: dict[int, tuple] = {}      # id(compiled) -> (ref, subject, sha, names)
_wrapped_classes: list[tuple[type, object]] = []
_get_rt = None


def _mark_compiled(compiled, func, subject: str, cubin: bytes) -> None:
    import hashlib
    import inspect
    import weakref
    try:
        names = list(inspect.signature(func).parameters)
    except (TypeError, ValueError):
        names = []
    sha = hashlib.sha256(cubin).hexdigest()
    key = id(compiled)
    try:
        ref = weakref.ref(compiled, lambda _r, k=key: _compiled_info.pop(k, None))
    except TypeError:
        ref = None
    _compiled_info[key] = (ref, subject, sha, names)
    _wrap_class(type(compiled))


def _info(obj):
    v = _compiled_info.get(id(obj))
    if v is None or (v[0] is not None and v[0]() is not obj):
        return None
    return v


def _wrap_class(cls: type) -> None:
    # the class defining __call__ (a compile may return an inheriting subclass)
    cls = next((k for k in cls.__mro__ if "__call__" in k.__dict__), None)
    if cls is None or cls is object:
        return
    orig = cls.__dict__["__call__"]
    if getattr(orig, "_kscope_capture", False):
        return

    def __call__(self, *args, **kwargs):
        info = _info(self)
        try:
            rt = _get_rt() if _get_rt is not None else None
            lc = rt.launches if rt is not None and info is not None else None
        except Exception:        # noqa: BLE001
            lc = None
        if lc is None:
            return orig(self, *args, **kwargs)
        from .. import launch as L
        _, subject, sha, names = info

        def named():
            out = []
            for i, a in enumerate(args):
                nm = names[i] if i < len(names) else f"arg{i}"
                out += L.named_from(nm, a)
            for k, a in kwargs.items():
                out += L.named_from(k, a)
            return out

        streams = [i for i, a in enumerate(args) if type(a).__name__ == "CUstream"]
        skw = [k for k, a in kwargs.items() if type(a).__name__ == "CUstream"]

        def run_on_stream(s):
            a2 = list(args)
            for i in streams:
                a2[i] = type(args[i])(s)
            kw2 = dict(kwargs)
            for k in skw:
                kw2[k] = type(kwargs[k])(s)
            return orig(self, *a2, **kw2)

        return lc.call("JitCompiledFunction.__call__" if cls.__name__ == "JitCompiledFunction"
                       else f"{cls.__name__}.__call__",
                       lambda: orig(self, *args, **kwargs), named=named, subject=subject,
                       shas=[sha], run_on_stream=run_on_stream if (streams or skw) else None)

    __call__._kscope_capture = True
    __call__._kscope_orig = orig
    cls.__call__ = __call__
    _wrapped_classes.append((cls, orig))


def _version() -> str:
    try:
        from importlib.metadata import version
        return version("nvidia-cutlass-dsl")
    except Exception:            # noqa: BLE001
        try:
            import cutlass
            return str(getattr(cutlass, "__version__", "unknown"))
        except Exception:        # noqa: BLE001
            return "unknown"


def install(get_rt) -> str:
    from cutlass.base_dsl import compiler as cc
    CC, CO = cc.CompileCallable, cc.CompileOptions
    if getattr(CC._compile, "_kscope_capture", False):
        return "already installed"
    orig_compile, orig_apply = CC._compile, CO.apply_envar_settings

    def apply_envar_settings(self, envar, function_name, *a, **kw):
        r = orig_apply(self, envar, function_name, *a, **kw)
        forced = getattr(_active, "forced", None)
        if forced is not None:
            try:
                forced.force_options(self, envar, function_name)
            except Exception as e:   # noqa: BLE001
                _active.error = e
        return r

    def _compile(self, func, *args, **kwargs):
        try:
            rt = get_rt()
        except Exception:        # noqa: BLE001
            rt = None
        if rt is None or getattr(_active, "forced", None) is not None:
            return orig_compile(self, func, *args, **kwargs)
        with _lock:
            forced = None
            try:
                forced = _Forced()
                forced.enter()
            except Exception as e:   # noqa: BLE001
                if forced is not None:
                    forced.exit()
                    forced.cleanup()
                rt.warn_once(f"cutedsl.{getattr(func, '__name__', '?')}", "hook",
                             f"capture off for this compile: {type(e).__name__}: {e}")
                return orig_compile(self, func, *args, **kwargs)
            _active.forced, _active.error = forced, None
            try:
                try:
                    compiled = orig_compile(self, func, *args, **kwargs)
                finally:
                    _active.forced = None
                    forced.exit()
                try:
                    if _active.error is not None:
                        raise _active.error
                    collect(rt, compiled, forced, func)
                except Exception as e:   # noqa: BLE001
                    rt.warn_once(f"cutedsl.{getattr(func, '__name__', '?')}", "hook",
                                 f"capture failed: {type(e).__name__}: {e}")
            finally:
                forced.cleanup()      # also when the user's compile raised
            return compiled

    global _get_rt
    _get_rt = get_rt
    _compile._kscope_capture = True
    _compile._kscope_orig = orig_compile
    apply_envar_settings._kscope_orig = orig_apply
    CC._compile = _compile
    CO.apply_envar_settings = apply_envar_settings
    return f"cutedsl {_version()}: cute.compile wrapper"


def uninstall() -> None:
    from cutlass.base_dsl import compiler as cc
    if getattr(cc.CompileCallable._compile, "_kscope_capture", False):
        cc.CompileCallable._compile = cc.CompileCallable._compile._kscope_orig
    orig = getattr(cc.CompileOptions.apply_envar_settings, "_kscope_orig", None)
    if orig is not None:
        cc.CompileOptions.apply_envar_settings = orig
    while _wrapped_classes:
        cls, call = _wrapped_classes.pop()
        cls.__call__ = call
    _compiled_info.clear()
