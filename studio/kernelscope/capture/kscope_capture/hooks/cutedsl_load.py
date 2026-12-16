"""CuTe DSL: load an edited cubin in place of the one CuTe DSL built (``kscope_capture.load``).

CuTe DSL embeds each GPU module's binary in the lowered host module as an LLVM global
(``@kernels_binary``: a fatbin holding the cubin), and the host code it JIT-compiles from that
module loads the binary with ``cudaLibraryLoadData`` at the first call. Two steps turn that module
into code that runs, and the loader swaps the binary for each:

* ``Compiler.jit`` builds the execution engine, for a fresh build and a JIT file-cache hit alike;
* ``BaseDSL._build_jit_function`` wraps the engine in the compiled function. The TVM FFI
  function (``--enable-tvm-ffi``) exports the module again there, to an object file it runs in
  place of the engine, so the module must hold the edit then too. The decision is bound when the
  engine is built: the same loader swaps the module for the function even if the loader is
  switched off in between, and this wrapper stays installed for that reason.

During each step the module holds the edited cubin, and it gets the built bytes back right
after, so the compiled object's ``ir_module``, the JIT cache and the file cache never hold the
edit. A function compiled before the loader started keeps the cubin it was built with.

The hook refuses, with :class:`~kscope_capture.load.LoadMismatch`, rather than let a built cubin
run unchecked while a CuTe DSL entry is loaded: a module that launches GPU kernels but holds no
binary the loader can read (another CuTe DSL version's layout), a global of bytes whose value
the loader cannot read whatever it is called, a module that launches an edited kernel that is
not defined in exactly one binary the loader read, a compressed binary, a binary of several cubins one of which an entry names, a TVM FFI
function built from a module the loader could not swap, and a compiler backend other than
``legacy`` (``CUTE_DSL_COMPILER_BACKEND``), which never calls ``Compiler.jit``. A refusal raised
inside a build reaches the program as the :class:`LoadMismatch` it is, not inside the DSL's
internal-error wrapper (``BaseDSL.compile_and_jit``). Checked with nvidia-cutlass-dsl 4.8.0. Not covered: binaries
exported to an object file or a shared library (``export_to_c``) and loaded from it.
"""
from __future__ import annotations

import re
import struct
import threading

NAME = "cutedsl"
#: one swap at a time: a JIT-cache hit hands every thread the same cached module to mutate
_jit_lock = threading.RLock()
#: per thread: the loader whose edit the last ``Compiler.jit`` built its engine from, bound for
#: that build's ``_build_jit_function`` whatever the loader does in between
_state = threading.local()
#: an LLVM global of bytes: where a binary would sit whatever the global is called
_BYTES_TYPE = re.compile(r"!llvm\.array<\d+ x i8>")
#: host functions and globals that only a module launching GPU kernels declares
_GPU_FUNCS = frozenset({"_cudaLibraryLoadData", "_cudaLibraryGetKernel", "cuda_load",
                        "cuda_load_to_device"})


def _attr_names(op) -> list[str]:
    at = op.attributes
    return [at[i].name for i in range(len(at))]


def _sym_name(op, ir) -> str:
    try:
        return ir.StringAttr(op.attributes["sym_name"]).value
    except (KeyError, ValueError, TypeError):
        return ""


def _is_binary(data: bytes) -> bool:
    from ..load import ELF_MAGIC, FATBIN_MAGIC
    return data[:4] == ELF_MAGIC or (len(data) >= 4
                                     and struct.unpack_from("<I", data)[0] == FATBIN_MAGIC)


def _kernels_in(data: bytes) -> set[str]:
    """The entry kernels the cubins in ``data`` define (none when they cannot be read)."""
    from .. import cubin as C
    from ..bundle import BundleError
    from ..load import ELF_MAGIC, fatbin_cubins
    elfs, unreadable = ([data], False) if data[:4] == ELF_MAGIC else fatbin_cubins(data)
    try:
        return set().union(*(C.kernels(e) for e in elfs)) if not unreadable else set()
    except BundleError:
        return set()


def scan(module, ir, edited: frozenset = frozenset()) -> tuple[list, str | None]:
    """``([(operation, bytes)] of each top-level global whose value is a cubin or a fatbin,
    problem)``. ``problem`` says why the module cannot be checked: a global of bytes whose value
    the loader cannot read, or that is named as a binary and is not one; a module that launches
    GPU kernels and holds no binary; or a kernel in ``edited`` (the entries' kernels) that the
    module launches and that is not defined in exactly one binary the loader read."""
    found, problem, launches, handles = [], None, False, []
    for view in module.body.operations:
        op = view.operation
        if op.name == "llvm.func":
            launches = launches or _sym_name(op, ir) in _GPU_FUNCS
            continue
        if op.name != "llvm.mlir.global":
            continue
        names = _attr_names(op)
        sym = _sym_name(op, ir)
        if "cu_attrs" in names:                          # a kernel handle: <module>_<kernel>
            launches = True
            handles.append(sym)
        gtype = str(op.attributes["global_type"]) if "global_type" in names else ""
        if "value" not in names:
            if sym.endswith("_binary") or _BYTES_TYPE.fullmatch(gtype):
                problem = problem or f"the global @{sym} has no value the loader can read"
            continue
        try:
            data = bytes(ir.StringAttr(op.attributes["value"]).value_bytes)
        except (KeyError, ValueError, TypeError):
            if sym.endswith("_binary") or _BYTES_TYPE.fullmatch(gtype):
                problem = problem or (f"the global @{sym} holds bytes the loader cannot read "
                                      "(its value is not a string)")
            continue
        if _is_binary(data):
            found.append((op, data))
        elif sym.endswith("_binary"):
            problem = problem or (f"the binary global @{sym} is neither a cubin nor a fatbin")
    if launches and not found:
        problem = problem or ("the module launches GPU kernels but holds no cubin or fatbin "
                              "global the loader can read")
    launched = [k for k in edited if any(h.endswith("_" + k) for h in handles)]
    if problem is None and launched:
        defined = [_kernels_in(data) for _, data in found]
        for k in sorted(launched):
            n = sum(k in d for d in defined)
            if n != 1:
                short = k if len(k) <= 48 else k[:45] + "..."
                where = f"{n} binaries" if n else "no binary the loader read"
                problem = f"the edited kernel {short} is defined in {where}"
                break
    return found, problem


def binary_globals(module, ir):
    """``(operation, bytes)`` of each top-level global whose value is a cubin or a fatbin."""
    yield from scan(module, ir)[0]


def edited_binary(loader, data: bytes, *, count: bool = True) -> bytes | None:
    """The bytes to embed in place of binary ``data`` (a cubin or a fatbin), or None to keep it.
    :class:`~kscope_capture.load.LoadMismatch` when it cannot be checked or does not match."""
    from ..load import ELF_MAGIC, LoadMismatch, fatbin_cubins
    if not loader.has(NAME):
        return None
    if data[:4] == ELF_MAGIC:
        elfs, unreadable = [data], False
    else:
        elfs, unreadable = fatbin_cubins(data)
    if unreadable:
        raise LoadMismatch(
            "kscope_capture: a CuTe DSL binary holds a cubin the loader cannot read (a "
            "compressed fatbin entry), so it cannot be checked against the edits in "
            f"{loader.where}; run without the load directory")
    if len(elfs) > 1:
        if any(loader.names(NAME, elf) for elf in elfs):
            raise LoadMismatch(
                f"kscope_capture: a CuTe DSL binary holds {len(elfs)} cubins, one with an edited "
                f"kernel; the loader replaces a binary that holds one ({loader.where})")
        return None
    # cudaLibraryLoadData takes a bare cubin as well as a fatbin
    return loader.swap(NAME, elfs[0], count=count) if elfs else None


def _mismatch_in(exc: BaseException):
    """The LoadMismatch an exception wraps (cause, context or the DSL's ``cause``), or None."""
    from ..load import LoadMismatch
    seen, todo = set(), [exc]
    while todo:
        e = todo.pop()
        if e is None or id(e) in seen or len(seen) > 16:
            continue
        seen.add(id(e))
        if isinstance(e, LoadMismatch):
            return e
        todo += [e.__cause__, e.__context__, getattr(e, "cause", None)]
    return None


def _with_edits(loader, ir, module, call, *, count: bool = True):
    """``(call(), swapped)``: ``call`` run with each matching binary global of ``module``
    replaced by its edit, and the module put back as it was afterwards. Hold ``_jit_lock``."""
    from ..load import LoadMismatch
    found, problem = scan(module, ir, frozenset().union(
        *(e.symbols for e in loader.entries if e.dsl == NAME)))
    if problem is not None:
        raise LoadMismatch(
            f"kscope_capture: {problem}, so it cannot be checked against the edits in "
            f"{loader.where}. This CuTe DSL version builds its modules in a way the loader does "
            "not know; run without the load directory")
    swapped = []
    try:
        for op, data in found:
            new = edited_binary(loader, data, count=count)
            if new is None:
                continue
            at = op.attributes
            swapped.append((op, at["value"], at["global_type"]))
            with module.context:
                at["value"] = ir.StringAttr.get(new)
                at["global_type"] = ir.TypeAttr.get(
                    ir.Type.parse(f"!llvm.array<{len(new)} x i8>"))
        return call(), bool(swapped)
    finally:
        # the engine or the function holds its own copy now; the module keeps what was built
        for op, value, gtype in reversed(swapped):
            op.attributes["value"] = value
            op.attributes["global_type"] = gtype


_patched: list[tuple[type, str, object]] = []


def _bound_build_jit_function(orig_bjf):
    """``BaseDSL._build_jit_function`` with the edit its build's engine was made from: the
    loader ``Compiler.jit`` bound for this thread, whatever the loader or the hooks did since.
    It stays installed after :func:`uninstall`, inert unless a build in flight bound an edit."""
    def _build_jit_function(self, func_type, module, *args, **kwargs):
        bound, _state.bound = getattr(_state, "bound", None), None
        if bound is None or module is None:
            return orig_bjf(self, func_type, module, *args, **kwargs)
        from cutlass._mlir import ir
        with _jit_lock:
            fn, edited = _with_edits(
                bound, ir, module, lambda: orig_bjf(self, func_type, module, *args, **kwargs),
                count=False)
        if not edited and hasattr(fn, "_create_tvm_ffi_function"):
            from ..load import LoadMismatch
            raise LoadMismatch(
                "kscope_capture: the engine was built from an edited cubin, but the TVM FFI "
                "function that replaces it was built from a module without the edit, so the "
                f"built cubin would run in place of the edits in {bound.where}; run without "
                "the load directory")
        return fn
    _build_jit_function._kscope_load = True
    return _build_jit_function


def install(get_loader) -> str:
    from cutlass.base_dsl import compiler as cc
    from cutlass.base_dsl import dsl as dd
    orig_jit = cc.Compiler.__dict__["jit"]
    if getattr(orig_jit, "_kscope_load", False):
        return "already installed"
    orig_cj = dd.BaseDSL.__dict__["compile_and_jit"]
    orig_cc = dd.BaseDSL.__dict__["compile_and_cache"]
    if not getattr(dd.BaseDSL.__dict__["_build_jit_function"], "_kscope_load", False):
        dd.BaseDSL._build_jit_function = _bound_build_jit_function(
            dd.BaseDSL.__dict__["_build_jit_function"])

    def jit(self, module, *args, **kwargs):
        loader = get_loader()
        _state.bound = None
        if loader is None or not loader.has(NAME):
            return orig_jit(self, module, *args, **kwargs)
        from cutlass._mlir import ir
        with _jit_lock:
            engine, edited = _with_edits(
                loader, ir, module, lambda: orig_jit(self, module, *args, **kwargs))
        # only a build whose engine runs an edit swaps again: a build with no engine loads nothing
        _state.bound = loader if edited else None
        return engine

    def compile_and_cache(self, *args, **kwargs):
        loader = get_loader()
        backend = getattr(getattr(self, "envar", None), "compiler_backend", "legacy")
        if loader is not None and loader.has(NAME) and backend != "legacy":
            from ..load import LoadMismatch
            raise LoadMismatch(
                f"kscope_capture: CuTe DSL's {backend!r} compiler backend builds without "
                "Compiler.jit, where the loader swaps the binary, so the edits in "
                f"{loader.where} cannot be loaded. Set CUTE_DSL_COMPILER_BACKEND=legacy, or run "
                "without the load directory")
        return orig_cc(self, *args, **kwargs)

    def compile_and_jit(self, *args, **kwargs):
        try:
            return orig_cj(self, *args, **kwargs)
        except Exception as e:
            lm = _mismatch_in(e)
            if lm is None or lm is e:
                raise
            raise lm from None

    for f in (jit, compile_and_cache, compile_and_jit):
        f._kscope_load = True
    cc.Compiler.jit = jit
    dd.BaseDSL.compile_and_jit = compile_and_jit
    dd.BaseDSL.compile_and_cache = compile_and_cache
    _patched[:] = [(cc.Compiler, "jit", orig_jit), (dd.BaseDSL, "compile_and_jit", orig_cj),
                   (dd.BaseDSL, "compile_and_cache", orig_cc)]
    from .cutedsl import _version
    return f"cutedsl {_version()}: Compiler.jit and BaseDSL._build_jit_function loader"


def uninstall() -> None:
    """Put back what :func:`install` replaced, but for ``BaseDSL._build_jit_function``, which
    a build in flight may still need (see :func:`_bound_build_jit_function`)."""
    while _patched:
        cls, name, orig = _patched.pop()
        setattr(cls, name, orig)
