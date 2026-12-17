"""Track custom op registrations (torch.library.Library, torch.ops.load_library, C++ extension
imports), so exported aten files can reproduce them. Importing this module installs the tracker
for the rest of the process, as main did, so a library registered between that import and a
capture is recorded; track_custom_ops() scopes nest inside that hold."""

from __future__ import annotations

from contextlib import contextmanager
import logging
import os
import re
import sys
import threading
from dataclasses import dataclass
from io import StringIO

import torch

logger = logging.getLogger(__name__)

# Built-in torch.ops namespaces that don't need external imports
BUILTIN_OP_NAMESPACES = frozenset({
    "aten", "prim", "prims", "quantized", "profiler", "_quantized",
    "_c10d_functional", "c10d_functional", "_inductor_test",
    "debug_mode_ops", "debugprims", "export", "flex_lib", "fsdp",
    "higher_order", "inductor", "mkl", "mkldnn", "onednn", "onnx",
    "onnx_symbolic", "rngprims", "streams", "triton",
})


@dataclass
class OpRegistration:
    """Record of how a custom op namespace was registered."""
    namespace: str
    module_name: str | None = None    # __name__ of the registering module
    module_file: str | None = None    # __file__ of the registering module
    func_name: str | None = None      # function that registered (None = module level)
    func_qualname: str | None = None  # "module.func" for code gen
    func_args: str | None = None      # repr of positional args (from f_locals)
    func_args_note: str | None = None  # raw repr when args were NOT serializable
    so_path: str | None = None        # .so path (for load_library / extension import)


@dataclass
class OpProvider:
    """Resolved info for how to load a custom op namespace in generated code."""
    namespace: str
    example_op: str                   # one op name for runtime verification
    module_name: str | None = None
    module_file: str | None = None
    func_name: str | None = None      # None = module-level (import alone works)
    func_qualname: str | None = None  # "module.func" for the generated call
    func_args: str | None = None      # repr of arguments for the init call
    func_args_note: str | None = None  # raw repr when args were NOT serializable
    so_path: str | None = None
    so_filename: str | None = None
    hf_repo_dir: str | None = None
    hf_repo_id: str | None = None


op_registrations: dict[str, OpRegistration] = {}
_tracker_lock = threading.RLock()
_tracker_depth = 0
_saved_hooks: tuple[object, object, object] | None = None


def _detect_new_namespaces(before: set[str], after: set[str]) -> set[str]:
    new_nss: set[str] = set()
    for op_name in after - before:
        if "::" in op_name:
            ns = op_name.split("::")[0]
            if ns not in BUILTIN_OP_NAMESPACES:
                new_nss.add(ns)
    return new_nss


def _snapshot_ops() -> set[str]:
    try:
        return set(torch._C._dispatch_get_all_op_names())
    except Exception:
        return set()


def _install_op_tracker():
    from importlib.machinery import ExtensionFileLoader

    # Hook 1: torch.library.Library.__init__ (Python-side registration).
    _orig_library_init = torch.library.Library.__init__

    def _tracking_library_init(self, ns, kind, *args, **kwargs):
        _orig_library_init(self, ns, kind, *args, **kwargs)
        if ns in BUILTIN_OP_NAMESPACES or ns in op_registrations:
            return

        frame = sys._getframe(1)
        module_name = frame.f_globals.get("__name__")
        module_file = frame.f_globals.get("__file__")
        func_name = None
        func_args = None
        func_args_note = None
        f = frame
        while f is not None:
            code_name = f.f_code.co_name
            mod = f.f_globals.get("__name__", "")
            if code_name != "<module>" and not mod.startswith(("torch.", "torch_graph.")):
                func_name = code_name
                module_name = f.f_globals.get("__name__")
                module_file = f.f_globals.get("__file__")
                # Keep only args whose repr() round-trips as a Python literal (a config object's repr made the
                # export unimportable); otherwise drop func_args and the emitter writes a visible TODO.
                try:
                    import ast as _ast
                    code = f.f_code
                    param_names = code.co_varnames[:code.co_argcount]
                    locals_copy = f.f_locals
                    args_list = []
                    serializable = True
                    for pname in param_names:
                        if pname == "self":
                            continue
                        val = locals_copy.get(pname)
                        r = repr(val)
                        try:
                            _ast.literal_eval(r)
                        except Exception:
                            serializable = False
                            args_list.append(r)
                            continue
                        args_list.append(r)
                    if args_list and serializable:
                        func_args = ", ".join(args_list)
                    elif args_list:
                        func_args = None
                        func_args_note = ", ".join(args_list)
                except Exception:
                    pass
                break
            if code_name == "<module>" and not mod.startswith(("torch.", "torch_graph.")):
                # Module-level registration (@custom_op at top level): attribute it to this frame's module, not the
                # torch-internal frame we started from.
                module_name = f.f_globals.get("__name__")
                module_file = f.f_globals.get("__file__")
                break
            f = f.f_back

        op_registrations[ns] = OpRegistration(
            namespace=ns, module_name=module_name, module_file=module_file,
            func_name=func_name,
            func_qualname=f"{module_name}.{func_name}" if func_name and module_name else None,
            func_args=func_args,
            func_args_note=func_args_note,
        )
        logger.debug("Tracked Library(%r) from %s%s(%s)",
                      ns, module_name,
                      f".{func_name}" if func_name else "",
                      func_args or "")

    torch.library.Library.__init__ = _tracking_library_init

    # Hook 2: torch.ops.load_library.
    _orig_load_library = torch.ops.load_library

    def _tracking_load_library(path):
        before = _snapshot_ops()
        _orig_load_library(path)
        after = _snapshot_ops()

        frame = sys._getframe(1)
        caller_module = frame.f_globals.get("__name__")
        caller_file = frame.f_globals.get("__file__")
        for ns in _detect_new_namespaces(before, after):
            if ns not in op_registrations:
                op_registrations[ns] = OpRegistration(
                    namespace=ns, module_name=caller_module,
                    module_file=caller_file, so_path=path,
                )
                logger.debug("Tracked load_library(%r) -> torch.ops.%s.*", path, ns)

    torch.ops.load_library = _tracking_load_library

    # Hook 3: C++ extensions imported normally that register via TORCH_LIBRARY (HF kernels).
    from importlib.machinery import ExtensionFileLoader
    _orig_create_module = ExtensionFileLoader.create_module

    def _tracking_create_module(self, spec):
        before = _snapshot_ops()
        result = _orig_create_module(self, spec)
        after = _snapshot_ops()

        so_path = getattr(spec, "origin", None)
        for ns in _detect_new_namespaces(before, after):
            if ns not in op_registrations:
                op_registrations[ns] = OpRegistration(
                    namespace=ns,
                    module_name=spec.name if spec else None,
                    module_file=so_path,
                    so_path=so_path,
                )
                logger.debug("Tracked extension import %s -> torch.ops.%s.*",
                              spec.name if spec else "?", ns)
        return result

    ExtensionFileLoader.create_module = _tracking_create_module
    return (_orig_library_init, _orig_load_library, _orig_create_module)


def _acquire_op_tracker() -> None:
    global _tracker_depth, _saved_hooks
    with _tracker_lock:
        if _tracker_depth == 0:
            _saved_hooks = _install_op_tracker()
        _tracker_depth += 1


def _release_op_tracker() -> None:
    global _tracker_depth, _saved_hooks
    with _tracker_lock:
        if _tracker_depth <= 0:
            return
        _tracker_depth -= 1
        if _tracker_depth == 0 and _saved_hooks is not None:
            from importlib.machinery import ExtensionFileLoader

            orig_lib_init, orig_load_library, orig_create_module = _saved_hooks
            torch.library.Library.__init__ = orig_lib_init
            torch.ops.load_library = orig_load_library
            ExtensionFileLoader.create_module = orig_create_module
            _saved_hooks = None


@contextmanager
def track_custom_ops():
    """Enable custom-op registration hooks for the duration of a capture block."""
    _acquire_op_tracker()
    try:
        yield op_registrations
    finally:
        _release_op_tracker()


# export, extract and auto import this module, so `from torch_graph import capture_aten_graphs`
# installs the tracker before the user imports their extension. This hold is never released.
_acquire_op_tracker()


def find_custom_op_namespaces(capture) -> dict[str, str]:
    """Non-builtin torch.ops namespace -> one example op (torch.ops creates namespaces lazily, so
    verification needs a real op)."""
    ns_to_op: dict[str, str] = {}
    all_graphs = list(capture.forward_graphs) + list(capture.backward_graphs)
    for ag in all_graphs:
        for node in ag.graph_module.graph.nodes:
            if node.op == "call_function" and hasattr(node.target, "name") and callable(getattr(node.target, "name", None)):
                try:
                    name = node.target.name()
                    if "::" in name:
                        ns, op_name = name.split("::", 1)
                        if ns not in BUILTIN_OP_NAMESPACES and ns not in ns_to_op:
                            ns_to_op[ns] = op_name
                except Exception:
                    pass
    return ns_to_op


def build_op_providers(ns_to_op: dict[str, str]) -> list[OpProvider]:
    """For each custom namespace, how generated code loads it (from the tracker's
    op_registrations)."""
    if not ns_to_op:
        return []

    result: list[OpProvider] = []
    for ns in sorted(ns_to_op):
        prov = OpProvider(namespace=ns, example_op=ns_to_op[ns])
        reg = op_registrations.get(ns)
        if reg:
            prov.module_name = reg.module_name
            prov.module_file = reg.module_file
            prov.func_name = reg.func_name
            prov.func_qualname = reg.func_qualname
            prov.func_args = reg.func_args
            prov.func_args_note = reg.func_args_note
            prov.so_path = reg.so_path
            if prov.so_path:
                prov.so_filename = os.path.basename(prov.so_path)
            path_to_check = prov.so_path or prov.module_file or ""
            hf_match = re.search(r"(models--.+?)/snapshots/", path_to_check)
            if hf_match:
                prov.hf_repo_dir = hf_match.group(1)
                parts = prov.hf_repo_dir.split("--", 1)
                if len(parts) == 2:
                    prov.hf_repo_id = parts[1].replace("--", "/")
        result.append(prov)

    return result


def emit_custom_op_imports(buf: StringIO, providers: list[OpProvider]) -> None:
    """Emit import/load code for custom op namespaces in generated aten files."""
    if not providers:
        return

    has_so = any(p.so_path for p in providers)

    buf.write("# ── Custom operator libraries ──────────────────────────────────────\n")
    buf.write("# These ops were registered by external libraries at capture time.\n")

    # load_library, falling back to importing the containing package: for .so files whose ops are
    # registered by Python code, load_library succeeds but registers nothing.
    if has_so:
        buf.write("def _load_custom_ops(so_filename, captured_path, ns, example_op, hf_repo_dir=None):\n")
        buf.write('    """Load custom ops from a .so, falling back to Python package import."""\n')
        buf.write("    import glob, importlib, importlib.util, sys\n")
        buf.write("    so_path = captured_path if os.path.exists(captured_path) else None\n")
        buf.write("    if so_path is None:\n")
        buf.write('        op_dir = os.environ.get("TORCH_GRAPH_CUSTOM_OP_DIR")\n')
        buf.write("        if op_dir:\n")
        buf.write("            candidate = os.path.join(op_dir, so_filename)\n")
        buf.write("            if os.path.isfile(candidate):\n")
        buf.write("                so_path = candidate\n")
        buf.write("    if so_path is None and hf_repo_dir:\n")
        buf.write("        # A Hugging Face hub kernel: search this repo's snapshots in this host's hub cache only.\n")
        buf.write('        hub = os.environ.get("HF_HUB_CACHE") or os.path.join(\n')
        buf.write('            os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface"), "hub")\n')
        buf.write("        matches = sorted(glob.glob(os.path.join(\n")
        buf.write('            glob.escape(hub), glob.escape(hf_repo_dir), "snapshots", "*", "**", glob.escape(so_filename)),\n')
        buf.write("            recursive=True))\n")
        buf.write("        if matches:\n")
        buf.write("            so_path = matches[0]\n")
        buf.write("    if so_path is None:\n")
        buf.write('        raise FileNotFoundError(f"Cannot find {so_filename} (captured at {captured_path}); set TORCH_GRAPH_CUSTOM_OP_DIR")\n')
        buf.write("    torch.ops.load_library(so_path)\n")
        buf.write("    if hasattr(getattr(torch.ops, ns, None), example_op):\n")
        buf.write("        return\n")
        buf.write("    # load_library didn't register the ops — try Python package import\n")
        buf.write("    so_dir = os.path.dirname(so_path)\n")
        buf.write('    init_py = os.path.join(so_dir, "__init__.py")\n')
        buf.write("    if os.path.isfile(init_py):\n")
        buf.write("        pkg_name = os.path.basename(so_dir)\n")
        buf.write("        if pkg_name not in sys.modules:\n")
        buf.write('            spec = importlib.util.spec_from_file_location(pkg_name, init_py, submodule_search_locations=[so_dir])\n')
        buf.write("            if spec is not None and spec.loader is not None:\n")
        buf.write("                mod = importlib.util.module_from_spec(spec)\n")
        buf.write("                sys.modules[pkg_name] = mod\n")
        buf.write("                try:\n")
        buf.write("                    spec.loader.exec_module(mod)\n")
        buf.write("                except Exception:\n")
        buf.write("                    sys.modules.pop(pkg_name, None)\n")
        buf.write("                    raise\n")
        buf.write("\n")

    for prov in providers:
        if prov.so_path:
            hf_repo_dir = prov.hf_repo_dir
            if hf_repo_dir and os.path.basename(hf_repo_dir) != hf_repo_dir:
                hf_repo_dir = None  # one path part only, so the hub cache search stays inside the hub folder
            hf_arg = f", {hf_repo_dir!r}" if hf_repo_dir else ""
            buf.write(f"_load_custom_ops({prov.so_filename!r}, {prov.so_path!r}, {prov.namespace!r}, {prov.example_op!r}{hf_arg})")
            buf.write(f"  # torch.ops.{prov.namespace}.*\n")
        elif prov.func_qualname:
            module_name = prov.module_name or ".".join(prov.func_qualname.split(".")[:-1])
            attr_path = prov.func_qualname.split(".")
            if module_name and prov.func_qualname.startswith(module_name + "."):
                attr_path = prov.func_qualname[len(module_name) + 1:].split(".")
            args_str = prov.func_args or ""
            buf.write(f"import importlib as _custom_op_importlib; _custom_op_mod = _custom_op_importlib.import_module({module_name!r})\n")
            buf.write("_custom_op_fn = _custom_op_mod\n")
            buf.write(f"for _custom_op_part in {attr_path!r}: _custom_op_fn = getattr(_custom_op_fn, _custom_op_part)\n")
            if prov.func_args_note and not prov.func_args:
                # The args did not round-trip; a bare call would silently register with default config and still
                # pass the namespace check, so emit a TODO and a NotImplementedError stub.
                note = prov.func_args_note.replace("\n", " ")[:300]
                buf.write(f"# TODO: original registration args were not "
                          f"serializable and were dropped: ({note})\n")
                msg = (
                    f"custom op registration args for "
                    f"torch.ops.{prov.namespace}.* were not serializable: "
                    f"({note}). Calling "
                    f"{prov.func_qualname or '_custom_op_fn'} with no args "
                    f"could silently register the ops with default "
                    f"configuration — reconstruct the original arguments, "
                    f"replace this raise with _custom_op_fn(<args>), and "
                    f"rerun."
                )
                buf.write(f"raise NotImplementedError({msg!r})")
                buf.write("  # edit me: was torch.ops."
                          f"{prov.namespace}.* registration\n")
            else:
                buf.write(f"_custom_op_fn({args_str})")
                buf.write(f"  # registers torch.ops.{prov.namespace}.*\n")
        elif prov.module_name:
            top_module = prov.module_name.split(".")[0]
            buf.write(f"import {top_module}")
            buf.write(f"  # registers torch.ops.{prov.namespace}.*\n")
        else:
            buf.write(f"# TODO: load the library that provides torch.ops.{prov.namespace}.*\n")

    buf.write("\n# Verify custom op namespaces are actually registered\n")
    buf.write("_required_ops = %r\n" % {p.namespace: p.example_op for p in providers})
    buf.write("for _ns, _op in _required_ops.items():\n")
    buf.write("    if not hasattr(getattr(torch.ops, _ns), _op):\n")
    buf.write('        raise RuntimeError(\n')
    buf.write('            f"torch.ops.{_ns}.{_op} is not registered. "\n')
    buf.write('            f"Import or load the library that provides torch.ops.{_ns}.* before running this script."\n')
    buf.write("        )\n")
    buf.write("\n")
