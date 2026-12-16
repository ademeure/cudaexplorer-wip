"""The one seam to the external sass-isa and cuda-edit checkouts."""
# Resolution is rsi_core.paths (ruling C1): the override (``SASS_ISA_ROOT`` and aliases,
# ``SASS_ISA_TOOLS``, ``SASS_ISA_STALL``, ``CUDA_EDIT``), the monorepo sibling walk, else a
# refusal; an unproven override raises ``rsi_core.paths.Unresolved`` (ruling CORE-Q2). Kept
# here: the read-only loader, ``file_under`` and schema provenance (nvdisasm is rsi_core.nvdisasm).

from __future__ import annotations

import contextlib
import importlib.util
import os
import sys
from typing import Dict, Optional

from rsi_core import paths as _paths
from rsi_core.paths import Unresolved

__all__ = [
    "solver_root", "tools_dir", "stall_dir", "cuda_edit_path",
    "no_bytecode", "import_from_tools", "load_isolated_file",
    "provenance_for_path", "Unresolved",
]


def solver_root(root: Optional[str] = None) -> str:
    """The sass-isa checkout root: explicit arg, else the resolved one."""
    return root or _paths.unit_root("sass-isa")


def tools_dir() -> str:
    """The checkout's ``tools/`` dir: ``SASS_ISA_TOOLS``, else the root's."""
    return _paths.tools_dir()


def stall_dir() -> str:
    """The checkout's ``tools/stall/`` dir: ``SASS_ISA_STALL``, else tools'."""
    return _paths.stall_dir()


def cuda_edit_path(override: Optional[str] = None) -> str:
    """The ``cuda-edit`` repacker binary: explicit arg, else the resolved one."""
    return override or _paths.cuda_edit()


# -- read-only import of a module from the checkout
@contextlib.contextmanager
def no_bytecode():
    """Import with ``sys.dont_write_bytecode`` set: no ``__pycache__`` in the external checkout."""
    prev = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        yield
    finally:
        sys.dont_write_bytecode = prev


def file_under(path: str, d: str) -> bool:
    """The file ``path`` lies inside directory ``d``, both resolved through symlinks (a served
    root may symlink ``tools/`` to a checkout, spelling one file two ways)."""
    if not path or not d:
        return False
    real_d = os.path.realpath(d)
    return os.path.realpath(path).startswith(real_d.rstrip(os.sep) + os.sep)


def import_from_tools(tools: str, module_name: str, unavailable_exc):
    """Import ``module_name`` read-only from ``tools``, proven to come from there; failures raise
    ``unavailable_exc``. KernelBox, when installed, imports first: its verifier snapshots the
    solver's trees at that import and never vouches for an edit in a process that loaded a solver
    module before it (kerneltools.sassedit.identity.note_early)."""
    # the import statement itself, every time: a module in sys.modules may still be initializing in
    # another thread, and only the import waits for it (nearly free once done)
    try:
        import kerneltools.sassedit
    except ImportError:                       # absent: the edit path says so itself
        pass
    return _paths.import_tool(module_name, tools=tools, unavailable=unavailable_exc)


def load_isolated_file(path: str, module_name: str):
    """Load one standalone ``.py`` as an isolated module, read-only, without touching sys.path."""
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {module_name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    with no_bytecode():
        spec.loader.exec_module(mod)
    return mod


# -- schema-file provenance (mtime-cached; shared cache)
_PROV_CACHE: Dict[str, tuple] = {}   # path -> (file identity, provenance)


def provenance_for_path(path: str) -> Optional[dict]:
    """``{path, mtime, sha256}`` of a schema file, or None when absent. Cached per path on the
    file's identity (a replacement keeping the mtime is new), hashed once per regen;
    which schema was used is load-bearing evidence."""
    from rsi_core import identity
    try:
        st = os.stat(path)
        ident = identity.stat_sig(st)
        cached = _PROV_CACHE.get(path)
        if cached is not None and cached[0] == ident:
            return cached[1]
        sig, sha = identity.stat_digest(path)
    except OSError:
        return None
    if sig != ident:
        return provenance_for_path(path)     # it changed since the stat: describe the new file
    prov = {"path": path, "mtime": st.st_mtime, "sha256": sha}
    _PROV_CACHE[path] = (ident, prov)
    return prov
