"""`lineinfo-split serve`: the static webui plus the JSON API of the edit -> recompile -> rerun
loop (docs/LIVE_LOOP.md).  Start at op_table.py (every op), handler.py (the routes) and
server.py (LiveServer); lanes and workers: docs/CONCURRENCY.md.  It compiles and runs posted
code and binds 127.0.0.1 unless --host says otherwise.  It sandboxes the tools an op starts
(toolbox.py) when it is public, which means it binds beyond loopback or has KSCOPE_PUBLIC=1, or
when KSCOPE_TOOL_SANDBOX asks for it (startup.py:serve decides).  A person's own backend under
personal retention is always sandboxed (zygote.py), and any other loopback serve that sets
neither variable runs its tools unconfined.

Importing this package does not import the server.  A CLI verb that needs one serve helper
(ktime_refusals, plan_wire, h5_ops) loads that module and what it imports, not the whole
web server.  The package surface (_surface.py) loads on the first read of one of its names,
and load_server() loads it, which is the whole server.

The start-up code (make_server, serve, the boot and its prewarm helpers) lives in startup.py,
because the test conftest reaches this file, so an edit here selects every KernelScope test.  The
package still answers serve.make_server and serve.serve from there."""
from __future__ import annotations

import importlib
import importlib.util
import multiprocessing  # noqa: F401  (tests patch serve.multiprocessing)

# The package surface lives in _surface.py, imported in the order the server has always used.
# Its names bind here on the first read of any of them, all together, and a name that is
# already bound keeps its value, so a test's patch of the package survives.  The values are
# the ones _surface.py imported, so a patch of a defining module made before the first read
# would stay bound; the KernelScope test conftest binds the surface right after collection,
# before any test patches anything, as the eager package import did.


def _bind_surface() -> None:
    from . import _surface      # the whole web server
    found = globals()
    for name, value in list(vars(_surface).items()):
        if not name.startswith("__"):
            found.setdefault(name, value)


# The start-up names the package answers from startup.py.  Each read goes to startup.py and
# nothing binds here, so a caller that rebinds one patches startup.py, which the boot reads.
_STARTUP = ("make_server", "serve")


def __getattr__(name: str):
    if name == "__all__":
        # A star import takes the public surface, as it did when the package import bound it.
        _bind_surface()
        return [n for n in globals() if not n.startswith("_")] + list(_STARTUP)
    if name in _STARTUP:
        from . import startup
        return getattr(startup, name)
    # The import system probes dunders such as __path__ and __spec__.
    if not name.startswith("__"):
        # serve.<submodule> finds a submodule nothing imported yet, as it did when the package
        # import loaded every module, and loads only that submodule.
        if importlib.util.find_spec(f"{__name__}.{name}") is not None:
            return importlib.import_module(f"{__name__}.{name}")
        _bind_surface()
        if name in globals():
            return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    _bind_surface()
    return sorted({*globals(), *_STARTUP})


def load_server() -> None:
    """Import the whole server and bind the whole package surface (_surface.py, whose op_table
    brings in every op module).  make_server, serve, each op worker and the snapshot zygote
    (studio/cloud/kszygote.py) call it before they start, so a running server holds the
    modules it always held.  Calling it again only re-checks the bound names and the parse shim."""
    _bind_surface()
    # the parse shim, made before this process's first parse so the AST memo can keep that parse
    from .. import cuda_shim
    cuda_shim.write_early()
