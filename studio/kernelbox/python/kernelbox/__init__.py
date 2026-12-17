"""KernelBox iterate-mode package.

Stable: ``KernelSession``/``Session``, ``from_spec``, ``h5`` and ``iterate``/``watch_file``; every
``_``-prefixed name is internal (cross-unit surfaces: docs/PUBLIC_API.md). Heavy modules load
lazily (``__getattr__``), so the package imports without ``cuda-python``.

Two side effects. ``kerneltools.cuda_toolchain.preload_system_nvrtc()`` dlopens the pinned system libnvrtc
(~6 ms). Load order decides which NVRTC ``cuda.pathfinder`` adopts, and torch's own 13.2 lands
in the global scope under ``TORCH_USE_RTLD_GLOBAL=1``, so importing kernelbox first compiles
with the pin; otherwise ``NvrtcMismatch`` is raised at compile time (docs/CUDA_TOOLCHAIN.md).
And KernelBox lends the SASS editor its GPU verb, ``kbox sass ab`` (``sass_ab``), through
``sass_verbs``: every ``python -m kernelbox.*`` entry imports this package first, so ``kbox sass``,
``python -m kernelbox.sassedit`` and ``python -m kernelbox.sass_workflow`` (with its batch plans)
all run it, while the editor itself never imports the GPU harness. It lends the editor its
workflow entry too (``kernelbox/sass_workflow.py``), which the project guides then name."""

# rsi_core first where it is installed, so that its import watch sees how each module loaded
# after it was made and rsi_core.identity.code() can name those modules exactly
# (core/rsi_core/_import_watch.py). An image that ships this package without rsi_core imports
# it without.
try:
    import rsi_core  # noqa: F401
except ModuleNotFoundError as e:
    if e.name != "rsi_core":
        raise         # rsi_core is there but broken

from kernelbox import _moved as _moved_paths  # old import paths of the modules that moved to kerneltools
_moved_paths.install()

import importlib as _importlib

try:                                   # never let this break `import kernelbox`
    from kerneltools.cuda_toolchain import preload_system_nvrtc as _preload_system_nvrtc
    _preload_system_nvrtc()
except Exception:                      # pragma: no cover - defence in depth
    pass

from kerneltools import sass_verbs as _sass_verbs  # noqa: E402


def _sass_ab_verb():
    """``kbox sass ab`` for the editor's parser: imported only when a parser is built."""
    from . import sass_ab
    return sass_ab.add_ab_args, sass_ab.cmd_ab


_sass_verbs.register_verb("ab", _sass_ab_verb)
# ...and the entry that the project guides the editor writes name: this package's own
# sass_workflow.py, which imports kernelbox and so runs every verb. The workflow ran from that file
# before KERNELTOOLS step 1b moved it, so a guide written then names the same file.
from pathlib import Path as _Path  # noqa: E402

_sass_verbs.lend_workflow_script(_Path(__file__).resolve().parent / "sass_workflow.py")

__all__ = ['from_spec', 'dev', 'KernelSession', 'Session',
           'iterate', 'watch_file', 'h5', 'ktime', 'sass_trace', 'sass_trace_records',
           'author_case', 'author_suite', 'input_spec', 'case']


def __getattr__(name):
    """Lazy-import heavy modules, so ``import kernelbox`` needs no torch or numpy."""
    if name == 'from_spec':
        from .data_spec import from_spec
        globals()['from_spec'] = from_spec
        return from_spec
    if name in ('dev', 'KernelSession', 'Session'):
        mod = _importlib.import_module('.dev', __name__)
        obj = getattr(mod, name)
        globals()[name] = obj
        return obj
    if name in ('iterate', 'watch_file'):
        mod = _importlib.import_module('.iterate', __name__)
        obj = getattr(mod, name)
        globals()[name] = obj
        return obj
    if name == 'h5':
        mod = _importlib.import_module('.h5', __name__)
        globals()['h5'] = mod
        return mod
    if name in ('sass_trace', 'sass_trace_records'):
        # The SASS trace verbs: ktime's subprocess seam over ``lineinfo-split sass-trace``.
        from . import sasstrace as _st
        fn = getattr(_st, name)
        globals()[name] = fn
        return fn
    if name == 'ktime':
        # Automated SASS timing: a subprocess seam over ``lineinfo-split ktime``.
        from .ktime import ktime
        globals()['ktime'] = ktime
        return ktime
    if name in ('author_case', 'author_suite', 'input_spec', 'case'):
        mod = _importlib.import_module('.authoring', __name__)
        obj = getattr(mod, name)
        globals()[name] = obj
        return obj
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

# the moved modules stay attributes of this package (kernelbox/_moved.py)
_moved_paths.wrap_getattr(globals())
