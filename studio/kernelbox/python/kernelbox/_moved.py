"""The old KernelBox import paths of the modules that moved to kerneltools (DESIGN.md "Compatibility").

The kerneltools codemod wrote the first version of this table; the codemod is gone, so the table is
edited by hand now. ``install()`` runs first in ``kernelbox/__init__.py`` and puts one
finder at the front of ``sys.meta_path``. For an old dotted name it returns the SAME module object as
the new name, so ``sys.modules`` holds one module under both names, and a monkeypatch or a pickle
through either name reaches the real globals. ``python -m <old name>`` still runs the moved main
with KernelBox's own verbs, such as ``ab``: runpy imports the kernelbox package first, whose
``__init__`` lends them to the SASS editor. ``ENTRY_HOOKS`` would name a hook for an entry that
needed more than that, and none does.

The move rewrote every in-repo name to the new one, and api-check's OLD-PATH rule refuses an old one in
an import or a patch target, so this table serves outside callers (other repositories, notebooks, old pickles)
and the kept ``-m`` entries. Under ``KG_MOVED_STRICT=1``, which every pytest run sets
(testing/rsi_pytest.py), an old name imported from a file of this checkout raises ``OldPathImport``,
so an old spelling hidden in a string cannot survive in the repo either. The finder must
stay ahead of the path finder: the old package directory still exists (it holds KernelBox's own
entry files), and the path finder would load a second copy of a moved module."""
import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import os
import sys

# old dotted name -> new dotted name; an entry also covers the names below it
MOVED = {
    'kernelbox._ab_verdict': 'kerneltools.ab_verdict',
    'kernelbox._cuda_roots': 'kerneltools._cuda_roots',
    'kernelbox._cuda_toolchain': 'kerneltools.cuda_toolchain',
    'kernelbox._elf_sections': 'rsi_core.elf_sections',
    'kernelbox._env': 'kerneltools.knobs',
    'kernelbox._gpu_arch': 'kerneltools.gpu_arch',
    'kernelbox._include_jail': 'kerneltools.include_jail',
    'kernelbox._operator_lines': 'kerneltools.operator_lines',
    'kernelbox._package': 'kernelbox.release_package',
    'kernelbox._ptx_build': 'kerneltools.ptx_build',
    'kernelbox._run_echoes': 'kerneltools.run_echoes',
    'kernelbox._seed_mix': 'kerneltools.seed_mix',
    'kernelbox.climb.roofs': 'kerneltools.climb.roofs',
    'kernelbox.data_files': 'kerneltools.data_files',
    'kernelbox.gpu_catalog': 'kerneltools.gpu_catalog',
    'kernelbox.gpu_state': 'kerneltools.gpu_state',
    'kernelbox.launch_limits': 'kerneltools.launch_limits',
    'kernelbox.quantize': 'kerneltools.quantize',
    'kernelbox.sass_edit_cli': 'kerneltools.sass_edit_cli',
    'kernelbox.sass_verbs': 'kerneltools.sass_verbs',
    'kernelbox.sass_workflow': 'kerneltools.sass_workflow',
    'kernelbox.sassedit': 'kerneltools.sassedit',
    'kernelbox.seed_patterns': 'kerneltools.seed_patterns',
    'kernelbox.smside_probe': 'kerneltools.smside_probe',
    'kernelbox.workflow_pool': 'kerneltools.workflow_pool',
}

# old ``-m`` entries KernelBox keeps -> the "module:function" it calls before the moved main, or None
# (none needs one: importing the kernelbox package already lends the editor KernelBox's verbs)
ENTRY_HOOKS = {
    'kernelbox.sass_edit_cli': None,
    'kernelbox.sass_workflow': None,
    'kernelbox.sassedit': None,
    'kernelbox.sassedit.identity_bake': None,
    'kernelbox.workflow_pool': None,
}

# old dotted names KernelBox serves from a file of its own (relative to this package), never aliased
OWN_FILES = {
    'kernelbox.sassedit.__main__': 'sassedit/__main__.py',
}

# old ``-m`` entries that KernelBox also keeps as a file of their own (relative to this package), for
# running by its path, as project guides name it; an import of the dotted name is still the moved module
PATH_ENTRIES = {
    'kernelbox.sass_workflow': 'sass_workflow.py',
}


STRICT_ENV = "KG_MOVED_STRICT"


class OldPathImport(RuntimeError):
    """An in-repo import of an old KernelBox path under KG_MOVED_STRICT=1. It is not an ImportError, so
    an ``except ImportError`` fallback cannot hide it."""


def _checkout_root():
    """The checkout this package sits in (studio/kernelbox/python/kernelbox below its root), or None
    for an installed copy, where nothing is strict."""
    root = os.path.normpath(os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "..", "..", ".."))
    return root if os.path.isfile(os.path.join(root, "DISTRIBUTION.json")) else None


REPO_ROOT = _checkout_root()
_HERE = os.path.realpath(__file__)


def _in_repo_importer():
    """(file, line) of the innermost frame that is a file of this checkout (not this module and not an
    installed package), or None. An import that runpy makes first (``python -m <old entry>``,
    ``runpy.run_module``) runs a kept entry by its old name, which is allowed."""
    root = REPO_ROOT
    if not root:
        return None
    f = sys._getframe(1)
    while f is not None:
        fn = f.f_code.co_filename or ""
        if fn == "<frozen runpy>" or fn.endswith(os.sep + "runpy.py"):
            return None
        if not fn.startswith("<"):
            real = os.path.realpath(fn)
            if (real != _HERE and real.startswith(root + os.sep)
                    and os.sep + "site-packages" + os.sep not in real):
                return fn, f.f_lineno
        f = f.f_back
    return None


def check_strict(old, new):
    """Raise OldPathImport for an in-repo import of the old name under KG_MOVED_STRICT=1."""
    if os.environ.get(STRICT_ENV, "").strip().lower() not in ("1", "true", "yes", "on"):
        return
    where = _in_repo_importer()
    if where is not None:
        raise OldPathImport("%s:%d imports %s, an old KernelBox path: the module is %s now "
                            "(kernelbox/_moved.py). Name the new module (codemod/move.py rewrites it), or set "
                            "%s=0 for a run that needs the old name" % (where[0], where[1], old, new, STRICT_ENV))


def new_name(old):
    """The new dotted name of an old one, by the longest listed prefix, or None."""
    parts = old.split(".")
    for k in range(len(parts), 1, -1):
        new = MOVED.get(".".join(parts[:k]))
        if new is not None:
            return ".".join([new] + parts[k:])
    return None


def run_hook(old):
    """Call the KernelBox hook of an old ``-m`` entry (a no-op when it has none)."""
    hook = ENTRY_HOOKS.get(old)
    if hook:
        module, _, func = hook.partition(":")
        fn = getattr(importlib.import_module(module), func)
        fn()


def _run_entry(main_globals):
    """``python -m <old name>``: run the hook, then the moved module's code as ``__main__``."""
    old = main_globals["__spec__"].name
    entry = old[:-len(".__main__")] if old.endswith(".__main__") else old
    run_hook(entry)
    target = new_name(old)
    spec = importlib.util.find_spec(target)
    code = spec.loader.get_code(target)
    # the moved module's own loader, spec and package, as `python -m <new name>` gives them: its
    # relative imports then reach kerneltools, not the old names (which the strict mode refuses),
    # and get_data and resource readers find the files beside it
    main_globals["__loader__"] = spec.loader
    main_globals["__spec__"] = spec
    main_globals["__package__"] = spec.parent
    if spec.origin:
        main_globals["__file__"] = spec.origin
    exec(code, main_globals)


class _Alias(importlib.abc.Loader):
    """Loads an old name as the module object of its new name."""

    def __init__(self, target):
        self.target = target

    def create_module(self, spec):
        module = importlib.import_module(self.target)
        spec.loader_state = getattr(module, "__spec__", None)
        return module

    def exec_module(self, module):
        # the import system set __spec__ to the alias spec; give the module its own back (which is
        # None for a module put in sys.modules by hand)
        alias = module.__spec__
        if alias is not None and alias.name != self.target:
            module.__spec__ = alias.loader_state

    def is_package(self, fullname):
        spec = importlib.util.find_spec(self.target)
        return spec is not None and spec.submodule_search_locations is not None

    def get_code(self, fullname):
        """What ``python -m <old name>`` runs: the hook, then the moved module's own code."""
        return compile("import kernelbox._moved as _m\n_m._run_entry(globals())\n",
                       "<kernelbox -m %s>" % fullname, "exec")

    def get_source(self, fullname):
        spec = importlib.util.find_spec(self.target)
        return spec.loader.get_source(self.target) if spec and hasattr(spec.loader, "get_source") else None

    def _real_loader(self):
        spec = importlib.util.find_spec(self.target)
        return spec.loader if spec is not None else None

    def get_data(self, path):
        """Data beside the moved module (pkgutil.get_data under `python -m <old name>`)."""
        return self._real_loader().get_data(path)

    def get_resource_reader(self, fullname):
        real = self._real_loader()
        return real.get_resource_reader(self.target) if hasattr(real, "get_resource_reader") else None


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if not fullname.startswith("kernelbox."):
            return None
        own = OWN_FILES.get(fullname)
        if own is not None:
            here = os.path.dirname(os.path.abspath(__file__))
            return importlib.util.spec_from_file_location(fullname, os.path.join(here, own))
        new = new_name(fullname)
        if new is None:
            return None
        check_strict(fullname, new)
        loaded = sys.modules.get(new)
        if loaded is not None and getattr(loaded, "__spec__", None) is None:
            # a module put in sys.modules by hand (a test's stand-in): alias it as it is
            path = getattr(loaded, "__path__", None)
            spec = importlib.machinery.ModuleSpec(fullname, _Alias(new), is_package=path is not None)
            if path is not None:
                spec.submodule_search_locations = list(path)
            return spec
        real = importlib.util.find_spec(new)
        if real is None:
            return None
        spec = importlib.machinery.ModuleSpec(fullname, _Alias(new), origin=real.origin,
                                              is_package=real.submodule_search_locations is not None)
        if real.submodule_search_locations is not None:
            spec.submodule_search_locations = list(real.submodule_search_locations)
        spec.has_location = real.has_location
        return spec


_FINDER = _Finder()


def wrap_getattr(namespace):
    """Give the old package an attribute for each moved module below it, so `kernelbox.quantize`
    after a bare `import kernelbox` (or through `import kernelbox as kb`) still finds the module.
    kernelbox/__init__.py calls this last, around its own module __getattr__."""
    own = namespace.get("__getattr__")

    def __getattr__(name):
        old = namespace["__name__"] + "." + name
        if not name.startswith("__") and new_name(old) is not None:
            return importlib.import_module(old)
        if own is not None:
            return own(name)
        raise AttributeError("module %r has no attribute %r" % (namespace["__name__"], name))

    namespace["__getattr__"] = __getattr__


def install():
    """Put the finder first on ``sys.meta_path`` (once): before the path finder, which would load a
    second copy of a moved module under its old name."""
    if not any(isinstance(f, _Finder) for f in sys.meta_path):
        sys.meta_path.insert(0, _FINDER)
