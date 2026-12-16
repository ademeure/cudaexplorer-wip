"""PERMANENT alias of kernelbox.ref_kernels (moved 2026-07-07). A meta-path finder hands back the
SAME module objects (a second identity would fork registry state), and the spelling is wire
vocabulary (the task-module names of kernelbox.ref_kernels.aten_tasks), so Modal images ship it.
Add no code here beyond the finder and the module __getattr__ and __dir__, which forward to the real
package for an importer that holds this module object while its import finishes."""
import importlib
import importlib.abc
import importlib.util
import sys

_TARGET = "kernelbox.ref_kernels"
_IDENTITY_ATTRS = ("__name__", "__spec__", "__loader__", "__package__")


class _AliasLoader(importlib.abc.Loader):
    def __init__(self, real_name):
        self._real_name = real_name
        self._saved = None

    def create_module(self, spec):
        real = importlib.import_module(self._real_name)
        # module_from_spec is about to stamp alias identity attrs onto the
        # real module; snapshot them so exec_module can restore the truth
        self._saved = [(a, getattr(real, a, None)) for a in _IDENTITY_ATTRS]
        return real

    def exec_module(self, module):
        for attr, val in self._saved:
            setattr(module, attr, val)


class _AliasFinder(importlib.abc.MetaPathFinder):
    prefix = __name__ + "."

    def find_spec(self, fullname, path=None, target=None):
        if fullname == __name__ or fullname.startswith(self.prefix):
            real = _TARGET + fullname[len(__name__):]
            return importlib.util.spec_from_loader(
                fullname, _AliasLoader(real))
        return None


if not any(type(f).__name__ == "_AliasFinder" and
           getattr(f, "prefix", None) == __name__ + "."
           for f in sys.meta_path):
    # FIRST in meta_path: the default PathFinder would otherwise resolve
    # dotted alias imports through the real package's __path__ and mint a
    # SECOND module instance under the alias name
    sys.meta_path.insert(0, _AliasFinder())

# The alias package itself IS the real package (sanctioned self-replacement).
# __getattr__ and __dir__ serve concurrent importers that hold the alias module
# object while initialization completes.
def __getattr__(name: str):
    real = importlib.import_module(_TARGET)
    if name == "__all__":
        return getattr(real, "__all__", [n for n in vars(real) if not n.startswith("_")])
    return getattr(real, name)


def __dir__():
    return dir(importlib.import_module(_TARGET))


sys.modules[__name__] = importlib.import_module(_TARGET)
