"""One namespace for a module split into parts.

verify_barriers re-exports what its barrier_* parts define, and tools and tests still
patch those names on the parent (the factory's elision.py sets
``verify_barriers.FP64_RCOVER_ARCHES = ()``).  Such a write reaches every part bound to
the same object, as it did when the parts were one file.
"""
import sys
import types

_MISSING = object()
_PARTS = {}
# (parent, name) -> the parts a delete took the name from, so a later set gives it back
_TAKEN = {}


class _Parent(types.ModuleType):
    def __setattr__(self, name, value):
        _forward(self, name, value)
        super().__setattr__(name, value)

    def __delattr__(self, name):
        _forward(self, name, _MISSING)
        super().__delattr__(name)


def _forward(parent, name, value):
    old = parent.__dict__.get(name, _MISSING)
    if old is _MISSING:
        if value is not _MISSING:
            for part in _TAKEN.pop((parent.__name__, name), ()):
                part.__dict__[name] = value
        return
    for part in _PARTS[parent.__name__]:
        ns = part.__dict__
        if ns.get(name, _MISSING) is old:
            if value is _MISSING:
                del ns[name]
                _TAKEN.setdefault((parent.__name__, name), []).append(part)
            else:
                ns[name] = value


def share(name, parts):
    """Make attribute writes on module ``name`` reach the modules named in ``parts``."""
    _PARTS[name] = tuple(sys.modules[p] for p in parts)
    sys.modules[name].__class__ = _Parent


def parts(name):
    """The modules ``share`` made module ``name``'s parts; () for a module never split."""
    return _PARTS.get(name, ())
