"""Test stand-ins built from the real class, so they keep up when the real class grows.

A hand-written stand-in (a ``SimpleNamespace`` or a small fake class passed where code expects a real
pool, config or session) lists only the attributes its test needed on the day it was written, so a
later change that makes the code under test read one more attribute turns that test red. These
helpers build the stand-in from the real class instead. Every unit's pytest has ``testing/`` on its
path, so a test imports them as ``from standin import standin, standin_class``.

``standin(Real, extra=(), methods=True, **overrides)`` returns an object that carries every
non-dunder attribute the real class defines in its class body (class-level values, methods,
properties and other descriptors) along its MRO, with each override set on the object.
``standin_class(Real, extra=(), methods=True)`` returns that as a class to subclass, for a stand-in
that the code under test constructs itself.

- A name the real class body does not define is refused with a ``TypeError`` that names the class
  and the attribute: an override for ``standin``, or a name a ``standin_class`` subclass body
  defines (dunders such as ``__init__`` are the subclass's own). ``extra`` names the exceptions:
  attributes the real class sets only in ``__init__``, which are not in its class body, and a
  subclass's own helpers.
- Copying reads each class ``__dict__``, so no property or other descriptor runs while the stand-in
  is built. Each runs only when something reads it, as on a real instance, and an overridden name is
  left out of the stand-in's class so its descriptor never runs.
- A class-level value whose type is exactly dict, list or set is copied shallowly, so a real method
  that changes it through ``self`` changes the stand-in's copy, not the real class's. Names that
  share one object on the real class share one copy. A method that
  writes through the class name, a subclass of those types (defaultdict, OrderedDict, Counter) and
  an identity check against the real class's object are not covered.
- Dunders are not copied, so a stand-in is not callable, not a context manager and always truthy,
  unless a ``standin_class`` subclass defines those methods. Slot descriptors (``__slots__``) are
  not copied either, because they refuse any object but a real instance; a slot name is still
  accepted as an override.
- A dataclass field with no default has no class-level value, so it must go in ``extra=``.
- The stand-in is not an instance of the real class. Its real ``__init__``, ``__new__`` and
  ``__del__`` never run, so building one opens no socket, worker or file. A copied method that uses
  zero-argument ``super()`` refuses, so override such a method.
- A descriptor that raises AttributeError while it is read (a property reading state only
  ``__init__`` sets, say) is reported as defined by its class but failing to read, and it is not
  read again, so a ``getattr(obj, name, default)`` probe runs it once.
- ``methods=False`` copies values, properties and data descriptors but no methods (anything else
  callable or bindable). Use it for a deliberately partial stand-in whose callers probe optional
  methods with ``getattr(obj, "name", default)``: with real methods copied, each probe would find
  one and run it against state the stand-in never set. Borrow a method that should run for real by
  naming it in the subclass body (``loop = Real.loop``).

Where a test pins no behaviour of the object, ``unittest.mock.create_autospec(Real, instance=True)``
is the lighter choice: it absorbs every real method with a recording mock and refuses unknown names.
"""
from __future__ import annotations

import functools
import types
from typing import Any, Iterable


def _is_dunder(name: str) -> bool:
    return len(name) > 4 and name.startswith("__") and name.endswith("__")


def _is_method(value: Any) -> bool:
    """A method-like class attribute: a function, a static or class method, or any other callable
    or bindable object (an lru_cache wrapper, partialmethod, singledispatchmethod), but not a
    property, a data descriptor or a nested class."""
    if isinstance(value, (property, functools.cached_property, type)):
        return False
    kind = type(value)
    if hasattr(kind, "__set__") or hasattr(kind, "__delete__"):
        return False
    return callable(value) or hasattr(kind, "__get__")


def _class_entries(real: type, methods: bool) -> dict[str, Any]:
    """The real class body's non-dunder entries as attribute lookup would find them."""
    entries: dict[str, Any] = {}
    copies: dict[int, Any] = {}                     # one copy per container, for shared aliases
    for cls in reversed(real.__mro__[:-1]):         # the last is object
        for name, value in vars(cls).items():
            if _is_dunder(name):
                continue
            if isinstance(value, types.MemberDescriptorType):
                # a slot reads an unset instance field, which a stand-in cannot hold; it still
                # hides a base class's entry of that name, as it does on the real class
                entries.pop(name, None)
                continue
            if not methods and _is_method(value):
                entries.pop(name, None)             # it hides any earlier class's value too
            else:
                if type(value) in (dict, list, set):
                    value = copies.setdefault(id(value), type(value)(value))
                entries[name] = value
    return entries


def _refuse_unknown(real: type, extra: Iterable[str], names: Iterable[str], where: str) -> None:
    known = {n for cls in real.__mro__[:-1] for n in vars(cls)} | set(extra)
    unknown = sorted(n for n in names if n not in known)
    if unknown:
        raise TypeError(
            f"{where} names {', '.join(map(repr, unknown))}, which "
            f"{real.__module__}.{real.__qualname__} does not define in its class body; fix the "
            f"name, or name it in extra= if the real class sets it in __init__")


def _build(real: type, extra: tuple, leave_out: Iterable[str], methods: bool) -> type:
    label = f"standin({real.__name__})"

    def __getattr__(self, name):
        # Python calls this after normal lookup failed, which includes a descriptor that raised
        # AttributeError while it was read; it is not read again, because a probe would rerun it
        owner = next((c for c in type(self).__mro__ if name in vars(c)), None)
        if owner is not None:
            if owner is cls:                    # copied from the real class: name the one in its MRO
                # (none there when a test patched it onto the stand-in class itself)
                owner = next((c for c in real.__mro__ if name in vars(c)), owner)
            raise AttributeError(f"{label}.{name} is defined by {owner.__qualname__}, but reading "
                                 f"it raised AttributeError")
        raise AttributeError(
            f"{label} has no {name!r}, and {real.__name__} does not define it in its class body; "
            f"if the real class sets it in __init__, pass {name}=... and name it in extra=")

    def __init_subclass__(sub, **kw):
        super(cls, sub).__init_subclass__(**kw)
        _refuse_unknown(real, extra, (n for n in vars(sub) if not _is_dunder(n)),
                        f"the stand-in class {sub.__qualname__}")

    cls = type(label, (), {"__module__": __name__, "__getattr__": __getattr__,
                           "__init_subclass__": classmethod(__init_subclass__)})
    for name, value in _class_entries(real, methods).items():
        if name not in leave_out:
            # setattr, not the type() namespace, so no copied descriptor's __set_name__ runs again
            type.__setattr__(cls, name, value)
    return cls


def standin_class(real: type, /, *, extra: Iterable[str] = (), methods: bool = True) -> type:
    """A class carrying ``real``'s class-body attributes, to subclass (see the module docstring)."""
    return _build(real, tuple(extra), (), methods)


def standin(real: type, /, *, extra: Iterable[str] = (), methods: bool = True,
            **overrides: Any) -> Any:
    """A stand-in object for an instance of ``real``, with ``overrides`` set on it (see the module
    docstring)."""
    extra = tuple(extra)
    _refuse_unknown(real, extra, overrides, f"standin({real.__name__})")
    obj = object.__new__(_build(real, extra, overrides, methods))
    obj.__dict__.update(overrides)
    return obj
