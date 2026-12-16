"""A cache's pickle read back as untrusted input.

Loading a pickle runs whatever code it names, and a cache file may have been written by someone other
than the process that reads it: a pack import, a posted tree or a sandboxed tool whose write root holds
the cache. :class:`Unpickler` makes only the plain types and the exact classes its table names, and never
imports a module or walks a dotted name, so a file can make nothing but data. A reader admits the classes
its cache's values really hold, and treats any refusal as a miss.
"""
from __future__ import annotations

import collections
import copyreg
import io
import pickle
import pickletools
import types
from typing import Any, Dict, Iterable, Optional, Set, Tuple

#: The plain types a pickle may name: the containers, and complex, which a writer spells as a call.
#: Making one runs no code of its own. A pickle writes str, bytes, int, float and bool with opcodes of
#: their own and never by name, and admitting those names would let a file of a few bytes call
#: ``bytes(n)`` for any ``n``.
PLAIN_TYPES = (dict, list, tuple, set, frozenset, complex,
               collections.Counter, collections.OrderedDict, collections.defaultdict, collections.deque)

#: Immutable builtin C types whose class objects cannot have attributes set or deleted.
_IMMUTABLE_TYPES = frozenset({
    dict, list, tuple, set, frozenset, complex,
    collections.OrderedDict, collections.deque,
    types.SimpleNamespace,
})

ClassTable = Dict[Tuple[str, str], type]


class _ClassTable(dict):
    """Class mapping carrying the opt-in set of classes allowed constructor arguments."""

    def __init__(self, entries: Dict[Tuple[str, str], type], callable_classes: Iterable[type] = ()):
        super().__init__(entries)
        self.callable_classes: Set[type] = {c for c in callable_classes if isinstance(c, type)}


def class_table(classes: Iterable[type] = (), *, callable_classes: Iterable[type] = ()) -> ClassTable:
    """``(module, qualname) -> class`` of the plain types, ``classes`` and ``callable_classes``.

    A pickle may make an instance of a class in ``classes`` bare and then set its state, which is how
    the default reduce writes an object, and may never call the class with arguments, so no ``__init__``
    runs on values a file chose. ``callable_classes`` are the classes whose own pickles do call them
    with their contents (an exception, a ``str`` subclass, a class with ``__reduce__``): a reader names
    each one after reading what its constructor does with the arguments. A namedtuple needs no opt-in."""
    classes_t = tuple(classes)
    callable_t = tuple(callable_classes)
    entries = {(c.__module__, c.__qualname__): c for c in (*PLAIN_TYPES, *classes_t, *callable_t)}
    return _ClassTable(entries, callable_classes=callable_t)


class _StandInMeta(type):
    """Metaclass for per-load stand-ins: refuses ``BUILD`` class-attribute mutation."""

    def __setattr__(cls, name: str, value: Any) -> None:
        raise pickle.UnpicklingError(
            f"the pickle modifies {cls.__name__}.{name}, which plain_pickle refuses"
        )

    def __delattr__(cls, name: str) -> None:
        raise pickle.UnpicklingError(
            f"the pickle deletes {cls.__name__}.{name}, which plain_pickle refuses"
        )


def _is_pure_namedtuple(cls: type) -> bool:
    """True for standard ``collections.namedtuple`` / ``typing.NamedTuple`` subclasses."""
    fields = getattr(cls, "_fields", None)
    return (
        tuple in cls.__mro__
        and isinstance(fields, tuple)
        and cls.__init__ is object.__init__
        and getattr(cls, "__slots__", None) == ()
        and callable(getattr(cls, "_make", None))
    )


def _make_standin(cls: type, *, called: bool) -> type:
    """Return a fresh per-load stand-in class for ``cls`` that blocks class mutation and
    unsolicited constructor calls."""
    if cls is collections.Counter:
        def __new__(_st, *args, **kwargs):
            if kwargs or len(args) > 1 or (args and type(args[0]) is not dict):
                raise pickle.UnpicklingError(
                    "the pickle calls collections.Counter with arguments its writer never emits"
                )
            return collections.Counter(*args)
    elif cls is collections.defaultdict:
        def __new__(_st, *args, **kwargs):
            if args and isinstance(args[0], _StandInMeta):
                if not getattr(args[0], "_is_counter_standin", False):
                    raise pickle.UnpicklingError(
                        f"the pickle uses {args[0].__name__} as defaultdict.default_factory"
                    )
                args = (collections.Counter, *args[1:])
            return collections.defaultdict(*args, **kwargs)
    elif _is_pure_namedtuple(cls):
        nfields = len(cls._fields)

        def __new__(_st, *args, **kwargs):
            if kwargs or len(args) != nfields:
                raise pickle.UnpicklingError(
                    f"the pickle calls {cls.__qualname__} with arguments that do not match its fields"
                )
            return tuple.__new__(cls, args)
    elif called:
        def __new__(_st, *args, **kwargs):
            if cls.__new__ is object.__new__:
                return cls(*args, **kwargs) if (args or kwargs) else cls.__new__(cls)
            return cls.__new__(cls, *args, **kwargs)
    else:
        def __new__(_st, *args, **kwargs):
            if args or kwargs:
                raise pickle.UnpicklingError(
                    f"the pickle calls {cls.__qualname__} with arguments, which plain_pickle refuses"
                )
            return cls.__new__(cls)

    return _StandInMeta(
        cls.__name__,
        (),
        {"__new__": __new__, "_is_counter_standin": cls is collections.Counter},
    )


class StandIns:
    """One load's stand-ins: the class a pickle gets in place of each class its reader admits, made
    once per class and load, so a name read a million times makes one class. :class:`Unpickler` keeps
    one. A reader that cannot be an :class:`Unpickler`, because it reads its stream as it goes, keeps
    one per load too and returns ``admit(cls)`` from its ``find_class``; returning ``cls`` itself would
    let a ``BUILD`` set attributes on the real class for the whole process."""

    def __init__(self, callable_classes: Iterable[type] = ()):
        self.callable_classes: Set[type] = set(callable_classes)
        self._made: Dict[Tuple[type, bool], type] = {}

    def admit(self, cls: type, *, called: Optional[bool] = None) -> type:
        """``cls`` itself when no pickle can change it, else this load's stand-in for it. ``called``
        says whether the pickle may call the class with arguments (``callable_classes`` when None)."""
        if cls in _IMMUTABLE_TYPES:
            return cls
        key = (cls, (cls in self.callable_classes) if called is None else bool(called))
        if key not in self._made:
            self._made[key] = _make_standin(cls, called=key[1])
        return self._made[key]


def _no_extension_codes(data: bytes) -> None:
    """Refuse a pickle that uses an extension code while copyreg's extension cache holds anything.
    EXT1, EXT2 and EXT4 take an object from that cache without calling ``find_class``, so a code that
    some import registered and some plain load warmed would name a callable no table admits. A code
    that is not in the cache resolves through ``find_class`` like any global, and no cache's writer
    uses one. The check and the load are two steps: an extension that another thread registers and
    warms between them is not seen. Nothing in this repository or its dependencies registers one."""
    if not copyreg._extension_cache:
        return
    for op, _arg, _pos in pickletools.genops(data):
        if op.name in ("EXT1", "EXT2", "EXT4"):
            raise pickle.UnpicklingError("the pickle uses an extension code, which no cache writes")


class Unpickler(pickle.Unpickler):
    """Resolves a global from ``table`` only. ``pickle.Unpickler.find_class`` is never called, because it
    imports and walks dotted names, which is how ``memo`` plus ``os.system`` once reached ``os.system``.
    ``table`` is the reader's own dict, which a subclass may fill before it loads. Every mutable Python
    class is handed to pickle through a fresh per-load stand-in that blocks ``BUILD`` on the class
    itself and unsolicited constructor calls. A reader loads one pickle: the extension scan stops
    where the first one ends."""

    def __init__(self, file, table: ClassTable):
        data = file.read()
        _no_extension_codes(data)
        self._stream = io.BytesIO(data)
        super().__init__(self._stream)
        self.table = table
        self._stand_ins = StandIns()
        self.callable_classes: Set[type] = set(getattr(table, "callable_classes", ()))
        self._loaded = False

    def admit(self, cls: type, *, called: Optional[bool] = None) -> type:
        """What a ``find_class`` override returns for a class it admits (:meth:`StandIns.admit`). With
        ``called`` None the pickle may call the class when it is in ``callable_classes`` at that moment,
        so a subclass may add to the set, or put its own in its place, at any time before the load."""
        return self._stand_ins.admit(cls, called=(cls in self.callable_classes) if called is None else called)

    def consumed(self) -> int:
        """How many bytes the load has read. The C unpickler reads its stream no further than the
        pickle's STOP (it has no peek to read ahead with), so after a load any byte past this count
        is a byte after the pickle, which an exact reader refuses."""
        return self._stream.tell()

    def load(self):
        """The one pickle. A length the data does not hold is an UnpicklingError like any other
        refusal, never a MemoryError."""
        if self._loaded:
            raise pickle.UnpicklingError("a reader loads one pickle")
        self._loaded = True
        try:
            return super().load()
        except MemoryError:
            raise pickle.UnpicklingError("the pickle declares more than it holds") from None

    def find_class(self, module, name):  # noqa: D401 - pickle API
        cls = self.table.get((module, name))
        if not isinstance(cls, type):
            raise pickle.UnpicklingError(f"the pickle names {module}.{name}, which its reader does not admit")
        return self.admit(cls)


def loads(data: bytes, table: Optional[ClassTable] = None) -> Any:
    """``data`` unpickled by :class:`Unpickler` over ``table`` (the plain types alone when None)."""
    return Unpickler(io.BytesIO(data), class_table() if table is None else table).load()
