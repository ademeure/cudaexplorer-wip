"""Engine objects as plain data: a JSON tree plus a list of raw byte strings, never a pickle.

The build memos (``memo.py``, ``sasstrace/memo.py``) keep a finished build so a later op reuses it,
so the record must be plain data that nothing but this decoder turns back into objects, and the
decoder treats it as untrusted input. It calls no constructor, state hook or callable a record names: an object is
``object.__new__`` of a class from an exact table (the memo's ``allowed_classes``) with its
attributes set (a dataclass's every field among them), and a tuple or str subclass is the base
type's ``__new__`` with the stored value. Only a set or a mapping hashes its members, and a value's
weight is bounded before it does (:class:`_Decoder`). Every bytes value goes into one blob of raw
bytes (the caller writes it as its own file), so a cubin is never inflated into JSON text; its tag
names its offset, length and sha256, which the decoder checks.

An object reached twice is written once with an ``$id`` and then as ``{"$r": id}``, so a decoded
build shares its objects as the built one did (a planned point is the same object in the build's
point list and in its shard). A cycle, a class outside the table (a builtin or an enum included), or a
class whose pickled state would not be its plain attributes is refused at encode time with TypeError,
so the encoder writes only what the decoder reads, and the caller then keeps no record. Decode raises
ValueError on anything malformed or past its bounds, which the caller treats as a miss.

Tags (a dict whose first key starts with ``$`` is a tag; a plain dict with any such key is
written as ``$d``): ``$t`` tuple, ``$s`` set, ``$f`` frozenset, ``$l`` list (only with an
``$id``), ``$d`` dict as key-value pairs, ``$b`` / ``$ba`` bytes / bytearray as ``[offset, length,
sha256]`` in the blob, ``$x`` non-finite float, ``$c`` a collections type, ``$o`` engine
object, ``$r`` reference.
"""
from __future__ import annotations

import collections
import dataclasses
import hashlib
import math
from typing import Any, Dict, List, Optional, Tuple

ClassTable = Dict[Tuple[str, str], type]

# A defaultdict's factory, by name: only these builtin types (calling one runs no engine code).
_FACTORIES = {"list": list, "set": set, "dict": dict, "int": int, "float": float, "str": str}
# The builtin bases an engine class may extend, with how the decoder makes its instance.
_VALUE_BASES = (tuple, frozenset, str, int)
# Pickle hooks that would give an object a state other than its plain attributes.
_STATE_HOOKS = ("__reduce__", "__reduce_ex__", "__getstate__", "__setstate__")
_SCALARS = (type(None), bool, int, str)
# Builtin types an engine class may not extend: their items would not be its attributes.
_CONTAINERS = (dict, list, set, bytes, bytearray, float, collections.deque)
_MAPPINGS = (dict, collections.Counter, collections.OrderedDict, collections.defaultdict)


def _admitted(cls: type) -> bool:
    """Whether the format writes ``cls`` as an engine object: never a builtin or collections type
    (those have their own tags or none) and never an enum (its members are not plain state)."""
    return cls.__module__ not in ("builtins", "collections") and _plain_state(cls)


def _name(cls: type) -> str:
    return f"{cls.__module__}:{cls.__qualname__}"


def _base_of(cls: type) -> type:
    for base in _VALUE_BASES:
        if issubclass(cls, base):
            return base
    return object


def _plain_state(cls: type) -> bool:
    """Whether pickle would store an instance of ``cls`` as its attributes alone (a slots
    dataclass's generated state hooks do exactly that)."""
    base = _base_of(cls)
    for hook in _STATE_HOOKS:
        mine, theirs = getattr(cls, hook, None), getattr(base, hook, None)
        if mine is theirs:
            continue
        if getattr(mine, "__module__", None) == "dataclasses":
            continue
        return False
    return True


def _slot_names(cls: type) -> List[str]:
    names: List[str] = []
    for klass in cls.__mro__:
        slots = klass.__dict__.get("__slots__", ())
        if isinstance(slots, str):
            slots = (slots,)
        names += [s for s in slots if s not in ("__dict__", "__weakref__") and s not in names]
    return names


def _attrs(obj: Any) -> Dict[str, Any]:
    out = dict(getattr(obj, "__dict__", None) or {})
    for slot in _slot_names(type(obj)):
        try:
            out[slot] = object.__getattribute__(obj, slot)
        except AttributeError:
            pass  # an unset slot stays unset
    return out


class _Encoder:
    def __init__(self, classes: ClassTable):
        self.classes = classes
        self.chunks: List[bytes] = []
        self.offset = 0
        self.count: Dict[int, int] = {}
        self.ids: Dict[int, int] = {}
        self.checked: Dict[type, bool] = {}

    def _engine_class(self, cls: type) -> None:
        ok = self.checked.get(cls)
        if ok is None:
            ok = (self.classes.get((cls.__module__, cls.__qualname__)) is cls
                  and not issubclass(cls, _CONTAINERS) and _admitted(cls))
            self.checked[cls] = ok
        if not ok:
            raise TypeError(f"{_name(cls)} is not a class the memo keeps as plain data")

    def _children(self, obj: Any):
        t = type(obj)
        if t in (list, tuple, set, frozenset, collections.deque):
            return list(obj)
        if t in _MAPPINGS:
            return [x for kv in obj.items() for x in kv]
        if isinstance(obj, (bytes, bytearray, float)):
            return []
        self._engine_class(t)
        kids = list(_attrs(obj).values())
        if _base_of(t) in (tuple, frozenset):
            kids += list(obj)
        return kids

    def count_refs(self, obj: Any, stack: set) -> None:
        if type(obj) in _SCALARS:
            return
        oid = id(obj)
        if oid in stack:
            raise TypeError("the build holds a reference cycle")
        seen = self.count.get(oid, 0)
        self.count[oid] = seen + 1
        if seen:
            return
        stack.add(oid)
        for child in self._children(obj):
            self.count_refs(child, stack)
        stack.discard(oid)

    def _shared(self, obj: Any) -> Tuple[Optional[dict], Optional[int]]:
        """``({"$r": id}, None)`` for a repeat visit, ``(None, id)`` for the first visit of a
        shared object, ``(None, None)`` for an object reached once."""
        oid = id(obj)
        if oid in self.ids:
            return {"$r": self.ids[oid]}, None
        if self.count.get(oid, 1) > 1:
            self.ids[oid] = len(self.ids)
            return None, self.ids[oid]
        return None, None

    def _pairs(self, d) -> list:
        return [[self.enc(k), self.enc(v)] for k, v in d.items()]

    def enc(self, obj: Any) -> Any:
        t = type(obj)
        if t in _SCALARS:
            return obj
        if t is float:
            return obj if math.isfinite(obj) else {"$x": repr(obj)}
        ref, new_id = self._shared(obj)
        if ref is not None:
            return ref
        if new_id is not None and t is dict:
            out = {"$d": self._pairs(obj)}  # its "$id" must follow a tag, never plain keys
        else:
            out = self._enc_new(obj, t)
        if new_id is not None:
            if not isinstance(out, dict):
                out = {"$l": out}
            out["$id"] = new_id
        return out

    def _enc_new(self, obj: Any, t: type) -> Any:
        if t is list:
            return [self.enc(v) for v in obj]
        if t is dict:
            if all(type(k) is str and not k.startswith("$") for k in obj):
                return {k: self.enc(v) for k, v in obj.items()}
            return {"$d": self._pairs(obj)}
        if t is tuple:
            return {"$t": [self.enc(v) for v in obj]}
        if t is set:
            return {"$s": [self.enc(v) for v in obj]}
        if t is frozenset:
            return {"$f": [self.enc(v) for v in obj]}
        if t is bytes or t is bytearray:
            data = bytes(obj)
            where = [self.offset, len(data), hashlib.sha256(data).hexdigest()]
            self.chunks.append(data)
            self.offset += len(data)
            return {("$b" if t is bytes else "$ba"): where}
        if t is collections.Counter or t is collections.OrderedDict:
            return {"$c": t.__name__, "d": self._pairs(obj)}
        if t is collections.defaultdict:
            factory = obj.default_factory
            name = next((n for n, f in _FACTORIES.items() if f is factory), None)
            if factory is not None and name is None:
                raise TypeError("a defaultdict whose factory is not a builtin type")
            return {"$c": "defaultdict", "f": name, "d": self._pairs(obj)}
        if t is collections.deque:
            return {"$c": "deque", "v": [self.enc(v) for v in obj], "m": obj.maxlen}
        self._engine_class(t)
        out: Dict[str, Any] = {"$o": _name(t)}
        base = _base_of(t)
        if base in (tuple, frozenset):
            out["v"] = [self.enc(v) for v in obj]
        elif base is str:
            out["v"] = str.__str__(obj)
        elif base is int:
            out["v"] = int.__index__(obj)
        attrs = _attrs(obj)
        if any(k.startswith("$") for k in attrs):
            raise TypeError(f"{_name(t)} has an attribute named like a tag")
        if attrs:
            out["a"] = {k: self.enc(v) for k, v in attrs.items()}
        return out


def encode(value: Any, classes: ClassTable) -> Tuple[Any, bytes]:
    """``value`` as ``(tree, blob)``: a JSON-ready tree and the raw bytes its ``$b`` tags point
    into. Raises TypeError for anything the format cannot hold exactly."""
    import gc
    enc = _Encoder(classes)
    was_on = gc.isenabled()
    gc.disable()  # as in decode: the tree's many small dicts hold no cycle
    try:
        enc.count_refs(value, set())
        tree = enc.enc(value)
    except RecursionError as exc:
        raise TypeError("the build nests too deeply for the memo") from exc
    finally:
        if was_on:
            gc.enable()
    return tree, b"".join(enc.chunks)


_ATOMS = frozenset({str, int, float, bool, type(None)})


class _Decoder:
    """Turns a record back into objects within fixed bounds, because a record one op wrote is
    untrusted input to the next. Every value's weight counts what a walk over it visits, a
    reference counting the whole object it names, so a few hundred bytes of references cannot ask
    a set to hash 2^35 elements: the decode refuses once any weight passes ``max_weight``, before
    the container that would hash or copy it is made. The bytes the tags take from the blob add up
    to at most the blob's size."""

    def __init__(self, classes: ClassTable, blob: bytes, max_weight: int):
        self.classes = classes
        self.blob = memoryview(blob)
        self.bytes_left = len(blob)
        self.max_weight = max_weight
        self.refs: Dict[int, Any] = {}
        self.admitted: Dict[str, type] = {}
        # id -> (value, weight); holding the value keeps its id from being reused
        self.weights: Dict[int, Tuple[Any, int]] = {}

    def _weigh(self, items) -> int:
        weight = 1
        weights = self.weights
        for x in items:
            if type(x) in _ATOMS:
                weight += 1
                continue
            known = weights.get(id(x))
            if known is not None:
                weight += known[1]
            elif type(x) is list:
                weight += self._note(x, self._weigh(x))  # a plain array: its one parent weighs it
            else:
                weight += 1
        if weight > self.max_weight:
            raise ValueError(f"the record expands past {self.max_weight} values")
        return weight

    def _note(self, value: Any, weight: int) -> int:
        self.weights[id(value)] = (value, weight)
        return weight

    def _cls(self, name: Any) -> type:
        cls = self.admitted.get(name)
        if cls is not None:
            return cls
        if not isinstance(name, str) or ":" not in name:
            raise ValueError(f"bad class name {name!r}")
        mod, qual = name.split(":", 1)
        cls = self.classes.get((mod, qual))
        if not isinstance(cls, type) or not _admitted(cls):
            raise ValueError(f"the record names {name}, which the memo does not admit")
        self.admitted[name] = cls
        return cls

    def _list(self, v: Any) -> list:
        if not isinstance(v, list):
            raise ValueError("a tag's value is not a list")
        return v

    def _pairs(self, v: Any) -> list:
        pairs = self._list(v)
        if not all(isinstance(p, list) and len(p) == 2 for p in pairs):
            raise ValueError("a mapping's entries are not pairs")
        return pairs

    def _blob(self, where: Any) -> bytes:
        if not (isinstance(where, list) and len(where) == 3 and type(where[0]) is int
                and type(where[1]) is int and 0 <= where[0]
                and 0 <= where[1] <= len(self.blob) - where[0]):
            raise ValueError(f"blob range {where!r} is not inside the blob")
        if where[1] > self.bytes_left:
            raise ValueError("the record's byte ranges add up to more than its blob")
        self.bytes_left -= where[1]
        data = bytes(self.blob[where[0]:where[0] + where[1]])
        if hashlib.sha256(data).hexdigest() != where[2]:
            raise ValueError(f"the bytes at {where[0]} do not match their sha256")
        return data

    def hook(self, d: dict) -> Any:
        # The encoder writes a tag's own key first and never writes a plain dict with a "$" key,
        # so the first key decides; most tags are tuples, which take the short path.
        if not d:
            return d
        first = next(iter(d))
        if first[:1] != "$":
            self._note(d, self._weigh(d.values()))
            return d
        if first == "$t" and len(d) == 1:
            v = d["$t"]
            if type(v) is list:
                out = tuple(v)
                self._note(out, self._weigh(v))
                return out
        if "$r" in d:
            if len(d) != 1 or type(d["$r"]) is not int or d["$r"] not in self.refs:
                raise ValueError("a reference to an object not yet defined")
            return self.refs[d["$r"]]
        new_id = d.pop("$id", None)
        weight = self._weigh(d.values())  # before the container that hashes or copies them
        out = self._make(d)
        if type(out) not in _ATOMS:
            self._note(out, weight)
        if new_id is not None:
            if type(new_id) is not int or new_id in self.refs:
                raise ValueError("a bad or repeated object id")
            self.refs[new_id] = out
        return out

    def _make(self, d: dict) -> Any:
        if len(d) == 1:
            (tag, v), = d.items()
            if tag == "$l":
                return self._list(v)
            if tag == "$t":
                return tuple(self._list(v))
            if tag == "$s":
                return set(self._list(v))
            if tag == "$f":
                return frozenset(self._list(v))
            if tag == "$d":
                return {k: val for k, val in self._pairs(v)}
            if tag == "$b":
                return self._blob(v)
            if tag == "$ba":
                return bytearray(self._blob(v))
            if tag == "$x":
                if v not in ("nan", "inf", "-inf"):
                    raise ValueError(f"bad float {v!r}")
                return float(v)
        if "$c" in d:
            kind = d["$c"]
            if kind == "Counter":
                return collections.Counter({k: v for k, v in self._pairs(d.get("d"))})
            if kind == "OrderedDict":
                return collections.OrderedDict(self._pairs(d.get("d")))
            if kind == "defaultdict":
                name = d.get("f")
                if name is not None and name not in _FACTORIES:
                    raise ValueError(f"bad defaultdict factory {name!r}")
                out = collections.defaultdict(_FACTORIES.get(name) if name else None)
                out.update({k: v for k, v in self._pairs(d.get("d"))})
                return out
            if kind == "deque":
                items, maxlen = self._list(d.get("v")), d.get("m")
                if maxlen is not None and not (type(maxlen) is int and 0 <= maxlen < 1 << 62):
                    raise ValueError("bad deque maxlen")
                return collections.deque(items, maxlen)
            raise ValueError(f"bad collection {kind!r}")
        if "$o" in d:
            return self._object(self._cls(d["$o"]), d)
        raise ValueError(f"unknown tag in {sorted(d)!r}")

    def _object(self, cls: type, d: dict) -> Any:
        base = _base_of(cls)
        if base is tuple:
            obj = tuple.__new__(cls, self._list(d.get("v")))
        elif base is frozenset:
            obj = frozenset.__new__(cls, self._list(d.get("v")))
        elif base is str:
            if not isinstance(d.get("v"), str):
                raise ValueError("a str subclass without its text")
            obj = str.__new__(cls, d["v"])
        elif base is int:
            if type(d.get("v")) is not int:
                raise ValueError("an int subclass without its value")
            obj = int.__new__(cls, d["v"])
        else:
            obj = object.__new__(cls)
        attrs = d.get("a") or {}
        if not isinstance(attrs, dict) or not all(type(k) is str for k in attrs):
            raise ValueError("an object's attributes are not a mapping")
        if dataclasses.is_dataclass(cls):
            missing = [f.name for f in dataclasses.fields(cls) if f.name not in attrs]
            if missing:
                raise ValueError(f"{cls.__qualname__} lacks its fields {missing[:3]}")
        slots = set(_slot_names(cls))
        has_dict = hasattr(obj, "__dict__")
        for k, v in attrs.items():
            if k in slots:
                object.__setattr__(obj, k, v)
            elif has_dict:
                obj.__dict__[k] = v
            else:
                raise ValueError(f"{cls.__qualname__} has no attribute slot {k!r}")
        return obj


# A record's weight may reach this many values per byte of its JSON, plus a floor. A real build
# weighs 0.09 to 0.19 values per byte (bar_skew's ktime and SASS-trace builds and a 3,688-row ktime
# build on the host), because its shared objects are small; a record past the bound is
# refused, never expanded.
WEIGHT_PER_BYTE = 4
WEIGHT_FLOOR = 1 << 20


def decode(text, classes: ClassTable, blob: bytes) -> Any:
    """The value :func:`encode` wrote as ``text`` (its JSON) and ``blob``. Raises ValueError for
    anything malformed, past its weight or byte bounds, or naming a class outside ``classes``;
    any other error the decode meets is a ValueError too, so a caller has one miss to handle."""
    import gc
    import json
    dec = _Decoder(classes, blob, WEIGHT_FLOOR + WEIGHT_PER_BYTE * len(text))
    # The decode makes every object once and no cycle among them, yet its many small dicts set off
    # the collector's full passes over the whole heap (a 3,700-row build's first hit took 270 ms
    # with it on and 27 ms with it off, on the host 2026-10-24), so it is off for the decode.
    was_on = gc.isenabled()
    gc.disable()
    try:
        value = json.loads(text, object_hook=dec.hook)
        if type(value) is list:
            dec._weigh(value)
        return value
    except ValueError:
        raise
    except Exception as exc:  # noqa: BLE001 - a hostile record is a miss, whatever it trips
        raise ValueError(f"malformed record: {type(exc).__name__}: {exc}") from exc
    finally:
        if was_on:
            gc.enable()
