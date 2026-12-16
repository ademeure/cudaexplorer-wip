#!/usr/bin/env python3
"""The ISA viewer's schema store: a schema held as its file's bytes behind a native index.

A process serving every arch held each schema as parsed dicts, about 14 bytes per byte of its
schema.json (viewer/docs/SERVER.md "Memory"). Here a schema is its file's bytes, and the native
library (sass-isa/native/viewerstore, `make viewerstore-native`) finds where each member of an
object starts and ends, so Python parses one variant at a time with its own json module. A value
read from the store is therefore the value `json.loads` of the whole file holds, with its key order,
its None, [] and {}.

    schema, sha256 = load_schema(path)

gives a read-only Mapping (Doc) whose top-level members are parsed on first use and kept, and whose
`schema["variants"]` is a read-only Mapping of variants, each parsed when it is read, with the last
ones read kept (_CACHE_BYTES of their JSON), and one still held anywhere read as that same object.
Every value the store gives is read-only too: its dicts and lists are FrozenDict and FrozenList,
which read as dicts and lists (isinstance, ==, json.dumps) and raise TypeError on every write;
copy, pickle and fromkeys give plain values, and plain(obj) gives a mutable deep copy. A Doc is a Mapping, not a dict, so json.dumps refuses it: write
plain(obj) or dump_json(obj, f), which writes what json.dump(plain(obj), f) writes.
set_modifier_orders gives variants the modifier order decode.pin_modifier_order chose.
open_schema(path) reads a schema as
`json.load(open(path))` does, never gunzipped, and load_json(path, ...) holds another large JSON
file (the atlas's schema or ptx_correlation) as isa_atlas_forms.read_json reads it, gunzipped when
its name ends in .gz; a file whose bytes break its reader's rule gives that reader's error. One
difference stays: the store reads bytes, so under a locale that is not UTF-8, where `open(path)`
may refuse UTF-8 JSON, the store reads it (the viewer runs in UTF-8). Code that reads one field of
every variant asks field_items(variants, key), which the library reads without parsing the
variants; opcode_candidates and subset narrow a routing scan to the variants whose opcode a word
can hold.

At load the library checks the whole file and refuses one Python could read otherwise (NaN or
Infinity, a BOM, a lone surrogate, a key given twice in one object, an int longer than Python may
read, nesting past 64, bytes that are not UTF-8; src/lib.rs Parser). Such a file loads through
Python's json as the legacy store reads it, its errors included, said in one stderr line and
counted in STATS (site "load"). The checked-in schemas are ASCII JSON, so they never take that path.

The library answers one scan over every variant itself: isa_search (/api/isa_search, ported from
isa_search_py). It refuses a variant or a query whose JSON it would not read as Python does, and
Python answers that one. Every refusal, of a load, a field or a scan, counts in STATS, and
shadow-strict raises on one.

The Encoding lab's index reads a variant through slim(variants, vk), which leaves each large value
table in the file as a Table, and modcombo.TableCarrier asks Table.scan for the few values a
query can use. A handful of variants hold nearly all of a schema's values (TABLE_MIN), so the
index keeps every variant's carriers and still holds no Python object per value.

VIEWER_NATIVE_STORE: unset, 1 or auto, the native store, and a missing or stale library raises
RuntimeError at first use naming `make viewerstore-native`, in the shadow modes too. 0: plain
dicts from json.loads, the legacy store, LEGACY. shadow: both, each native answer compared
with Python's (values, types and order) and a difference told on stderr; shadow-strict raises
AssertionError on one. VIEWER_NATIVE_STORE_LIB names another build of the library.
tools/stall/native_lib.Library loads it and checks its stamp, REF_SHA, the sha256 of the Python the
library ports (PORTED and PORTED_MODCOMBO below) and of the values of the modcombo constants it
bakes in (BAKED), which `python3 tools/viewerstore.py --write` writes. A BAKED constant that
changes after the library loaded makes it stale too, so a test that patches one sets
VIEWER_NATIVE_STORE=0. A ported function whose stamp cannot be compared (a wrapper, a swap,
unreadable source) raises as well, except under the shadow modes, where Python answers the ports
and the refusal counts; a test that patches one runs under shadow or VIEWER_NATIVE_STORE=0.
"""
from __future__ import annotations

import copy
import ctypes
import gzip
import hashlib
import json
import os
import re
import sys
import threading
import weakref
from array import array
from collections import OrderedDict
from collections.abc import Mapping
from pathlib import Path

_HERE = os.path.dirname(os.path.abspath(__file__))
if os.path.join(_HERE, "stall") not in sys.path:
    sys.path.insert(0, os.path.join(_HERE, "stall"))
import native_lib  # noqa: E402  -- the native libraries' shared loader
from rsi_core import forksafe  # noqa: E402

ABI = 3
CRATE = Path(_HERE).parent / "native" / "viewerstore"
KNOB = "VIEWER_NATIVE_STORE"
LIB_KNOB = "VIEWER_NATIVE_STORE_LIB"
#: JSON bytes of the values a lazy Doc (a schema's variants, a PTX section) keeps parsed; the newest
#: is kept even when it alone is larger. Parsed, they take about ten times as much.
_CACHE_BYTES = 2 << 20
#: a member that is a Doc whose values are parsed as they are read, the last _CACHE_BYTES kept
LAZY = {"budget": _CACHE_BYTES}
#: a schema's members that are such Docs
SCHEMA_KIDS = {"variants": LAZY}
#: the one key of a Table's stand-in in the library's slim text of a variant (src/lib.rs TABLE_KEY)
TABLE_KEY = "<viewerstore.table>"
#: A modifier group's `values` object of this many members or more stays in the file when the
#: Encoding lab reads its variant (slim): a Table. On sm_120a 8 of 573 variants hold 90% of the
#: 1,150,180 values (F2FP_0E3E alone 196,662), while a variant's median is 13 (the build box, 2026-12-04,
#: probe1.py of the lane's scratch), so everything below this is cheap to hold as Python objects.
#: slim never goes below 2: modcombo reads a Table as a group of more than one value (_two_valued).
TABLE_MIN = 256
_READ_ONLY = "the schema store's values are read-only: viewerstore.plain(value) gives a mutable copy"
_NO_LIBRARY = "libviewerstore is missing or stale: run `make viewerstore-native` ({})"
_STALE_PORT = ("libviewerstore ports other Python than this checkout's: port the change to lib.rs, "
               "run tools/viewerstore.py --write, then make viewerstore-native ({})")
_UNCHECKED = ("libviewerstore's stamp cannot be checked against this checkout's Python ({}): a "
              "ported function must be its module's own, unwrapped and readable; then run "
              "tools/viewerstore.py --write and make viewerstore-native")

#: the Python the library ports: this module's search, and what modcombo reads of a group's
#: values (Carrier's readings, which table_json answers for a TableCarrier), with every function
#: and class those read from their module (test_viewerstore holds them to it)
PORTED = ("isa_search_py", "grp_bits")
PORTED_MODCOMBO = ("Carrier", "TableCarrier", "Choice", "choice_is_clean", "standing", "_reading",
                   "_group_choices", "_value_tokens", "_suppressed", "_width", "_names_sha")
#: modcombo's constants the library hard-codes (src/lib.rs suppressed, which is both patterns):
#: their values are part of the port stamp
BAKED = ("_SUPPRESSED_RE", "_PLACEHOLDER_TOKEN_RE")


def _modcombo():
    import modcombo
    return modcombo


def _baked() -> str:
    """BAKED's values in modcombo as the stamp's text: a pattern as its text and flags, a set
    sorted."""
    mc = _modcombo()
    out = []
    for name in BAKED:
        value = getattr(mc, name, None)
        if isinstance(value, re.Pattern):
            value = (value.pattern, int(value.flags))
        elif isinstance(value, (set, frozenset)):
            value = sorted(value)
        out.append(f"{name}={value!r}")
    return "\n".join(out)


class _Library(native_lib.Library):
    """native_lib.Library whose port stamp also covers BAKED's values. A library that loaded is
    stale again once a BAKED value differs from the one its load checked."""

    def __init__(self, *args):
        super().__init__(*args)
        self._baked_at = {}     # library path -> _baked() when it first loaded

    def ref_sha(self, objs=None):
        sha = super().ref_sha(objs)
        return None if sha is None else hashlib.sha256(f"{sha}\n{_baked()}".encode()).hexdigest()

    def load(self):
        try:
            baked = _baked()
        except Exception as e:  # noqa: BLE001 -- as native_lib's own load failures: no library
            return None, f"native library failed to load: {type(e).__name__}: {e}"
        lib, why = super().load()
        if lib is not None and self._baked_at.setdefault(str(self.path()), baked) != baked:
            return None, "native library ported from other values of modcombo's BAKED constants"
        return lib, why


LIB = _Library("viewerstore", CRATE, ABI, lambda: os.environ.get(LIB_KNOB),
               [(lambda: sys.modules[__name__], PORTED), (_modcombo, PORTED_MODCOMBO)])
#: every refusal, a patched port's too, fails a shadow-strict run
STATS = native_lib.Stats("viewerstore")
# every Doc's and memo's cache; held across no parse and no call into the library
_LOCK = forksafe.fresh(threading.Lock())
_NO = object()
_UNSTAMPED: dict = {}   # path -> the library, loaded while a ported function is patched


def mode() -> str:
    """'0' (the legacy store), '1', 'auto', 'shadow' or 'shadow-strict'; unset is '1'."""
    return native_lib.mode(os.environ.get(KNOB))


def native() -> bool:
    """Whether load_schema gives native Docs (every mode but 0)."""
    return mode() != "0"


class Refused(ValueError):
    """A load asked not to fall back (fallback=False) of a file the library refuses."""


class _Buf(ctypes.Structure):
    _fields_ = (("ptr", ctypes.c_void_p), ("len", ctypes.c_size_t))


def _configured(lib):
    if not getattr(lib, "_viewerstore_ready", False):
        sz, txt, out = ctypes.c_size_t, ctypes.c_char_p, ctypes.POINTER(_Buf)
        lib.viewerstore_free.argtypes = [ctypes.c_void_p, sz]
        lib.viewerstore_free.restype = None
        lib.viewerstore_members.argtypes = [txt, sz, sz, sz, ctypes.c_int32, out]
        lib.viewerstore_field.argtypes = [txt, sz, ctypes.POINTER(ctypes.c_uint64), sz, txt, sz,
                                          out]
        lib.viewerstore_isa_search.argtypes = [txt, sz, sz, sz, txt, sz, out]
        lib.viewerstore_slim.argtypes = [txt, sz, sz, sz, sz, out]
        lib.viewerstore_table.argtypes = [txt, sz, sz, sz, txt, sz, out]
        for fn in (lib.viewerstore_members, lib.viewerstore_field, lib.viewerstore_isa_search,
                   lib.viewerstore_slim, lib.viewerstore_table):
            fn.restype = ctypes.c_int32
        lib._viewerstore_ready = True
    return lib


def library():
    """The library, as the store's first native use loads it (scripts/native_libs.py's check): one
    that is missing or stale, or whose stamp could not be checked, raises RuntimeError naming the
    reason and `make viewerstore-native`, so a check never reports a stamp it did not compare."""
    lib, why = _lib()
    if why is not None:
        raise RuntimeError(_UNCHECKED.format(why))
    return lib


def _lib():
    """(the library, None when its ported scans may answer, else why Python answers them). A
    missing or stale library raises RuntimeError: the native store has no quiet fallback, and a
    changed BAKED constant makes it stale (_Library). A ported function that is not the code the
    stamp covers (a wrapper, a swap, unreadable source) raises too, except under the shadow modes,
    where Python answers the ports and each refusal counts (shadow-strict raises on it)."""
    lib, why = LIB.load()
    if lib is None and why.startswith("native library ported from"):
        raise RuntimeError(_STALE_PORT.format(why))
    if lib is None and not why.startswith("patched"):
        raise RuntimeError(_NO_LIBRARY.format(why))
    if lib is not None and not LIB.live_ok():
        why = "patched: a ported function was swapped after the library loaded"
    if why is None:
        return _configured(lib), None
    if not mode().startswith("shadow"):
        raise RuntimeError(_UNCHECKED.format(why))
    if lib is None:
        # a ported function was swapped before the first load: the store runs and Python answers
        # the ports (Library.load checked the library's lib.rs and ABI before that)
        path = str(LIB.path())
        with _LOCK:
            lib = _UNSTAMPED.get(path)
            if lib is None:
                lib = _UNSTAMPED[path] = _configured(ctypes.CDLL(path))
        return lib, why
    return _configured(lib), why


def _call(lib, fn, *args) -> tuple:
    """(rc, text) of one library call: 0 an answer, 1 a refusal and its reason. The answer's buffer
    is freed whatever is raised once the call returns (a signal handler's exception, say)."""
    out = _Buf()
    try:
        rc = fn(*args, ctypes.byref(out))
        text = ctypes.string_at(out.ptr, out.len).decode("utf-8") if out.ptr else ""
    finally:
        if out.ptr:
            lib.viewerstore_free(out.ptr, out.len)
    if rc not in (0, 1):
        raise RuntimeError(f"libviewerstore: {text}")
    return rc, text


def _differs(site: str, native_value, python_value) -> None:
    """A shadow run's comparison of one answer: told on stderr, raised under shadow-strict."""
    if _canon(native_value) == _canon(python_value):
        return
    msg = f"viewerstore shadow: {site}: the native answer differs from Python's"
    if mode() == "shadow-strict":
        raise AssertionError(msg)
    print(msg, file=sys.stderr)


def _canon(x):
    """A value with its types and its dicts' key order, for _differs: a float by its repr, so -0.0
    is not 0.0, and a FrozenDict or FrozenList as the dict or list it reads as."""
    if isinstance(x, (dict, Doc)):
        return ("dict", tuple((k, _canon(v)) for k, v in x.items()))
    if isinstance(x, list):
        return ("list", tuple(_canon(y) for y in x))
    if isinstance(x, tuple):
        return ("tuple", tuple(_canon(y) for y in x))
    if isinstance(x, (set, frozenset)):
        return ("set", tuple(sorted(_canon(y) for y in x)))
    if isinstance(x, float):
        return ("float", repr(x))
    return (type(x).__name__, x)


# ---- read-only values ----------------------------------------------------------------------------

def _thaw(x):
    """A plain copy of a JSON value: its dicts and lists, read-only or not, become plain ones."""
    if isinstance(x, dict):
        return {k: _thaw(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_thaw(y) for y in x]
    return x


def _read_only(*_args, **_kw):
    raise TypeError(_READ_ONLY)


def _deepcopy_dict(obj, memo) -> dict:
    """copy.deepcopy of a FrozenDict or a Doc: the plain dict, put in `memo` before it is filled
    and filled through it, so a value shared with one of its children stays shared, as it does
    in copy's own copy of a dict."""
    out = memo[id(obj)] = {}
    for k, v in obj.items():
        out[k] = copy.deepcopy(v, memo)
    return out


class FrozenDict(dict):
    """A dict the store gave: it reads as a dict, every write raises TypeError (__init__ again
    too), and copy, pickle, .copy() and fromkeys give a plain one; deepcopy and pickle keep a
    child shared as they keep a plain dict's. _frozen_dict makes one.
    Known limit: an explicit base-class call, dict.__setitem__(value, k, x) or list.append(value,
    x), still writes a FrozenDict or FrozenList; no product code makes one on a store value.
    copy.copy and .copy() copy deep, where a plain dict's copy is shallow, so no copy hands back
    read-only children."""
    __slots__ = ("__weakref__",)    # a Doc's member is held weakly while it is lent (Doc._lent)
    __init__ = __setitem__ = __delitem__ = __ior__ = _read_only
    clear = pop = popitem = setdefault = update = _read_only

    def __copy__(self):
        return _thaw(self)

    __deepcopy__ = _deepcopy_dict

    def __reduce__(self):
        # a plain dict whose items pickle writes through its own memo
        return (dict, (), None, None, iter(self.items()))

    copy = __copy__

    @classmethod
    def fromkeys(cls, iterable, value=None):
        return dict.fromkeys(iterable, value)


class FrozenList(list):
    """A list the store gave: it reads as a list, every write raises TypeError (__init__ again
    too), and copy and pickle give a plain one, keeping a child shared as FrozenDict's do.
    _frozen_list makes one."""
    __slots__ = ("__weakref__",)
    __init__ = __setitem__ = __delitem__ = __iadd__ = __imul__ = _read_only
    append = extend = insert = pop = remove = clear = sort = reverse = _read_only

    def __copy__(self):
        return _thaw(self)

    def __deepcopy__(self, memo):
        out = memo[id(self)] = []
        for x in self:
            out.append(copy.deepcopy(x, memo))
        return out

    def __reduce__(self):
        return (list, (), None, iter(self))

    copy = __copy__


# named as the plain types, so an error that names a value's type ("'list' object has no attribute
# 'get'") reads as the legacy store's; their repr keeps the class names
FrozenDict.__name__, FrozenList.__name__ = "dict", "list"


def _frozen_dict(items) -> FrozenDict:
    """A FrozenDict of `items`, filled by dict's own update, since its __init__ refuses."""
    out = dict.__new__(FrozenDict)
    dict.update(out, items)
    return out


def _frozen_list(items) -> FrozenList:
    """A FrozenList of `items`, and of each list in it, filled by list's own extend."""
    if list in map(type, items):          # only a list that holds lists needs a pass of its own
        items = [_frozen_list(x) if type(x) is list else x for x in items]
    out = list.__new__(FrozenList)
    list.extend(out, items)
    return out


def _frozen_object(obj: dict) -> FrozenDict:
    """json's object_hook: the object read-only, and each list in it (sass_assemble's way)."""
    if list in map(type, obj.values()):
        for key, value in obj.items():
            if type(value) is list:
                obj[key] = _frozen_list(value)
    out = dict.__new__(FrozenDict)       # _frozen_dict, inline: json calls this for every object
    dict.update(out, obj)
    return out


def _loads(raw: bytes):
    """json.loads(raw) with every dict and list read-only."""
    value = json.loads(raw, object_hook=_frozen_object)
    return _frozen_list(value) if type(value) is list else value


# ---- the store -----------------------------------------------------------------------------------

class _Kept:
    """Values kept by key: with a budget, the newest ones up to `budget` bytes (of their JSON) and
    always the newest one; without one, every value. Callers hold _LOCK.

    A fork copies a budgeted cache as another thread left it, perhaps between keeping a value and
    charging it, so a budgeted one is stamped with its process's pid and found empty, its
    accounting too, by the first use in another process. A cache without a budget charges nothing
    and stays, so a schema's members stay the same objects in a forked child."""

    def __init__(self, budget):
        self.budget = budget
        self.items = OrderedDict()   # key -> (value, bytes)
        self.used = 0
        self.pid = os.getpid()

    def _mine(self) -> None:
        """Empty a budgeted cache a parent process filled."""
        if self.budget is not None and self.pid != os.getpid():
            self.items.clear()
            self.used = 0
            self.pid = os.getpid()

    def get(self, key):
        self._mine()
        hit = self.items.get(key)
        if hit is None:
            return _NO
        if self.budget is not None:
            self.items.move_to_end(key)
        return hit[0]

    def put(self, key, value, size: int):
        """Keep `value`, or give the one another thread kept first: one object while it is kept."""
        self._mine()
        hit = self.items.get(key)
        if hit is not None:
            return hit[0]
        self.items[key] = (value, size)
        self.used += size
        while self.budget is not None and self.used > self.budget and len(self.items) > 1:
            _k, (_v, n) = self.items.popitem(last=False)
            self.used -= n
        return value

    def pop(self, key) -> None:
        self._mine()
        hit = self.items.pop(key, None)
        if hit is not None:
            self.used -= hit[1]


class Doc(Mapping):
    """A read-only Mapping over the JSON object at raw[start:end] of a file the library checked,
    keyed as json.loads keys it.

    A member named in `kids` whose value is an object is itself a Doc (made on first use, with
    those keyword arguments); every other value is json.loads of its bytes, read-only. With
    `budget` None each value read is kept, so it is the same object at every read; with a budget,
    the values read last are kept, up to that many bytes of their JSON, and an older one is parsed
    again when it is read once nobody holds it: a value handed out is the same object at every
    read while it is alive anywhere (`_lent`, weak), so `v["b"] is v["b"]` as for a plain dict,
    and a copy keeps a child shared even when the copy's own reads evict it. A known limit: a
    value nested in a member keeps its identity only while that member lives, so one held alone
    across its member's eviction reads again as an equal new object, and a copy of a structure
    holding both shares it no longer (the legacy store never evicts; keeping nested identity
    would cost a pointer on every container or a walk per load). copy and pickle give
    a plain dict (plain(self)). A Doc is no dict, so json.dumps raises TypeError on it: a caller
    writes plain(doc) or dump_json(doc, f).
    """
    __slots__ = ("_raw", "_span", "_keys", "_at", "_spans", "_kids", "_kept", "_lent", "_orders",
                 "_memo", "_shadow", "__weakref__")

    def __init__(self, raw: bytes, span, rows, *, kids=None, budget=None, shadow=_NO):
        if hasattr(self, "_raw"):     # __init__ again on a Doc: read-only as its values are
            _read_only()
        self._raw = raw
        self._span = span
        self._keys = [r[0] for r in rows]
        self._at = {k: i for i, k in enumerate(self._keys)}
        self._spans = array("Q", [x for r in rows for x in r[1:]])
        self._kids = kids or {}
        self._kept = _Kept(budget)
        self._lent = weakref.WeakValueDictionary()  # key -> the value handed out, while it lives
        self._orders = {}             # key -> modifier_order (set_modifier_orders)
        self._memo = {}               # memo(): what callers derive from this document
        self._shadow = shadow         # the json.loads value under the shadow modes
        if shadow is not _NO:
            _differs("keys", self._keys, list(shadow))

    def json_bytes(self, key) -> int:
        """The length of `key`'s value in the file."""
        i = self._at[key]
        return self._spans[2 * i + 1] - self._spans[2 * i]

    def __getitem__(self, key):
        i = self._at[key]
        with _LOCK:
            hit = self._kept.get(key)
            if hit is _NO:
                hit = self._lent.get(key, _NO)
        if hit is not _NO:
            return hit
        s, e = self._spans[2 * i], self._spans[2 * i + 1]
        kid = self._kids.get(key)
        shadow = _NO if self._shadow is _NO else self._shadow[key]
        if kid is not None and self._raw[s:s + 1] == b"{":
            value = Doc(self._raw, (s, e), _members(self._raw, s, e), shadow=shadow, **kid)
        else:
            value = _loads(self._raw[s:e])
            order = self._orders.get(key, _NO)
            if order is not _NO:
                value = _frozen_dict({**value, "modifier_order": _frozen_list(order)})
            if shadow is not _NO:
                _differs("value", value, shadow)
        with _LOCK:
            if isinstance(value, (Doc, FrozenDict, FrozenList)):   # a scalar has no identity to keep
                value = self._lent.setdefault(key, value)       # another thread's, if it lives
            return self._kept.put(key, value, e - s)

    def __iter__(self):
        return iter(self._keys)

    def __reversed__(self):
        return reversed(self._keys)

    def __len__(self) -> int:
        return len(self._keys)

    def __contains__(self, key) -> bool:
        return key in self._at

    def __repr__(self) -> str:
        return f"<viewerstore.Doc of {len(self._keys)} members>"

    __setitem__ = __delitem__ = __ior__ = clear = pop = popitem = setdefault = update = _read_only

    def __copy__(self):
        return plain(self)

    __deepcopy__ = _deepcopy_dict

    def __reduce__(self):
        return (dict, (), None, None, iter(self.items()))

    copy = __copy__

    def dump_json(self, f) -> None:
        """Write json.dump(plain(self), f)'s text (schema_decode's spill)."""
        dump_json(self, f)

    def field(self, name: str, *, or_empty: bool = False) -> list:
        """[self[k].get(name) for k in self], or [(self[k] or {}).get(name) ...] with `or_empty`,
        read by the library without parsing the values; a value that is not an object reads (or
        raises) as that expression does. A refusal is counted and Python answers it."""
        if not self._keys:
            return []
        lib, _why = _lib()
        m = mode()
        key = name.encode("utf-8", "surrogatepass")
        spans = (ctypes.c_uint64 * len(self._spans)).from_buffer(self._spans)
        rc, text = _call(lib, lib.viewerstore_field, self._raw, len(self._raw), spans,
                         len(self._keys), key, len(key))
        if rc != 0:
            STATS.note(m, "field", "shape: " + text)
            return [_get(self[k], name, or_empty) for k in self._keys]
        STATS.note(m, "field", None)
        got = []
        for k, sp in zip(self._keys, json.loads(text)):
            if sp is False:            # not an object: None, or what Python raises on it
                got.append(_get(self[k], name, or_empty))
            else:
                got.append(None if sp is None else _loads(self._raw[sp[0]:sp[1]]))
        if name == "modifier_order":
            for vk, order in self._orders.items():
                got[self._at[vk]] = _frozen_list(order)
        if self._shadow is not _NO:
            _differs("field " + name, got,
                     [_get(v, name, or_empty) for v in self._shadow.values()])
        return got


def _get(v, name: str, or_empty: bool):
    return ((v or {}) if or_empty else v).get(name)


def _members(raw: bytes, start: int, end: int) -> list:
    """[[key, value start, value end], ...] of the object at raw[start:end] of a checked file."""
    lib, _why = _lib()
    rc, text = _call(lib, lib.viewerstore_members, raw, len(raw), start, end, 0)
    if rc != 0:
        raise ValueError(f"libviewerstore cannot read the object at {start}..{end}: {text}")
    return json.loads(text)


def _doc(raw: bytes, python, what: str, kids: dict, fallback: bool):
    """The Doc over the JSON document `raw`, which the library checks whole. A file it refuses (one
    Python could read otherwise) is `python()`, how the caller reads it in Python: its value or
    its error, said on stderr, counted in STATS and raised under shadow-strict; with `fallback`
    False it raises Refused instead, before Python reads it."""
    lib, _why = _lib()
    m = mode()
    rc, text = _call(lib, lib.viewerstore_members, raw, len(raw), 0, len(raw), 1)
    if rc != 0:
        why = f"{what} loads through Python's json: {text}"
        if not fallback:
            raise Refused(why)
        if not m.startswith("shadow"):    # under the shadow modes, STATS.note says it
            print(f"viewerstore: {why}", file=sys.stderr)
        STATS.note(m, "load", why)
        return python()
    STATS.note(m, "load", None)
    shadow = python() if m.startswith("shadow") else _NO
    return Doc(raw, (0, len(raw)), json.loads(text), kids=kids, shadow=shadow)


def load_schema(path: str, *, fallback: bool = True) -> tuple:
    """(schema, sha256 of the file's bytes): a Doc whose variants are read one at a time, or under
    VIEWER_NATIVE_STORE=0 the plain dicts of json.loads (`fallback`: _doc)."""
    with open(path, "rb") as f:
        raw = f.read()
    sha = hashlib.sha256(raw).hexdigest()
    if not native():   # LEGACY
        return json.loads(raw), sha
    return _doc(raw, lambda: json.loads(raw), path, SCHEMA_KIDS, fallback), sha


def open_schema(path):
    """`json.load(open(path))` of a schema file (a str or a path-like), as load_schema holds it:
    never gunzipped, as that reader never gunzips."""
    def python():
        with open(path) as f:
            return json.load(f)
    return _load_file(path, python, SCHEMA_KIDS, gz=False)


def load_json(path, python, kids: dict, *, fallback: bool = True):
    """The JSON file at `path` (a str or a path-like) as a Doc whose `kids` members are Docs too,
    gunzipped when its name ends in .gz, as isa_atlas_forms.read_json chooses, the reader each
    caller replaced. `python()` is how the caller reads the file in Python: it answers under
    VIEWER_NATIVE_STORE=0, for a file the library refuses (`fallback`: _doc) and for one this
    cannot read or gunzip, with its value or its error."""
    return _load_file(path, python, kids, gz=os.fspath(path).endswith(".gz"), fallback=fallback)


def _load_file(path, python, kids: dict, *, gz: bool, fallback: bool = True):
    """The Doc of the JSON file at `path`, gunzipped when `gz`. A file whose bytes break that rule
    (a gzip one read plain, or a plain one read as gzip) is `python()`, so it gives the error of
    the caller's own reader."""
    path = os.fspath(path)
    if not native():   # LEGACY
        return python()
    try:
        with open(path, "rb") as f:
            raw = f.read()
        raw = gzip.decompress(raw) if gz else raw
    except Exception:
        return python()
    if not gz and raw[:2] == b"\x1f\x8b":
        return python()
    return _doc(raw, python, path, kids, fallback)


def is_native(obj) -> bool:
    """Whether `obj` is a Doc (a native schema, its variants or a native JSON file)."""
    return isinstance(obj, Doc)


def plain(obj):
    """A plain deep copy of `obj`: every Doc, FrozenDict and FrozenList becomes a dict or list."""
    return copy.deepcopy(obj)


def dump_json(obj, f) -> None:
    """Write json.dump(plain(obj), f)'s text, one member of a Doc at a time."""
    if not isinstance(obj, Doc):
        json.dump(obj, f)
        return
    f.write("{")
    for i, k in enumerate(obj):
        f.write(", " if i else "")
        f.write(json.dumps(k) + ": ")
        dump_json(obj[k], f)
    f.write("}")


def field_items(variants, name: str, *, or_empty: bool = False):
    """(vk, v.get(name)) for each variant, or (vk, (v or {}).get(name)) with `or_empty`; a Doc's
    are read by the library without parsing the variants."""
    if isinstance(variants, Doc):
        return zip(variants._keys, variants.field(name, or_empty=or_empty))
    if or_empty:
        return ((vk, (v or {}).get(name)) for vk, v in variants.items())
    return ((vk, v.get(name)) for vk, v in variants.items())


def set_modifier_orders(variants, orders: dict) -> None:
    """variants[vk]["modifier_order"] = list(order) for each (vk, order) of `orders`
    (decode.pin_modifier_order, as a schema loads). A Doc keeps them beside its bytes and gives
    each variant a copy as it is read (its native scans read no modifier_order)."""
    if not isinstance(variants, Doc):
        for vk, order in orders.items():
            variants[vk]["modifier_order"] = list(order)
        return
    with _LOCK:
        variants._orders.update(orders)
        for vk in orders:
            variants._kept.pop(vk)
            variants._lent.pop(vk, None)
    if variants._shadow is not _NO:
        set_modifier_orders(variants._shadow, orders)


def memo(doc, name, fn):
    """fn(), computed once per Doc and `name` (any hashable), since a Doc cannot change; for a plain
    dict, which can, every time."""
    if not isinstance(doc, Doc):
        return fn()
    with _LOCK:
        hit = doc._memo.get(name, _NO)
    if hit is not _NO:
        return hit
    got = fn()
    with _LOCK:
        return doc._memo.setdefault(name, got)


#: what reading malformed JSON-shaped data raises: the opcode prefilter gives way to the caller's
#: ordered walk on these, which raises the legacy store's error; any other error (a failed
#: shadow-strict comparison, a missing or stale library) is the caller's
_MALFORMED = (AttributeError, TypeError, KeyError, IndexError, ValueError, OverflowError)
#: the bits of an instruction word (ic) on every arch the viewer serves
_WORD_BITS = 128


def _opcode_index(variants) -> tuple:
    """(keys, {(start, len): {value: [file index, ...]}}, [file index, ...] of the variants every
    word reaches): which variants variant_resolve's opcode check may pass for a word. A variant
    without an opcode or its value never passes; one whose start, len and value are not plain
    non-negative ints, or whose window passes the word's _WORD_BITS, may pass or raise for any
    word, so every word reaches it, and the ordered walk reads it as the legacy store does (no
    mask is built here for a window that wide). A variant whose
    opcode cannot be read at all (one that is not an object) raises (opcode_candidates)."""
    keys, windows, always = [], {}, []
    for i, (vk, op) in enumerate(field_items(variants, "opcode")):
        keys.append(vk)
        if not op:
            continue
        if not isinstance(op, dict):
            always.append(i)
            continue
        if "value" not in op:
            continue
        start, length, value = op.get("start", 0), op.get("len", 0), op["value"]
        if (all(type(x) is int for x in (start, length, value)) and start >= 0 and length >= 0
                and start + length <= _WORD_BITS):
            windows.setdefault((start, length), {}).setdefault(value, []).append(i)
        else:
            always.append(i)
    return keys, windows, always


def opcode_candidates(variants, ic: int) -> list:
    """[(file index, vk)] of the variants whose opcode window may hold its value in `ic`, in file
    order, read without parsing a Doc's variants (the index is kept per Doc once it is built).
    When malformed data stops the index or its windows (_MALFORMED), every variant: the caller's
    walk then reads them all in file order, as it reads a legacy schema, so it raises the error
    the legacy store's walk raises; a later call builds the index again."""
    try:
        keys, windows, always = memo(variants, "opcode_index", lambda: _opcode_index(variants))
        hits = list(always)
        for (start, length), by_value in windows.items():
            hits.extend(by_value.get((ic >> start) & ((1 << length) - 1), ()))
    except _MALFORMED:
        return list(enumerate(variants))
    return [(i, keys[i]) for i in sorted(hits)]


def subset(schema, vks, *, keep=()) -> dict:
    """A plain dict of `schema`'s `keep` members and its variants `vks` (in the given order): what
    variant_resolve's scans read of a schema, for a word all other variants miss."""
    out = {k: schema[k] for k in keep if k in schema}
    if "variants" in schema:
        variants = schema["variants"]
        out["variants"] = ({vk: variants[vk] for vk in vks} if isinstance(variants, Mapping)
                           else variants)
    return out


class Table:
    """A modifier group's `values` object that slim left in the file: where it is and how many
    values it has, not the values. `scan` asks the library what the Encoding lab reads of it, and
    `plain` parses it whole, as a variant read from the Doc holds it. It is no Mapping, so code
    that was not written for it fails loudly instead of reading a table as empty."""
    __slots__ = ("_raw", "_span", "_len")

    def __init__(self, raw: bytes, start: int, end: int, n: int):
        self._raw, self._span, self._len = raw, (start, end), n

    def __len__(self) -> int:
        return self._len

    def __repr__(self) -> str:
        return f"<viewerstore.Table of {self._len} values>"

    def plain(self) -> FrozenDict:
        """The table as json.loads reads it, read-only: {raw text: name}."""
        return _loads(self._raw[self._span[0]:self._span[1]])

    def scan(self, **ask) -> "dict | None":
        """The library's reading of the table for `ask` (src/lib.rs table_json documents both), or
        None when it refuses the table or the request, which is counted, and the caller then reads
        `plain()` itself."""
        lib, why = _lib()
        m = mode()
        if why is None:
            text = json.dumps(ask).encode("utf-8", "surrogatepass")
            rc, got = _call(lib, lib.viewerstore_table, self._raw, len(self._raw), *self._span,
                            text, len(text))
            if rc == 0:
                STATS.note(m, "table", None)
                return json.loads(got)
            why = "shape: " + got
        STATS.note(m, "table", why)
        return None


def slim(variants, vk):
    """variants[vk] as the Encoding lab's index reads it: for a Doc, the variant parsed without
    its large value tables, each a Table in its place (a modifier group's `values` of TABLE_MIN
    members or more, each a string under a key that is its int's own text), and not kept by the
    Doc; for plain variants, and for a variant the library refuses, variants[vk] itself.
    modcombo.carriers reads a Table where it meets one (TableCarrier)."""
    if not isinstance(variants, Doc):
        return variants[vk]
    i = variants._at[vk]
    raw, s, e = variants._raw, variants._spans[2 * i], variants._spans[2 * i + 1]
    lib, why = _lib()
    m = mode()
    if why is None:
        rc, text = _call(lib, lib.viewerstore_slim, raw, len(raw), s, e, max(TABLE_MIN, 2))
        if rc == 0:
            STATS.note(m, "slim", None)

            def hook(obj: dict):
                if len(obj) == 1 and TABLE_KEY in obj:
                    return Table(raw, *obj[TABLE_KEY])
                return _frozen_object(obj)
            value = json.loads(text, object_hook=hook)
            order = variants._orders.get(vk, _NO)
            if order is not _NO:
                value = _frozen_dict({**value, "modifier_order": _frozen_list(order)})
            shadowed("slim " + vk, lambda: _tables_read(value), lambda: variants[vk])
            return value
        why = "shape: " + text
    STATS.note(m, "slim", why)
    return variants[vk]


def _tables_read(x):
    """A slim variant with each Table read whole, so it compares with the variant itself."""
    if isinstance(x, Table):
        return x.plain()
    if isinstance(x, dict):
        return {k: _tables_read(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_tables_read(v) for v in x]
    return x


def shadowed(site: str, native_value, python_value) -> None:
    """Under the shadow modes, compares native_value() with python_value(), Python's reading of
    the same thing (_differs): how a caller outside this module holds what it made of a Table's
    scan to the plain table."""
    if mode().startswith("shadow"):
        _differs(site, native_value(), python_value())


# ---- the scans the library answers -------------------------------------------------------------

def grp_bits(g) -> list:
    """[start, len] windows of a modifier group (`bits` or start/len)."""
    b = g.get("bits")
    if isinstance(b, list) and b:
        return [[int(w[0]), int(w[1])] for w in b
                if isinstance(w, (list, tuple)) and len(w) >= 2]
    s, ln = g.get("start"), g.get("len")
    if s is not None and ln is not None:
        return [[int(s), int(ln)]]
    return []


def isa_search_py(variants, q: str) -> dict:
    """/api/isa_search over `variants` for the stripped query `q` (at least 2 characters): a
    substring search over the mnemonics and modifier tokens, grouped per mnemonic."""
    ql = q.lower()
    agg: dict[str, dict] = {}
    for vk, v in variants.items():
        base = v.get("base_name") or ""
        if not base:
            continue
        name_hit = ql in base.lower()
        grp_hits = []
        for g in (v.get("modifier_groups") or []):
            role = g.get("role") or ""
            gid = g.get("id")
            gid_s = gid if isinstance(gid, str) else ("" if gid is None else str(gid))
            role_hit = (ql in role.lower()) or (bool(gid_s) and ql in gid_s.lower())
            mvals = []
            vals = g.get("values")
            if isinstance(vals, dict):
                for val in vals.values():
                    if isinstance(val, str) and ql in val.lower():
                        mvals.append(val)
            if mvals or role_hit:
                grp_hits.append((role, gid_s, mvals, role_hit, grp_bits(g)))
        if not (name_hit or grp_hits):
            continue
        a = agg.get(base)
        if a is None:
            a = {"name_match": False, "variant_count": 0,
                 "tokens": set(), "groups": {}}
            agg[base] = a
        a["variant_count"] += 1
        if name_hit:
            a["name_match"] = True
        ik = v.get("ins_key") or vk
        for (role, gid_s, mvals, role_hit, gbits) in grp_hits:
            key = (role, gid_s)
            ge = a["groups"].get(key)
            if ge is None:
                ge = {"role": role, "group_id": gid_s, "values": set(),
                      "n_variants": 0, "role_match": False,
                      "ins_keys": [], "_ik_seen": set(), "bits": set()}
                a["groups"][key] = ge
            ge["n_variants"] += 1
            for w in gbits:
                ge["bits"].add(tuple(w))  # Bit windows where it lives.
            if ik not in ge["_ik_seen"]:  # One entry per ins_key, keeping a representative key for navigation.
                ge["_ik_seen"].add(ik)
                ge["ins_keys"].append({"ik": ik, "vk": vk})
            if role_hit:
                ge["role_match"] = True
                if role:
                    a["tokens"].add(role)
            for val in mvals:
                ge["values"].add(val)
                for seg in val.replace(":", ".").split("."):
                    if ql in seg.lower():
                        a["tokens"].add(seg)
    MAX_GROUPS, MAX_VALS = 500, 80
    out = []
    for base, a in agg.items():
        gout = []
        for ge in a["groups"].values():
            gvals = sorted(ge["values"])
            gout.append({
                "role": ge["role"], "group_id": ge["group_id"],
                "values": gvals[:MAX_VALS], "values_total": len(gvals),
                "n_variants": ge["n_variants"], "role_match": ge["role_match"],
                "ins_keys": ge["ins_keys"][:24], "ins_keys_total": len(ge["ins_keys"]),
                "bits": sorted([list(w) for w in ge["bits"]])[:16],
            })
        gout.sort(key=lambda x: (-x["n_variants"], x["role"], x["group_id"]))
        out.append({
            "mnemonic": base, "name_match": a["name_match"],
            "variant_count": a["variant_count"],
            "tokens": sorted(a["tokens"])[:16],
            "modifier_groups": gout,
        })
    out.sort(key=lambda g: (not g["name_match"], -len(g["tokens"]), g["mnemonic"]))
    return {
        "ok": True, "query": q,
        "total_mnemonics": len(out),
        "total_variants": sum(g["variant_count"] for g in out),
        "truncated": len(out) > MAX_GROUPS,
        "groups": out[:MAX_GROUPS],
    }


def isa_search(variants, q: str) -> dict:
    """isa_search_py's answer, from the library when `variants` is a Doc."""
    if not isinstance(variants, Doc):
        return isa_search_py(variants, q)
    lib, why = _lib()
    m = mode()
    if why is None:
        qb = q.encode("utf-8", "surrogatepass")
        rc, text = _call(lib, lib.viewerstore_isa_search, variants._raw, len(variants._raw),
                         *variants._span, qb, len(qb))
        if rc == 0:
            STATS.note(m, "isa_search", None)
            got = _search_answer(q, json.loads(text))
            if m.startswith("shadow"):
                ref = variants._shadow if variants._shadow is not _NO else variants
                _differs("isa_search " + repr(q), got, isa_search_py(ref, q))
            return got
        why = "shape: " + text
    STATS.note(m, "isa_search", why)
    return isa_search_py(variants, q)


def _search_answer(q: str, rows: list) -> dict:
    """isa_search_py's answer from the library's rows (sorted, not yet truncated)."""
    out = [{"mnemonic": mn, "name_match": name_match, "variant_count": count, "tokens": tokens,
            "modifier_groups": [
                {"role": role, "group_id": gid, "values": values, "values_total": values_total,
                 "n_variants": n_variants, "role_match": role_match,
                 "ins_keys": [{"ik": ik, "vk": vk} for ik, vk in ins_keys],
                 "ins_keys_total": ins_keys_total, "bits": bits}
                for (role, gid, values, values_total, n_variants, role_match, ins_keys,
                     ins_keys_total, bits) in groups]}
           for mn, name_match, count, tokens, groups in rows]
    return {"ok": True, "query": q, "total_mnemonics": len(out),
            "total_variants": sum(g["variant_count"] for g in out),
            "truncated": len(out) > 500, "groups": out[:500]}


if __name__ == "__main__":
    # --stamp prints the sha the crate's REF_SHA must hold; --write writes it. The module is
    # stamped as imported, the way the library is checked, not as this __main__ copy.
    import viewerstore
    sha = viewerstore.LIB.ref_sha()
    if sha is None:
        raise SystemExit("viewerstore: a ported function is not its module's own; cannot stamp")
    if "--write" in sys.argv:
        (CRATE / "REF_SHA").write_text(sha + "\n")
    print(sha)
