"""Admit the stock source readers of retained junction metadata."""
import os
import sys
import types
from pathlib import Path

import contract_guard as G
import hardware_timing as H
import input_identity as I
import stall_laws as L
import verify_schedule as V

_RESOLVER = L._timing_resolve()
_CONTRACT = V.timing_module('contract')
_CODES = {}
_BINDINGS = {}
_TIMING_CLASS = H.HardwareTiming


def _codes(code):
    out = {code.co_qualname: code}
    for value in code.co_consts:
        if type(value) is types.CodeType:
            out.update(_codes(value))
    return out


def _immutable(value):
    return (type(value) in (str, int, float, bool, bytes, type(None))
            or type(value) in (tuple, frozenset) and all(_immutable(v) for v in value))


def _stock(function, seen, owner=None, name=None):
    if type(function) is not types.FunctionType or function.__closure__ is not None:
        return False
    module = sys.modules.get(function.__module__)
    if module is None or function.__globals__ is not vars(module):
        return False
    if (owner is not None and (function.__name__ != name
            or isinstance(owner, types.ModuleType) and module is not owner
            or isinstance(owner, type) and owner.__module__ != function.__module__)):
        return False
    path = Path(function.__code__.co_filename)
    try:
        if str(path) not in _CODES:
            _CODES[str(path)] = _codes(compile(path.read_text(), str(path), 'exec'))
        if _CODES[str(path)].get(function.__code__.co_qualname) != function.__code__:
            return False
    except (OSError, SyntaxError):
        return False
    defaults = function.__defaults__
    if not _immutable(defaults):
        return False
    keywords = tuple(sorted(function.__kwdefaults__.items())) if function.__kwdefaults__ else ()
    if not _immutable(keywords):
        return False
    _BINDINGS[(module if owner is None else owner, function.__name__ if name is None else name)] = (
        function, function.__code__, defaults, keywords)
    if function in seen:
        return True
    seen.add(function)
    return all(_stock(child, seen) for name in function.__code__.co_names
               if type(child := function.__globals__.get(name)) is types.FunctionType
               and child.__globals__ is function.__globals__)


_STOCK = all(_stock(getattr(owner, name), set(), owner, name) for owner, name in (
    (H, 'law_floors'), (H, 'inputs_id'), (L, '_timing_resolve'),
    (_RESOLVER, 'describe_inputs'), (_RESOLVER, 'law'), (_RESOLVER, 'law_digest'),
    (_RESOLVER, '_identity'), (I, 'key'), (G, '_pressed_state'),
    (V, 'positions_path'), (V, 'timing_module'),
    (_RESOLVER, 'producer_form'), (_RESOLVER, 'consumer_form'),
    (_CONTRACT, 'pressed_rule'), (_CONTRACT, 'clean_rule')))
_STOCK = (_STOCK and _TIMING_CLASS.__module__ == H.__name__
          and _TIMING_CLASS.__qualname__ == 'HardwareTiming')
_STOCK = _STOCK and all(_stock(getattr(_TIMING_CLASS, name), set(), _TIMING_CLASS, name)
                        for name in ('__init__', 'describe', '_kept', '_keep'))
_CODES.clear()


def key(arch):
    """A complete source recipe; actual files and absences come from the read receipt."""
    if not _STOCK or L._timing_resolve() is not _RESOLVER or H.HardwareTiming is not _TIMING_CLASS:
        return None
    if any(getattr(owner, name, None) is not f or f.__code__ is not code or f.__defaults__ is not defaults
           or (tuple(sorted(f.__kwdefaults__.items())) if f.__kwdefaults__ else ()) != keywords
           for (owner, name), (f, code, defaults, keywords) in _BINDINGS.items()):
        return None
    r, c = _RESOLVER, _CONTRACT
    if (not all(type(p) is str and os.path.isabs(p) for p in (r.HERE, r.LAW_PATH, V.TIMING_DIR, c.HERE))
            or type(c.PRESSED_RULE) is not bool or type(c.CLEAN_WINDOWS) is not bool
            or type(r.MMA_ROOTS) is not frozenset or c.pressed_rule()):
        return None
    recipe = (r.HERE, r.LAW_PATH, r.SCHEMA, r.IDENTICAL_SCHEMA, r.MMA_ROOTS,
              r.UNITS, r.NO_PIPE_UNITS, r.FIXED_UNITS, r.PRED_ROOTS, r.UPRED_ROOTS,
              r.NO_DEST_ROOTS, r.HARMLESS_MODS, r.MEASURED,
              V.TIMING_DIR, c.HERE, c.PRESSED_RULE, c.CLEAN_WINDOWS,
              H.LAW_FLOOR_PROFILE, H.canonical_arch(arch, alias=True))
    try:
        hash(recipe)
    except TypeError:
        return None
    return recipe
