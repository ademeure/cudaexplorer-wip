"""Stdlib-only loader for the reference kernels' CUDA sources (``kernels/<tier>/<name>.cu``) and
static plan tables (``plans/<tier>.json``).

Kept separate from ``registry.py`` and its sibling registry modules so those modules never touch
``__file__`` at top level (AST publication tests ``exec`` registry sources without ``__file__``) and
so export contexts with poisoned ``torch``/``numpy`` stay pure stdlib.

Text contract: every asset file ends with one newline that is not part of the kernel, which
load_kernel drops, so an editor that adds a final newline changes nothing. Files are read in
universal-newline mode, the way Python read the string literals these files came from, so a CRLF
checkout gives the same text (the folder's .gitattributes also keeps them LF).

Nothing goes stale after an edit: load_kernel reads its file on every call, and a plan table is
parsed again whenever its file's text changed, so ``importlib.reload`` of a registry module sees
an edited asset. ``watch_files`` lists every asset read so far, and ``kbox iterate`` follows the
``watch_files`` of the modules a test file imports.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

_DIR = Path(__file__).resolve().parent
_KERNELS_DIR = _DIR / "kernels"
_PLANS_DIR = _DIR / "plans"

#: every asset file read so far, as absolute paths in the order first read
watch_files: list[str] = []
_watched: set[str] = set()                       # watch_files' names, so that a read costs no scan of the list
_watched_from: list[str] = []                    # watch_files as it was when _watched was last made to match it
_plan_tables: dict[str, tuple[str, dict]] = {}   # {tier: (file text, parsed table)}


def _read(path: Path) -> str:
    global _watched, _watched_from
    name = str(path)
    # A caller or a test may empty, replace or edit the list. The copy tells, whatever the edit was: comparing two
    # lists of the same strings is a walk of pointers, far cheaper than looking for the name in the list.
    try:
        if _watched_from != watch_files:
            _watched = set(watch_files)
            _watched_from = list(watch_files)
        known = name in _watched
    except TypeError:                # the list holds something that cannot be hashed: look through it instead
        _watched, _watched_from = set(), []
        known = name in watch_files
    if not known:
        _watched.add(name)
        _watched_from.append(name)
        watch_files.append(name)
    return path.read_text(encoding="utf-8")


def load_kernel(tier: str, name: str) -> str:
    """The CUDA source in ``kernels/<tier>/<name>.cu``, without the file's final newline."""
    text = _read(_KERNELS_DIR / tier / f"{name}.cu")
    return text[:-1] if text.endswith("\n") else text


class PlanTable:
    """Parsed snapshot of ``plans/<tier>.json`` for multi-entry lookup from one file read."""

    def __init__(self, tier: str, path: Path, table: dict) -> None:
        self._tier = tier
        self._path = path
        self._table = table

    def _entry(self, name: str):
        if name not in self._table:
            raise KeyError(f"no plan {name!r} for tier {self._tier!r} in {self._path}")
        return self._table[name]

    def plan(self, name: str) -> dict:
        """A fresh deep copy of plan ``name``."""
        return copy.deepcopy(self._entry(name))

    def shapes(self, name: str) -> dict[str, list[tuple[int, ...]]]:
        """A fresh copy of shape table ``name``, each shape a tuple."""
        return {
            key: [tuple(shape) for shape in shapes]
            for key, shapes in self._entry(name).items()
        }


def load_plan_table(tier: str) -> PlanTable:
    """Read ``plans/<tier>.json`` once and return a ``PlanTable`` lookup wrapper."""
    path = _PLANS_DIR / f"{tier}.json"
    text = _read(path)
    cached = _plan_tables.get(tier)
    if cached is None or cached[0] != text:
        cached = _plan_tables[tier] = (text, json.loads(text))
    return PlanTable(tier, path, cached[1])


def load_plan(tier: str, name: str) -> dict:
    """A fresh deep copy of plan ``name`` in ``plans/<tier>.json``."""
    return load_plan_table(tier).plan(name)


def load_shapes(tier: str, name: str) -> dict[str, list[tuple[int, ...]]]:
    """A fresh copy of shape table ``name`` in ``plans/<tier>.json``, each shape a tuple."""
    return load_plan_table(tier).shapes(name)
