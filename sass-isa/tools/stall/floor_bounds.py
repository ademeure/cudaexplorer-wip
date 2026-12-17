"""Live cycle maxima for numeric floor maps loaded from scheduler artifacts."""
import math
import weakref
from collections.abc import MutableMapping


_MISSING = object()
_STATE_OBSERVERS = object()


def _first(value):
    if isinstance(value, (tuple, list)):
        value = value[0] if value else None
    return value if type(value) in (int, float) and math.isfinite(value) else None


def _immutable(value):
    return type(value) in (int, float) or (type(value) is tuple and _first(value) is not None)


class FloorTable(MutableMapping):
    """Keep a maximum while observing normal mapping writes, including missing keys.

    Tuple rows have an immutable floor in their first item. A list row may
    change in place, so a map containing one always computes a fresh maximum.
    """
    def __init__(self, *args, **kwargs):
        previous = getattr(self, 'revision', -1)
        self._changed()
        self._immutable = False
        if not hasattr(self, '_data'):
            self._data = {}
        self._data.update(*args, **kwargs)
        self._maximum = _MISSING
        self._immutable = all(_immutable(v) for v in self.values())
        self.revision = previous + 1
        self._notify_parents()

    def _changed(self):
        self._maximum = _MISSING
        self.revision = getattr(self, 'revision', 0) + 1
        self._notify_parents()

    def _notify_parents(self):
        if not getattr(self, '_parents', None):
            return
        parents = [parent for ref in getattr(self, '_parents', ())
                   if (parent := ref()) is not None]
        self._parents = [weakref.ref(parent) for parent in parents]
        for parent in parents:
            parent._changed()

    def _add_parent(self, parent):
        parents = [ref for ref in getattr(self, '_parents', ()) if ref() is not None]
        if not any(ref() is parent for ref in parents):
            parents.append(weakref.ref(parent))
        self._parents = parents

    def __setitem__(self, key, value):
        self._data[key] = value
        self._immutable = (getattr(self, '_immutable', True)
                           and _immutable(value))
        self._changed()

    def __delitem__(self, key):
        del self._data[key]
        self._changed()

    def update(self, *args, **kwargs):
        self._immutable = False
        self._changed()
        self._data.update(*args, **kwargs)

    def clear(self):
        self._data.clear()
        self._immutable = True
        self._changed()

    def pop(self, *args):
        self._changed()
        return self._data.pop(*args)

    def popitem(self):
        self._changed()
        return self._data.popitem()

    def __getitem__(self, key):
        return self._data[key]

    def __iter__(self):
        return iter(self._data)

    def __len__(self):
        return len(self._data)

    def get(self, key, default=None):
        return self._data.get(key, default)

    def values(self):
        return self._data.values()

    def items(self):
        return self._data.items()

    def keys(self):
        return self._data.keys()

    def copy(self):
        return type(self)(self._data)

    def setdefault(self, key, default=None):
        if key not in self:
            self[key] = default
        return self[key]

    def __ior__(self, other):
        self.update(other)
        return self

    def maximum(self):
        if self._maximum is _MISSING:
            value = _maximum(self)
            if self._immutable:
                self._maximum = value
            return value
        return self._maximum

    def _version(self):
        """An identity and revision without keeping this mapping alive."""
        previous = getattr(self, '_version_key', None)
        if previous is None:
            previous = self._version_key = (object(), self.revision)
        elif previous[1] != self.revision:
            previous = self._version_key = (previous[0], self.revision)
        return previous

    def __reduce_ex__(self, protocol):
        # Reconstruct through __init__, so a process-local sentinel or an old
        # cached maximum never becomes part of a persisted fast-load entry.
        return type(self), (dict(self),)


def _maximum(table):
    value = 0
    for item in table.values():
        floor = _first(item)
        if floor is None:
            return None
        value = max(value, floor)
    return value


def maximum(table):
    """A numeric map's current maximum, or None for a shape without a finite bound."""
    if type(table) is FloorTable:
        return table.maximum()
    return _maximum(table) if type(table) is dict else None


class FloorGroup(FloorTable):
    """A revisioned map of numeric maps, including in-place child writes.

    Position figures have thousands of child maps. Each child weakly notifies
    its group, so checking the group's version does not scan those maps.
    """
    def __init__(self, *args, **kwargs):
        try:
            super().__init__(*args, **kwargs)
        finally:
            self._changed()

    def _changed(self):
        children = getattr(self, '_data', {}).values()
        self._tracked = all(type(child) is FloorTable and child._immutable
                            for child in children)
        for child in children:
            if type(child) is FloorTable:
                child._add_parent(self)
        super()._changed()

    def update(self, *args, **kwargs):
        try:
            super().update(*args, **kwargs)
        finally:
            self._changed()

    def __reduce_ex__(self, protocol):
        return type(self), (dict(self),)


def track_floors(value):
    """Wrap leaves of a floor artifact before the loader exposes its parsed value.

    Constructor-supplied maps stay untouched. Shared leaves of an artifact
    stay shared, so every alias observes a write and its new maximum.
    """
    def classes(tab):
        return type(tab) is dict and all(type(tab.get(k)) in (dict, FloorTable)
                                            for k in ('raw', 'war', 'waw'))
    if not isinstance(value, dict) or not (classes(value) or classes(value.get('floors'))):
        return value
    seen = {}
    position_maps = set()
    def positions(document):
        figures = document.get('figures')
        if type(figures) is dict and type(figures.get('raw_pos')) is dict:
            position_maps.add(id(figures['raw_pos']))
        base = document.get('base')
        if type(base) is dict and type(base.get('strict')) is dict:
            positions(base['strict'])
    def wrap(table):
        if type(table) is not dict:
            return table
        if id(table) in seen:
            return seen[id(table)]
        if id(table) in position_maps:
            result = seen[id(table)] = FloorGroup()
            result.__init__({key: wrap(child) for key, child in table.items()})
            return result
        if all(_first(v) is not None for v in table.values()):
            result = seen[id(table)] = FloorTable(table)
            return result
        seen[id(table)] = table
        for key, child in list(table.items()):
            table[key] = wrap(child)
        return table
    try:
        positions(value)
        return wrap(value)
    finally:
        # Recursive local functions otherwise keep their cells and the entire
        # alias map alive until cyclic collection, after the artifact is gone.
        del positions, wrap


class _State(tuple):
    def __new__(cls, values):
        value = super().__new__(cls, values)
        value._hash = tuple.__hash__(value)
        return value

    def __hash__(self):
        return self._hash

    def __reduce_ex__(self, protocol):
        return type(self), (tuple(self),)


class _StateObserver:
    def __init__(self, owner):
        self.owner = owner
        self.attributes = []
        self.maps = []
        self.dirty = False
        self.value = None

    def attribute(self, owner, name, default=_MISSING):
        value = getattr(owner, name) if default is _MISSING else getattr(owner, name, default)
        self.attributes.append((owner, name, default, value))
        return value

    def mapping(self, owner):
        self.maps.append((owner, tuple(owner.items())))

    def watch(self, owner):
        owner._add_parent(self)

    def _changed(self):
        self.dirty = True

    def current(self):
        return (not self.dirty
                and all(getattr(owner, name, default) is value
                        for owner, name, default, value in self.attributes)
                and all(len(owner) == len(items)
                        and all(owner.get(key, _MISSING) is value for key, value in items)
                        for owner, items in self.maps))


def state(chain):
    """Reuse observed map state only inside the scheduler's existing code-fixed scope.

    Numeric writes notify the observer. Root and child-map replacements are
    checked by identity on every hit. Nothing survives the outer scope.
    """
    import barrier_flow
    memo = barrier_flow.MEMO.get()
    if memo is None:
        return _state(chain)
    # Keep this one container recent while ordinary kept analyses evict old
    # entries. Its observers have the same outer-scope lifetime as those analyses.
    observers = memo.pop(_STATE_OBSERVERS, None)
    if observers is None:
        observers = {}
        if len(memo) >= barrier_flow._MEMO_MAX:
            memo.pop(next(iter(memo)))
    memo[_STATE_OBSERVERS] = observers
    hit = observers.get(id(chain))
    if hit is not None and hit.owner is chain and hit.current():
        return hit.value
    observer = _StateObserver(chain)
    value = _state(chain, observer=observer)
    if value is not None and observer.current():
        if len(observers) >= 64:
            observers.pop(next(iter(observers)))
        observer.value = value
        observers[id(chain)] = observer
    else:
        observers.pop(id(chain), None)
    return value


def watched(chain, skip=()):
    """``(state, observer)``: the chain's state as ``state`` gives it but without the slots ``skip``
    names, and an observer whose ``dirty`` turns True at any later write to a floor table that state
    read (floor_memo's key, which holds the reference overlay by itself). ``(None, None)`` when the
    chain holds an untracked map."""
    observer = _StateObserver(chain)
    value = _state(chain, observer=observer, skip=frozenset(skip))
    return (None, None) if value is None else (value, observer)


def _state(chain, seen=None, observer=None, skip=frozenset()):
    """Capture the current versions, and optionally observe exactly those inputs."""
    def attribute(owner, name, default=_MISSING):
        if observer is not None:
            return observer.attribute(owner, name, default)
        return getattr(owner, name) if default is _MISSING else getattr(owner, name, default)

    def leaf(table):
        if table is None:
            return None
        if type(table) is not FloorTable or not table._immutable:
            raise ValueError('untracked floor map')
        if observer is not None:
            observer.watch(table)
        return table._version()
    try:
        seen = set() if seen is None else seen
        if id(chain) in seen:
            return None
        seen.add(id(chain))
        values = []
        for name in ('full', 'strict', 'rootmax', 'classmax', 'classcap',
                     'classcap_full', 'classcap_ceil', 'classcap_full_ceil',
                     'calib', 'reference', 'role_floors', 'filled'):
            if name in skip:
                values.append(None)
                continue
            root = attribute(chain, name, None)
            if root is None:
                values.append(None)
            elif type(root) is dict and set(root) <= {'raw', 'war', 'waw'}:
                if observer is not None:
                    observer.mapping(root)
                values.append(tuple((key, leaf(root[key])) for key in sorted(root)))
            else:
                return None
        values.extend(leaf(attribute(chain, name)) for name in ('prod_lat', 'prod_lat_root'))
        values.append(leaf(attribute(chain, 'dep_class', None)))
        values.append(leaf(attribute(chain, 'war_role_falls', None)))
        role_def = attribute(chain, 'war_role_falls_def', None)
        if role_def is not None and type(role_def) is not str:
            return None
        values.append(role_def)
        figures = attribute(chain, 'figures', None)
        if figures is None:
            values.append(None)
        elif type(figures) is dict and set(figures) == {'raw', 'raw_pos', 'war', 'waw'}:
            if observer is not None:
                observer.mapping(figures)
            values.append(tuple((name, leaf(figures[name])) for name in ('raw', 'war', 'waw')))
            positions = figures['raw_pos']
            if type(positions) is not FloorGroup or not positions._tracked:
                return None
            if observer is not None:
                observer.watch(positions)
            values.append(positions._version())
        else:
            return None
        base = attribute(chain, 'base', None)
        base_state = None if base is None else _state(base, seen, observer, skip)
        if base is not None and base_state is None:
            return None
        values.append(base_state)
        return _State(values)
    except ValueError:
        return None
