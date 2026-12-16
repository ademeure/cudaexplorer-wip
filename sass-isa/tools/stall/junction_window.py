"""The source rows whose dependency floors can charge a focused junction."""
import heapq
from collections import defaultdict
from dataclasses import dataclass

import analyze_deps as A
import barrier_flow as BF
import floor_bounds as FB
import floor_source_shape as shape
import hardware_timing as H
import silicon_rules as SR
import stall_laws as L
import stall_paths
from dependency_bound import bound_state, dependency_bound
from query_reads import tracked
from rsi_core import identity, serve_mode

_SOURCES = {}
_PREFLIGHT = {}


def _source(key, compute):
    kept = serve_mode.memo('junction_window.sources', _SOURCES)
    if kept is not None and key in kept:
        return kept[key]
    value = compute()
    if value and kept is not None:
        if len(kept) >= 32:
            kept.clear()
        kept[key] = value
    return value


@tracked
def floor_state(chain):
    return FB.state(chain)


def _table_shapes(chain):
    for name in ('full', 'strict', 'rootmax', 'classmax', 'classcap',
                 'classcap_full', 'classcap_ceil', 'classcap_full_ceil', 'calib', 'reference', 'filled'):
        root = getattr(chain, name, None)
        if root is None:
            continue
        for table in root.values():
            for value in table.values():
                if name in ('strict', 'filled'):
                    if type(value) is not tuple or not value:
                        return False
                    value = value[0]
                if FB._first(value) is None or type(value) not in (int, float):
                    return False
    base = getattr(chain, 'base', None)
    return base is None or _table_shapes(base)


def _readable_key(arch, texts, metas, fsigs, law):
    """The descriptions and WAW inputs whose readability the preflight checks."""
    producers, consumers = (defaultdict(set) for _ in range(2))
    for text, meta, fs in zip(texts, metas, fsigs):
        for reg in meta[1]:
            if law is not None:
                producers[reg].add(law.describe(text, reg, 'p'))
        if law is not None:
            for reg in meta[0]:
                consumers[reg].add(law.describe(text, reg, 'c'))
    raw = frozenset((pd, cd, A.kind_of(reg)) for reg, ps in producers.items()
                    for pd in ps for cd in consumers.get(reg, ()))
    resolver = L._timing_resolve()
    inputs = L._waw_law_inputs(resolver, arch)
    return arch, BF._Snap((law,)), inputs, raw, frozenset(fsigs)


def _readable(arch, texts, metas, fsigs, law):
    """Ask every distinct timing read before discarding any of its possible windows.

    A failed preflight disables the shortcut. The full verifier then decides
    whether its clean or covered lookup actually needs that unreadable law.
    """
    key = _readable_key(arch, texts, metas, fsigs, law)
    _arch, _law, inputs, raw, _fsigs = key
    kept = BF.scoped_memo(lambda: ('junction_window.readable',))
    if key in kept:
        return True
    try:
        for pd, cd, kind in raw:
            law.law_answers_of(pd, cd, kind)
        # WAW's pair operation only subtracts these per-form latencies. Read
        # and validate each entry once, with the same complete source key,
        # instead of re-reading that key for every possible pair.
        for fs in set(fsigs):
            entry = L._waw_law_entry(arch, fs, inputs)
            if entry is None:
                continue
            if type(entry) is not tuple or len(entry) != 3:
                return False
            for values in entry[:2]:
                if type(values) is not dict:
                    return False
                for name, _field in L._WAW_LAW_CLASSES:
                    value = values[name]
                    if value is not None and (type(value) not in (int, float) or FB._first(value) is None):
                        return False
            if type(entry[2]) is not frozenset or not all(type(v) is str for v in entry[2]):
                return False
    except Exception:
        return False
    if len(kept) >= 64:
        kept.clear()
    kept[key] = True
    return True


def _eligible(engine, texts, metas, fsigs, state):
    chain, arch = engine._verify_chain(), engine.arch
    if not _source(('tables', state), lambda: _table_shapes(chain)):
        return False
    data = SR.data()
    if not _source(('silicon', BF._Snap((data,)), arch),
                   lambda: shape.silicon_supported(data, SR.canonical_arch(arch))):
        return False
    resolver = L._timing_resolve()
    document = resolver.law()
    inputs = resolver.describe_inputs(arch)
    hardware_inputs = H.inputs_id(resolver)
    if not _source(('timing', BF._Snap((document,))), lambda: shape.timing_supported(document)):
        return False
    law = H.law_floors(arch)
    return BF.kept(lambda: ('junction_window.readable_rows', arch, tuple(texts),
                   A.metas_key(metas), tuple(fsigs), BF._Snap((law,)), inputs, hardware_inputs),
                   lambda: _readable(arch, texts, metas, fsigs, law), lambda value: value)


@dataclass(frozen=True)
class Window:
    rows: frozenset
    weights: tuple
    limit: int
    state: tuple
    reads: identity.Reads
    arch: str = ''
    rules: tuple = ()

    def current(self, chain):
        try:
            return (FB.state(chain) == self.state and self.reads.current()
                    and (not self.rules or bound_state(self.arch) == self.rules))
        except Exception:
            return False


def prepare(engine, texts, ctrls, focus, addrs, metas, fsigs):
    """None retains the complete source walk, including its original refusals."""
    import _junction_sources as sources
    if sources.key(engine.arch) is None:
        return None
    chain = engine._verify_chain()
    state = floor_state(chain)
    if state is None:
        return None
    prepared = _preflight(engine, texts, metas, fsigs, state)
    if prepared is None:
        return None
    limit, reads, rules = prepared
    weights = tuple(0 if i == focus else c[0] for i, c in enumerate(ctrls))
    pe = stall_paths.path_edges(metas, texts, addrs)
    successors, predecessors = [[] for _ in texts], [[] for _ in texts]
    for i in range(len(texts) - 1):
        if i not in pe.ends:
            successors[i].append(i + 1)
            predecessors[i + 1].append(i)
    for p, c in pe.je[0]:
        successors[p].append(c)
        predecessors[c].append(p)

    def near(reverse):
        distances, todo = {focus: 0}, [(0, focus)]
        edges = predecessors if reverse else successors
        while todo:
            distance, row = heapq.heappop(todo)
            if distances.get(row) != distance:
                continue
            for other in edges[row]:
                value = distance + weights[other if reverse else row]
                if value < limit and value < distances.get(other, limit):
                    distances[other] = value
                    heapq.heappush(todo, (value, other))
        return distances.keys()

    rows = frozenset(near(False)) | frozenset(near(True))
    return Window(rows, weights, limit, state, reads, engine.arch, rules)


def _preflight(engine, texts, metas, fsigs, state):
    """Validate a finite source bound once for identical immutable row facts.

    The row order and timeline do not affect this bound. File reads and every
    mutable floor-map revision still validate each reuse. Noncanonical rows
    retain the complete preflight rather than erasing operand attributes.
    """
    from query_reads import owner_key, note
    chain = engine._verify_chain()
    stock = all(type(m) is tuple and len(m) == 5
                and type(m[0]) is A.RegSet and type(m[1]) is A.RegSet
                and (m[2] is None or type(m[2]) is str)
                and (m[3] is None or type(m[3]) is str)
                and type(m[4]) is bool for m in metas)
    resolver = L._timing_resolve()
    rules = bound_state(engine.arch)
    key = (engine.arch, state, frozenset(zip(texts, metas, fsigs)), owner_key(chain),
           BF._Snap((SR.data(),)), BF._reads(), BF._walk_rules(),
           _eligible, _readable, _readable_key, dependency_bound, H.inputs_id, H.law_floors,
           L._waw_law_inputs, resolver.describe_inputs, resolver.law, rules) if stock else None
    memo = serve_mode.memo('junction_window.preflight', _PREFLIGHT) if stock else None
    hit = memo.get(key) if memo is not None else None
    if hit is not None and hit[1].current():
        identity.note_reads(hit[1])
        raw = getattr(dependency_bound, '__wrapped__', dependency_bound)
        note(((raw, (chain, engine.arch, metas, fsigs), {}, hit[0]),))
        return hit
    semantic = None
    with identity.reading() as reading:
        if key is not None:
            # Numeric bounds read dependency rows and full forms. Readability
            # additionally reads the actual timing descriptions, rather than
            # the instruction spelling that produced them. Collect those reads
            # before admitting a differently spelled row to an existing bound.
            law = H.law_floors(engine.arch)
            semantic = key[:2] + (('forms', A.metas_key(metas), tuple(fsigs),
                _readable_key(engine.arch, texts, metas, fsigs, law)),) + key[3:]
        reused = memo.get(semantic) if memo is not None and semantic is not None else None
        if reused is not None and reused[1].current():
            identity.note_reads(reused[1])
            limit = reused[0]
            raw = getattr(dependency_bound, '__wrapped__', dependency_bound)
            note(((raw, (chain, engine.arch, metas, fsigs), {}, limit),))
        else:
            if not _eligible(engine, texts, metas, fsigs, state):
                return None
            limit = dependency_bound(chain, engine.arch, metas, fsigs)
    reads = reading.capture()
    if limit is None or reads is None:
        return None
    result = limit, reads, rules
    if memo is not None and FB.state(chain) == state and bound_state(engine.arch) == rules:
        for entry in (semantic, key):
            if entry is None:
                continue
            if entry not in memo and len(memo) >= 128:
                memo.pop(next(iter(memo)))
            memo[entry] = result
    return result
