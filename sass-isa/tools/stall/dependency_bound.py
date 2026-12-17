"""Finite stock generic and loop floor-query bound.

This does not bound or prune contract, supplementary law, issue, allocation,
global refusal, or guessed-RW checks. The caller must retain needed_rawfl.
"""
import math
from collections import defaultdict

import analyze_deps as A
import floor_bounds
import predict_stall as PS
import silicon_rules as SR
import stall_knobs as K
import stall_laws as L
from barrier_flow import _Snap
from query_reads import tracked
from rsi_core import serve_mode

_SILICON = {}
_TIMING = {}
_MISS = object()


def bound_state(arch):
    """Live non-file inputs of a finite bound, including mutable rule cells."""
    def frozen(value):
        if type(value) is dict:
            return tuple((frozen(k), frozen(v)) for k, v in value.items())
        if type(value) in (tuple, list):
            return tuple(frozen(v) for v in value)
        if type(value) in (set, frozenset):
            return frozenset(frozen(v) for v in value)
        return value
    resolver = L._timing_resolve()
    import hardware_timing as H
    import verify_schedule as V
    import _junction_sources as sources
    rules = (L.PAIR_CLASS_CAPS, L.BANK_READ_MIN, L.BANK_READ_RAW, L._UR_FAR_MIN,
             L.DMMA_DOP_LAW, L.MMA_ACC_CONTRACT, K.ULTRA)
    functions = (table_bound, silicon_bound, timing_bound, selected_bound,
                 _selected_bound, L.guard_law_floor, SR.class_representative,
                 SR.pair_ceiling, SR.branch_guard_war_raise_cap,
                 H.inputs_id, H.law_floors, L._timing_resolve)
    recipe = sources.key(arch)
    inputs = recipe if recipe is not None else (H.inputs_id(resolver), resolver.describe_inputs(arch))
    return (frozen(rules), tuple((f, getattr(f, '__code__', None),
                                  frozen(getattr(f, '__defaults__', None))) for f in functions),
            inputs, V.positions_path(), H.LAW_FLOOR_PROFILE)


def _numeric_tree(value):
    """Only use this on numeric-law sections, never a contract/count section."""
    if isinstance(value, dict):
        return max((_numeric_tree(v) for k, v in value.items()
                    if not k.startswith('_') and k not in
                    ('source', 'contract', 'note', 'samples', 'samples_at_value',
                     'n', 'at_min', 'dispatch', 'bits', 'm', 'k')), default=0)
    if isinstance(value, (tuple, list)):
        return max(map(_numeric_tree, value), default=0)
    if type(value) in (int, float):
        if not math.isfinite(value):
            raise ValueError('nonfinite floor')
        return value
    return 0


def table_bound(chain):
    best = max(L.PAIR_CLASS_CAPS.values())
    # _cap uses ordinary tables if either ULTRA ceiling table is absent.
    names = ['full', 'strict', 'reference', 'classcap', 'classcap_full', 'filled']
    if K.ULTRA:
        names += ['classcap_ceil', 'classcap_full_ceil', 'rootmax', 'classmax']
    for name in names:
        root = getattr(chain, name, None)
        if root is None:
            continue
        for table in root.values():
            v = floor_bounds.maximum(table)
            if v is None:
                return None
            best = max(best, v)
    for name in ('prod_lat', 'prod_lat_root'):
        table = getattr(chain, name)
        if table is not None:
            v = floor_bounds.maximum(table)
            if v is None:
                return None
            best = max(best, v)
    base = getattr(chain, 'base', None)
    if base is not None:
        base_bound = table_bound(base)
        if base_bound is None:
            return None
        best = max(best, base_bound)
    return best


def _silicon_bound(data, arch):
    best = 0
    # Lowered/class-law cells cannot raise above the prior bound, but including
    # their cycle fields keeps this inventory deliberately conservative.
    for name in ('raw_floors', 'war_floors', 'waw_floors', 'position_floors',
                 'position_family_floors', 'raw_prod_floors', 'law_class_floors',
                 'law_class_floors_campaign',
                 'war_lowered', 'waw_lowered'):
        for row in (data.get(name, {}).get(arch) or {}).values():
            best = max(best, _numeric_tree(row.get('cycles')),
                       _numeric_tree(row.get('fuzz_cycles')),
                       _numeric_map(row.get('consumer_pipe_cycles')))
    for row in data.get('raw_class_floors', {}).get(arch) or ():
        best = max(best, _numeric_tree(row.get('cycles')),
                   _numeric_map(row.get('consumer_pipes')))
    table = data.get('pipe_class_floors', {}).get(arch) or {}
    for row in (table.get('classes') or {}).values():
        best = max(best, _numeric_tree(row.get('cycles')))
    table = data.get('class_equivalence', {}).get(arch) or {}
    for row in (table.get('conflicts') or {}).values():
        best = max(best, _numeric_tree(row.get('measured')))
    best = max(best, _sb_bound(data.get('sb_raw_floors', {}).get(arch)),
               SR.branch_guard_war_raise_cap(arch) or 0)
    return best


def _numeric_map(table):
    if table is None:
        return 0
    value = floor_bounds.maximum(table)
    if value is None:
        raise ValueError('unsupported numeric selector map')
    return value


def _sb_bound(table):
    best = 0
    for producer in ('DOP', 'DSETP', 'IMMA'):
        for key, value in ((table or {}).get(producer) or {}).items():
            if not key.startswith('_'):
                best = max(best, _numeric_map(value) if type(value) is dict else value)
    return best


def silicon_bound(arch):
    # data() is still obtained on a hit, preserving its file-read receipt.
    data = SR.data()
    key = (_Snap((data,)), SR.canonical_arch(arch))
    kept = serve_mode.memo('stall.floor-bound.silicon', _SILICON)
    answer = _MISS if kept is None else kept.get(key, _MISS)
    if answer is _MISS:
        answer = _silicon_bound(data, key[1])
        if kept is not None:
            if len(kept) > 32:
                kept.clear()
            kept[key] = answer
    return answer


def _timing_bound(law):
    # Every raw_same/cross/far/d0/d1 source, including a donor arch.  resolve()
    # can remove, replace, or max these values; it adds no latency to them.
    best = 0
    for entry in law['archs'].values():
        for section in ('forward', 'predicate', 'upredicate', 'fixed_overrides'):
            best = max(best, _numeric_tree(entry.get(section)))
        units = entry.get('units') or {}
        un, tensor = units.get('uniform') or {}, units.get('tensor') or {}
        for name in ('to_uniform', 'to_vector', 'to_far', 'to_umov'):
            best = max(best, _numeric_tree(un.get(name)))
        for name in ('d_lo', 'd_hi', 'imma_lo', 'imma_hi', 'f16_d', 'raw_in', 'acc', 'acc_f16'):
            best = max(best, _numeric_tree(tensor.get(name)))
        for row in ((tensor.get('forms') or {}).get('value') or {}).values():
            best = max(best, _numeric_tree(row.get('d_lo')),
                       _numeric_tree(row.get('d_hi')), _numeric_tree(row.get('acc')))
    return best


def timing_bound(arch, fsigs):
    R = L._timing_resolve()
    inputs = R.describe_inputs(arch)  # obtain/note every dependency even on hit
    law = R.law()
    kept = serve_mode.memo('stall.floor-bound.timing', _TIMING)
    key = (R.resolve, inputs, _Snap((law,)))
    answer = _MISS if kept is None or inputs is None else kept.get(key, _MISS)
    if answer is _MISS:
        answer = _timing_bound(law)
        if kept is not None and inputs is not None:
            if len(kept) > 32:
                kept.clear()
            kept[key] = answer
    # WAW only lowers an existing floor, so its latency difference needs no +1.
    return answer


def selected_bound(arch, metas, fsigs):
    import barrier_flow
    return barrier_flow.kept(
        lambda: ('dependency_selected_bound', arch, A.metas_key(metas), tuple(fsigs),
                 _Snap((SR.data(),))),
        lambda: _selected_bound(arch, metas, fsigs), lambda value: value)


def _selected_bound(arch, metas, fsigs):
    producers, readers, war_readers = (defaultdict(set) for _ in range(3))
    representatives = {}
    def representative(sk):
        if sk not in representatives:
            representatives[sk] = SR.class_representative(arch, sk)
        return representatives[sk]
    for meta, fs in zip(metas, fsigs):
        form = (meta[2], fs)
        for reg in meta[1]:
            producers[reg].add(form)
        for reg in meta[0]:
            readers[reg].add(form)
        for reg in A.war_reads(meta[0]):
            war_readers[reg].add(form)
    best = 0
    for forms in (producers, readers, war_readers):
        for pairs in forms.values():
            # _class_equiv recursively answers at the representative forms.
            todo = list(pairs)
            while todo:
                sk, _fs = todo.pop()
                rep = representative(sk)
                if rep is not None and tuple(rep) not in pairs:
                    pairs.add(tuple(rep))
                    todo.append(tuple(rep))
    for reg, pairs in producers.items():
        if A.kind_of(reg) == 'P':
            for _ps, pf in pairs:
                for _cs, cf in readers.get(reg, ()):
                    best = max(best, L.guard_law_floor(arch, pf, cf) or 0)
    for cls, first, second in (('raw', producers, readers),
                               ('war', war_readers, producers),
                               ('waw', producers, producers)):
        for reg, pairs in first.items():
            kind = A.kind_of(reg)
            for ps, pf in pairs:
                for cs, cf in second.get(reg, ()):
                    if representative(ps) is None and representative(cs) is None:
                        continue
                    # _class_equiv can raise to the ORIGINAL pair's ceiling.
                    best = max(best, SR.pair_ceiling(arch, pf, cf, cls,
                               kind if cls == 'raw' else 'R', PS._call_state().CEILING) or 0)
    return best


@tracked
def dependency_bound(chain, arch, metas, fsigs):
    """None means retain all lookups. This result must enter the memo receipt."""
    if type(chain) is not PS.PairFloors:
        return None
    try:
        tables = table_bound(chain)
        if tables is None:
            return None
        # The stock fixed-code fp64/UR rules are <= the structural cap16.
        # Other hard raises have explicit mutable maps, read live below.
        value = max(tables, silicon_bound(arch), timing_bound(arch, fsigs),
                    selected_bound(arch, metas, fsigs), L.BANK_READ_MIN,
                    max(L.BANK_READ_RAW.values()), max(L._UR_FAR_MIN.values()),
                    max(L.DMMA_DOP_LAW.values()),
                    max((L.MMA_ACC_CONTRACT.get(arch) or {}).values(), default=0))
        return math.ceil(value) if math.isfinite(value) else None
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
