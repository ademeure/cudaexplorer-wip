"""Conservative accepted subset for SR sources read by generic/loop floors.

False only disables pruning; the ordinary verifier remains authoritative.
Unknown metadata is harmless because no relevant reader consumes it.
Call once per readonly silicon_rules.data() parse object and arch.
"""
import math


class Unsupported(ValueError):
    pass


def _want(test):
    if not test:
        raise Unsupported()


def _map(value):
    _want(type(value) is dict and all(type(k) is str for k in value))
    return value


def _num(value, nullable=False):
    _want((nullable and value is None) or
          type(value) is int or (type(value) is float and math.isfinite(value)))


def _strings(value):
    _want(type(value) in (list, tuple) and all(type(v) is str for v in value))


def _field(row, name, check, required=False):
    if name in row:
        check(row[name])
    else:
        _want(not required)


def _numbers(value):
    for number in _map(value).values():
        _num(number)


def _cycle_record(row, nullable=False, required=True):
    _map(row)
    _field(row, 'cycles', lambda x: _num(x, nullable), required)
    _field(row, 'fuzz_cycles', _num)
    _field(row, 'consumer_pipe_cycles', _numbers)
    for field in ('kinds', 'consumer_pipes'):
        _field(row, field, _strings)
    # bind_covered/bind_scoreboarded/mma_overwriters/silicon/held are used
    # only for JSON truthiness; their provenance may be a dict or a string.


def _war_record(row):
    _map(row)
    _field(row, 'cycles', lambda x: _num(x, True))
    for name in ('roots', 'sigs_exclude', 'readers'):
        _field(row, name, _strings)
    if 'held' in row:
        value = row['held']
        _want(type(value) is dict or type(value) in (list, tuple))
        _strings(list(value))
    _field(row, 'pairs', _numbers)
    for own in _map(row.get('signed', {})).values():
        _map(own)
        _field(own, 'min_value', _num, True)
    for own in _map(row.get('sigs', {})).values():
        _cycle_record(own)
    for own in _map(row.get('writer_pipes', {})).values():
        _map(own)
        _field(own, 'cycles', lambda x: _num(x, True))
        if 'accumulate' in own:
            acc = _map(own['accumulate'])
            _field(acc, 'cycles', lambda x: _num(x, True))
    for own in _map(row.get('guard_readers', {})).values():
        _war_record(own)
    if 'raise_cap' in row:
        _cycle_record(row['raise_cap'])
    if 'guard_law' in row:
        law = _map(row['guard_law'])
        _field(law, 'guard', lambda x: _num(x, True), True)
        _field(law, 'guard64', lambda x: _num(x, True))
        _field(law, 'producers', _strings, True)
        for name in ('readers', 'exclude'):
            _field(law, name, _strings)
        _field(law, 'pairs', _numbers)


def silicon_supported(data, arch):
    try:
        _map(data)
        # raw_evidence indexes this section directly, so it must exist.
        _map(data['raw_floors'])
        def section(name):
            root = _map(data.get(name, {}))
            return root.get(arch, {})
        for name in ('raw_floors', 'war_floors', 'waw_floors', 'raw_prod_floors',
                     'position_floors', 'position_family_floors',
                     'war_lowered', 'waw_lowered', 'law_class_floors',
                     'law_class_floors_campaign'):
            for key, row in _map(section(name)).items():
                if name in ('position_floors', 'position_family_floors'):
                    _want(len(key.split('|')) == 5)
                _cycle_record(row)
        if arch in data.get('raw_class_floors', {}):
            rows = _map(data['raw_class_floors'])[arch]
            _want(type(rows) in (list, tuple))
            for row in rows:
                _map(row)
                for name in ('producers', 'kinds'):
                    _field(row, name, _strings, True)
                _field(row, 'consumers', _strings)
                _field(row, 'cycles', lambda x: _num(x, True))
                _field(row, 'consumer_pipes', _numbers)
                _want(row.get('cycles') is not None or bool(row.get('consumer_pipes')))
        table = _map(section('pipe_class_floors'))
        _field(table, 'sensitive', _strings)
        for label in _map(table.get('pipe_of', {})).values():
            _want(type(label) is str)
        for labels in _map(table.get('fp64_inferred', {})).values():
            _strings(labels)
        for row in _map(table.get('classes', {})).values():
            _cycle_record(row)
        eq = _map(section('class_equivalence'))
        members = _map(eq.get('members', {}))
        for row in members.values():
            _map(row)
            _field(row, 'representative', lambda x: _want(type(x) is str and bool(x)), True)
            _field(row, 'representative_full', lambda x: _want(type(x) is str))
        for name in members:
            seen = set()
            while name in members:
                _want(name not in seen)
                seen.add(name)
                name = members[name]['representative']
                name = 'LOP3' if name == 'LOP3.LUT' else name
        for row in _map(eq.get('conflicts', {})).values():
            _map(row)
            _field(row, 'measured', _numbers)
        ceilings = _map(section('pair_ceilings'))
        for mode in ('silicon', 'safe', 'likely'):
            table = _map(ceilings.get(mode, {}))
            for cls in ('raw', 'war', 'waw'):
                for row in _map(table.get(cls, {})).values():
                    _cycle_record(row)
        _war_record(section('branch_guard_war'))
        _map(section('law_class_floors_meta'))
        sb = _map(section('sb_raw_floors'))
        for producer in ('DSETP', 'DOP', 'IMMA'):
            if producer not in sb:
                continue
            row = _map(sb[producer])
            active = 0
            for key, value in row.items():
                if key.startswith('_'):
                    continue
                if type(value) is dict:
                    _want(bool(value))
                    _numbers(value)
                else:
                    _num(value)
                active += not key.endswith('_barrier_free')
            _want(active > 0)
        return True
    except (Unsupported, KeyError, TypeError, AttributeError, RecursionError, ValueError):
        return False


def _cycle(value):
    if type(value) is dict:
        _map(value)
        # Unknown field objects often omit value or explicitly carry None.
        _num(value.get('value'), True)
    else:
        _num(value, True)


def _fields(row, names):
    _map(row)
    for name in names:
        _field(row, name, _cycle)


def _pairs(table):
    for key, row in _map(table).items():
        if not key.startswith('_'):
            _map(row)
            _cycle(row)


def timing_supported(law):
    try:
        # resolve.law() owns a LawObject dict subclass at the document root.
        _want(isinstance(law, dict) and all(type(k) is str for k in law))
        for entry in _map(law['archs']).values():
            _map(entry)
            fw = _map(entry.get('forward', {}))
            _fields(fw, ('same', 'cross', 'to_xu', 'class_b_bound', 'wide_bound'))
            for name in ('lsu_pairs', 'half_pairs', 'class_b_pairs'):
                _field(fw, name, _pairs)
            if 'to_dmma' in fw:
                table = _map(fw['to_dmma'])
                for value in _map(table.get('per_source', {})).values():
                    _cycle(value)
            pred = _map(entry.get('predicate', {}))
            _fields(pred, ('guard', 'guard64', 'data', 'data64'))
            for row in _map(pred.get('data_pairs', {})).values():
                _want(type(row) in (list, tuple) and len(row) == 2)
                for value in row:
                    _num(value, True)
            for value in _map(pred.get('data_producer_pairs', {})).values():
                _num(value, True)
            up = _map(entry.get('upredicate', {}))
            _fields(up, ('data', 'guard', 'chain', 'bra', 'bra_floor', 'bra_nvidia'))
            if 'voteu' in up:
                _fields(up['voteu'], ('data', 'guard', 'chain', 'bra'))
            fo = _map(entry.get('fixed_overrides', {}))
            for key, row in _map(fo.get('values', {})).items():
                if not key.startswith('_'):
                    _fields(row, ('lat', 'latx', 'latf'))
            units = _map(entry.get('units', {}))
            uniform = _map(units.get('uniform', {}))
            _fields(uniform, ('to_uniform', 'to_vector', 'to_far', 'to_umov'))
            tensor = _map(units.get('tensor', {}))
            _fields(tensor, ('d_lo', 'd_hi', 'imma_lo', 'imma_hi', 'f16_d', 'acc', 'acc_f16'))
            if 'forms' in tensor:
                forms = _map(tensor['forms'])
                for row in _map(forms.get('value', {})).values():
                    _map(row)
                    for name in ('d_lo', 'd_hi', 'acc'):
                        _field(row, name, _num)
            if 'raw_in' in tensor:
                raw = _map(tensor['raw_in'])
                _field(raw, 'value', _num)
                for key, row in raw.items():
                    if key.startswith('_') or key in (
                            'value', 'status', 'source', 'note', 'producers',
                            'producer_class', 'form_match', 'registers'):
                        continue
                    _map(row)
                    _cycle(row)
        return True
    except (Unsupported, KeyError, TypeError, AttributeError, RecursionError, ValueError):
        return False
