"""Certify shared native metadata while keeping callbacks bound to actual text."""
import analyze_deps as A
import _junction_context as C


def _freeze(value):
    kind = type(value)
    if kind in (str, int, bool, float, type(None)):
        return kind, value
    if kind is A.Units and set(vars(value)) <= {'units'}:
        return kind, str.__str__(value), _freeze(value.units)
    if kind in (tuple, list, A.RegSet):
        return kind, tuple(_freeze(v) for v in value)
    if kind in (set, frozenset):
        return kind, frozenset(_freeze(v) for v in value)
    if kind is dict:
        return kind, frozenset((_freeze(k), _freeze(v)) for k, v in value.items())
    raise TypeError('unsupported junction metadata: %s' % kind.__name__)


def matching(context, arch, texts, metas, addrs):
    """Return the existing metadata only after comparing every changed row.

    The caller already keys identical dependency rows, full opcode tokens,
    addresses, scoreboards and source state. Row facts and guard fields are
    independent per row, except XU ordering, which is compared as a whole.
    Paths are rebuilt because even an ordinary MOV literal can change a
    return proof. No callback or law description is shared by this check.
    """
    old = context.native
    facts = context.row_facts
    if not facts:
        return None
    changed = [i for i, (before, after) in enumerate(zip(old['texts'], texts))
               if before != after]
    if not changed:
        return facts, old['pe'], old['gm']
    if _freeze(C.xu_order_rows(arch, texts)) != _freeze(facts[12:14]):
        return None
    masks = old['gm']
    for i in changed:
        current = C._row_facts(arch, (texts[i],), (metas[i],))
        for col in range(len(facts)):
            if col in (12, 13):
                continue
            before = facts[col] if col in (18, 19) else facts[col][i]
            after = current[col] if col in (18, 19) else current[col][0]
            if _freeze(before) != _freeze(after):
                return None
        actual = C.GuardMasks((texts[i],), (metas[i],), 5)
        if any(_freeze(getattr(masks, field)[i]) != _freeze(getattr(actual, field)[0])
               for field in ('g', 'never', 'xl', 'pw', 'brk')):
            return None
    paths = C.path_edges(metas, texts, addrs)
    if paths != old['pe']:
        return None
    return facts, paths, masks


def callbacks_match(context, arch, texts, metas, floors):
    """Whether the shared metadata also preserves every callback argument.

    ``matching`` already checked row roles, guard classes, write counts and
    queue facts. Timing descriptions and scoreboard destinations also read
    the text, so compare those against the callbacks' original texts. A
    rebound view may have different texts from those its callbacks capture.
    """
    import predict_stall
    if not roles_current(context.role_state):
        return False
    law = (C._hardware.law_floors(arch)
           if floors.position_aware and predict_stall._call_state().LAW_CLAMP else None)
    if law is not context.law or not context.callback_texts:
        return False
    try:
        for i, (before, after) in enumerate(zip(context.native['texts'], texts)):
            if before == after:
                continue
            original = context.callback_texts[i]
            roles = (context.roles[i],)
            if C.async_read_rows((original,), roles) != C.async_read_rows((after,), roles):
                return False
            if law is not None:
                for side, regs in (('p', metas[i][1]), ('c', metas[i][0])):
                    for reg in regs:
                        if law.describe(original, reg, side) != law.describe(after, reg, side):
                            return False
            if any(C.sb_law_pdest(original, reg) != C.sb_law_pdest(after, reg)
                   for reg in metas[i][1]):
                return False
    except Exception:
        return False
    return True


def role_receipt(roles):
    """Capture role bindings and mutable Units before argument groups are built."""
    rows, maps, units, seen = [], [], [], set()
    try:
        for pair in roles:
            if type(pair) not in (tuple, list):
                return None
            rows.append((pair, tuple(pair)))
            for mapping in pair:
                if type(mapping) is not dict:
                    return None
                items = tuple(mapping.items())
                maps.append((mapping, items))
                for key, value in items:
                    if type(key) is not str or type(value) not in (str, A.Units):
                        return None
                    if type(value) is A.Units and id(value) not in seen:
                        seen.add(id(value))
                        units.append((value, _freeze(value)))
    except TypeError:
        return None
    return roles, tuple(rows), tuple(maps), tuple(units)


def roles_current(receipt):
    if receipt is None:
        return False
    roles, rows, maps, units = receipt
    missing = object()
    try:
        return (len(roles) == len(rows)
                and all(actual is pair and len(actual) == len(saved)
                        and all(a is b for a, b in zip(actual, saved))
                        for actual, (pair, saved) in zip(roles, rows))
                and all(len(mapping) == len(items)
                    and all(mapping.get(key, missing) is value for key, value in items)
                    for mapping, items in maps)
                and all(_freeze(value) == snapshot for value, snapshot in units))
    except TypeError:
        return False
