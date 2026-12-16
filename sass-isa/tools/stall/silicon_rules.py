"""Admitted silicon evidence; issue associations are not scoreboard groups.

RAW observations are raise-only floors. A smaller best-case observation does
not justify deleting a stronger constraint for an untested operand/sequence.
"""
import contextlib
from functools import lru_cache
import contextvars
import json
from pathlib import Path
import re


_READ = {}       # input_identity.cached: (path, sha256 of the bytes read) -> the rules
_PINNED = contextvars.ContextVar("silicon_rules_pinned", default=None)


def data():
    """The admitted rules: silicon_rules.json, read again when the file changes (the sha256
    of the bytes the descriptor read), so a long-lived process sees a regenerated
    file. The shared parse is read-only: replace the source file to change the rules,
    or copy and replace the parse in a test. In-place edits bypass its derived caches.
    Inside ``pinned()`` the block's one read, which costs no stat."""
    d = _PINNED.get()
    return d if d is not None else _read()


def _clear_derived_caches():
    for fn_name in ("position_index", "_family_index", "_proven_position_sides"):
        fn = globals().get(fn_name)
        if fn is not None and hasattr(fn, "cache_clear"):
            fn.cache_clear()


def _read():
    import input_identity   # lazy: this module stays import-light
    path = str(Path(__file__).with_name('silicon_rules.json'))
    if input_identity.key(path) not in _READ:
        _READ.clear()       # one version held: an older one is never asked again
        _clear_derived_caches()
    return input_identity.cached(_READ, path, json.loads)


def _clear_all_caches():
    _READ.clear()
    _clear_derived_caches()


data.cache_clear = _clear_all_caches


@contextlib.contextmanager
def pinned():
    """Every ``data()`` in this block answers with one read of the rules, so one schedule never
    mixes two versions of the file and asks for its stat once. A block inside another keeps the
    outer read."""
    if _PINNED.get() is not None:
        yield
        return
    token = _PINNED.set(_read())
    try:
        yield
    finally:
        _PINNED.reset(token)


# == sass_rw.ARCH_ALIAS, copied to stay import-light (test_sass_rw pins both)
_ARCH_ALIAS = {'sm_100f': 'sm_100a', 'sm_100': 'sm_100a', 'sm_103': 'sm_103a',
               'sm_90': 'sm_90a', 'sm_120': 'sm_120a'}


def canonical_arch(arch):
    return _ARCH_ALIAS.get(arch, arch)


def mnemonic(text):
    return re.sub(r'^\s*@!?U?P\w+\s+','',text).strip().split()[0].rstrip(';')


def pipeline_label(names, vector):
    """Distinguish one FMA instruction routed to either subpipe from both used."""
    names=set(names)
    if {'fmaheavy','fmalite'} <= names:
        names -= {'fmaheavy','fmalite'}
        names.add('fma-dual' if min(vector.get('fmaheavy',0),vector.get('fmalite',0))>.9 else 'fma')
    return ' + '.join(sorted(names))


def compatible_pipeline_form(want, candidate):
    # Float-result packed arithmetic is a measured resource exception.
    if want.split('.')[0] in ('HFMA2','HADD2','HMUL2'):
        return ('F32' in want.split('.')) == ('F32' in candidate.split('.'))
    return True


def pipeline(arch,text):
    m=mnemonic(text)
    records=data()['pipelines'].get(canonical_arch(arch),{}).get(m.split('.')[0],[])
    records=[r for r in records if compatible_pipeline_form(m,r['mnemonic'])]
    exact=[r for r in records if r['mnemonic']==m]
    labels={r['pipeline'] for r in exact or records}
    return next(iter(labels)) if len(labels)==1 else None


def raw_evidence(arch,producer,consumer,kind='R'):
    """Measured RAW floor record for producer -> consumer sig keys. Kind 'R'
    keys 'P|C'; 'P', 'UR' and 'UP' key 'P|C|<kind>'."""
    if kind not in ('R','P','UR','UP'):return None
    producer='LOP3' if producer=='LOP3.LUT' else producer
    consumer='LOP3' if consumer=='LOP3.LUT' else consumer
    key=producer+'|'+consumer+('' if kind=='R' else '|'+kind)
    return data()['raw_floors'].get(canonical_arch(arch),{}).get(key)


def pair_ceiling(arch, producer, consumer, cls='raw', kind='R', mode='safe'):
    """NVIDIA's minimum issue distance for one exact pair, in cycles: an upper
    bound on the real requirement, since silicon accepted it in shipped words.

    Modes (mined by the silicon_rules producer's nvfloor.py): ``safe`` (the
    default) uses clean windows only, where nothing inside could have added
    time the stall sum hides (no scoreboard, wait, blocking op, pipe
    interlock, yield or block boundary; n >= 30); ``likely`` is the naive
    minimum (CONSERVATIVE_SAFETY.md §12); ``off`` disables the clamp. A
    ``silicon`` sub-table, measured where clean windows do not cover a pair,
    sits in front of both and never goes below the clean minimum.
    ``covered_gap`` records windows the consumer closes with a wait; it is
    never a floor.

    The clamp applies over the estimate tiers (cap / rootmax / classmax)
    only, and raw_floor raises after it. Keys are full opcode sigs:
    'PRODUCER|CONSUMER' for waw/war, 'PRODUCER|CONSUMER|KIND' for raw."""
    if mode == 'off':
        return None
    key = producer + '|' + consumer + ('|' + kind if cls == 'raw' else '')
    t = data().get('pair_ceilings', {}).get(canonical_arch(arch), {})
    modes = ('silicon', 'likely', 'safe') if mode == 'likely' else ('silicon', 'safe')
    for m in modes:
        e = t.get(m, {}).get(cls, {}).get(key)
        if e:
            return e.get('cycles')
    return None


def branch_guard_war(arch, reader, writer=None, mode='safe', guard=False):
    """WAR floor, in cycles, for a guard read by a conditional branch (or a
    guarded EXIT): NVIDIA's pooled clean spacing for the
    writer's class.

    The branch reads its guard at issue, so a later write of it only needs
    NVIDIA's own spacing; the WAR class cap (8) refused NVIDIA's words where
    ptxas wrote 5 (factory/producers/silicon_rules/branch.py). The record
    pools NVIDIA's clean windows per class: the writer's pipe
    (`writer_pipes`, by pipe_candidates; an inferred FP64 writer takes the
    MAX over its candidates), an accumulate writer's (.OR / .XOR) own class
    under its pipe where it stands alone (30 or more windows and a pooled
    minimum other than the plain writers'; otherwise its windows are in its
    pipe's pool), and the whole reader family (`cycles`). A thin class
    (`cycles` None) answers its next coarser class. None when the reader is
    not in the family, the key is held, or every level is thin; a signed
    key never answers below its `min_value`. The chain applies it over the
    estimate tiers only, in both directions (floor_queries, step brwar, a
    raise capped at branch_guard_war_raise_cap); `reader`/`writer` are full
    sigs.

    A record with `pairs` (branch.py's PAIR_RULE: the newer records)
    answers by the writer's class only, a thin class keeping the
    chain, and never below the reader|writer pair's own figure (`pairs`).

    ``guard`` (a WAR against the reader's guard read): any other
    guarded reader answers from `guard_readers`, its reader pipe's record
    (the same writer classes; a thin one keeps the chain), when its full sig
    has its own clean windows there (`sigs`), never below that sig's own
    pooled minimum or the pair's own figure; never for a register or operand
    read."""
    if mode == 'off':
        return None
    a = canonical_arch(arch)
    t = data().get('branch_guard_war', {}).get(a)
    if not t:
        return None
    if reader.split('.', 1)[0] not in t.get('roots', ()):
        return _guard_reader_war(a, t, reader, writer) if guard else None
    for bad in t.get('sigs_exclude', ()):
        if reader == bad or reader.startswith(bad + '.'):
            return None
    key = None if writer is None else reader + '|' + writer
    if key in (t.get('held') or {}):
        return None         # a hold: the key keeps the chain
    if 'pairs' in t:
        if writer is None:
            return None
        v = _war_writer_class(a, t, writer, None)
        if v is None:
            return None
        v = max(v, t['pairs'].get(key, 0))
    else:
        v = t.get('cycles')
        if writer is not None:
            v = _war_writer_class(a, t, writer, v)
    s = (t.get('signed') or {}).get(key)
    if s is not None:
        v = max(v or 0, s['min_value'])
    return v


def _guard_reader_record(arch, t, reader):
    ps = pipe_candidates(arch, reader)
    rec = (t.get('guard_readers') or {}).get(ps[0]) if len(ps) == 1 else None
    if (rec and reader in (rec.get('sigs') or {})
            and reader.split('.', 1)[0] in rec.get('readers', ())):
        return rec
    return None


def guard_pair_war(arch, reader, writer):
    """The exact guard-only reader/writer census figure, with no class fallback."""
    a = canonical_arch(arch)
    entry = data().get('branch_guard_war', {}).get(a, {})
    record = _guard_reader_record(a, entry, reader)
    value = (record.get('pairs') or {}).get(reader + '|' + writer) if record else None
    return value if type(value) is int and value > 0 else None


def _guard_reader_war(arch, t, reader, writer):
    """A non-branch guarded reader's guard-read WAR floor in record ``t``: its reader
    pipe's `guard_readers` entry by the writer's class (_war_writer_class), never below
    the reader sig's own pooled minimum or the reader|writer pair's own figure (`pairs`);
    None for an unknown writer, a writer class that is thin there (the pipe's family
    mixes writer pipes), a reader of no single pipe, or a sig without its own thick
    evidence there (`sigs`)."""
    c = _guard_reader_record(arch, t, reader)
    own = (c.get('sigs') or {}).get(reader) if c else None
    if not own or writer is None:
        return None
    v = _war_writer_class(arch, c, writer, None)
    if v is None:
        return None
    return max(v, own['cycles'], (c.get('pairs') or {}).get('%s|%s' % (reader, writer), 0))


def _war_writer_class(arch, t, writer, family):
    """The writer's class value in a branch_guard_war record ``t``: its pipe's,
    or its accumulate class's where that stands alone (not `joined` to its
    pipe's pool); a thin or unknown class answers ``family`` (None in a record
    that follows PAIR_RULE: a thin class keeps the chain). None when a
    candidate pipe has no value at any level."""
    classes = t.get('writer_pipes') or {}
    acc = bool({'OR', 'XOR'} & set(writer.split('.')[1:]))
    vals = []
    for p in pipe_candidates(arch, writer) or (None,):
        c = classes.get(p) or {}
        v = family if c.get('cycles') is None else c['cycles']
        a = c.get('accumulate') or {}
        if acc and a.get('cycles') is not None and not a.get('joined'):
            v = a['cycles']
        vals.append(v)
    return None if None in vals else max(vals)


def branch_guard_war_raise_cap(arch):
    """The most cycles branch_guard_war may raise an estimate to on ``arch``:
    the arch's slowest measured law answer (the record's `raise_cap`, the
    timing law's pred_guard: 13 on sm_100a and sm_103a, 14 on sm_120a), or
    None, where the law measures no guard read and the class value only
    lowers."""
    t = data().get('branch_guard_war', {}).get(canonical_arch(arch)) or {}
    return (t.get('raise_cap') or {}).get('cycles')


# Operand position: 'position_floors' keys are 'P|C|KIND|<pdest>|<crole>', the
# producer dest unit the consumer reads ("d0h1" = high half) and the consumer
# operand role ("D2h1" = source slot 2, high half; G/A/X/P/D contexts; "*" =
# any; see sass_rw.operand_roles). Each entry is NVIDIA's minimum at that
# position (n >= 30) or a silicon bisection; a position-blind caller gets the
# pair's MAX.

@lru_cache(maxsize=None)
def position_index(arch):
    idx = {}
    for key, rec in data().get('position_floors', {}).get(arch, {}).items():
        p, c, k, pd, cr = key.split('|')
        idx.setdefault((p, c, k), []).append(
            (pd, cr, rec['cycles'], bool(rec.get('silicon'))))
    return idx


# 'position_family_floors' keys 'P|*|KIND|<pdest>|<crole>': the unit a serial
# dual-output producer writes at its second pump needs the family floor from
# any consumer. Raise-only, applied only at a known position, drawn from
# datapath reads and covering them only: a memory address (A) or descriptor
# (X) is collected by the LSU at issue and takes the pair's own floor.
# Stretching ISETP's datapath convention onto the address refused nvcc's own
# sm_89 IMAD.WIDE -> LDG.E at 6.
_FAMILY_ROLES = ('D',)


def _family_covers(crole):
    return crole == '*' or crole[:1] in _FAMILY_ROLES or crole.startswith('?')

@lru_cache(maxsize=None)
def _family_index(arch):
    idx = {}
    for key, rec in data().get('position_family_floors', {}).get(arch, {}).items():
        p, _c, k, pd, cr = key.split('|')
        idx.setdefault((p, k), []).append((pd, cr, rec['cycles']))
    return idx


def _units(crole):
    """Every position of a register read at more than one, or None."""
    return getattr(crole, 'units', None) or None


def position_evidence(arch, producer, consumer, kind='R', pos=None):
    """[(pdest, crole, cycles)] for producer -> consumer on ``arch``. With
    ``pos`` the entries matching it plus the family entries; an unevidenced
    position of an evidenced pair gets all pair entries (the caller's max)."""
    us = _units(pos[1]) if pos is not None else None
    if us:
        return [r for u in us
                for r in position_evidence(arch, producer, consumer, kind, (pos[0], u))]
    producer = 'LOP3' if producer == 'LOP3.LUT' else producer
    consumer = 'LOP3' if consumer == 'LOP3.LUT' else consumer
    a = canonical_arch(arch)
    recs = position_index(a).get((producer, consumer, kind), ())
    if pos is None:
        return [r[:3] for r in recs]
    pd, cr = pos
    fam = [r for r in _family_index(a).get((producer, kind), ())
           if _pos_match(r[0], pd) and _pos_match(r[1], cr)
           and _family_covers(cr)]
    if not recs:
        return fam
    hit = _position_hits(recs, pd, cr)
    if hit:
        return hit  # the pair knows this position
    return list(recs) + fam  # unevidenced: the pair's MAX, raised by the family


def _position_hits(recs, pd, cr):
    return [r[:3] for r in recs if _pos_match(r[0], pd) and _pos_match(r[1], cr)]


def position_proven(arch, producer, consumer, kind='R', pos=None):
    """True when every entry at this exact position is a silicon record, so
    the position-blind pair floor does not raise it (all ``_units``)."""
    if pos is None:
        return False
    us = _units(pos[1])
    if us:
        return all(position_proven(arch, producer, consumer, kind, (pos[0], u))
                   for u in us)
    producer = 'LOP3' if producer == 'LOP3.LUT' else producer
    consumer = 'LOP3' if consumer == 'LOP3.LUT' else consumer
    recs = position_index(canonical_arch(arch)).get((producer, consumer, kind), ())
    pd, cr = pos
    hit = [r for r in recs if _pos_match(r[0], pd) and _pos_match(r[1], cr)]
    return bool(hit) and all(r[3] for r in hit)


def _pos_match(pattern, value):
    """Match a position component exactly, by "*", or by a slot wildcard."""
    if pattern == value or pattern == '*':
        return True
    if '*' in pattern and 'h' in pattern and 'h' in value:
        pc, ph = pattern.split('h', 1)
        vc, vh = value.split('h', 1)
        return pc.rstrip('*') == vc.rstrip('-0123456789') and ph == vh
    return False


def position_floor(arch, producer, consumer, kind='R', pos=None):
    recs = position_evidence(arch, producer, consumer, kind, pos)
    return max(r[2] for r in recs) if recs else None


_CLASS_RULES = {}    # arch -> (the data() object, its rules): the live object's only


def _class_rules(arch):
    """raw_class_floors[arch] with frozenset root lists, memoized for the live
    data() object only (a memo of every object once held 589 MB)."""
    d = data()
    hit = _CLASS_RULES.get(arch)
    if hit is not None and hit[0] is d:      # the entry pins d: no id reuse
        return hit[1]
    r = tuple((frozenset(x['producers']), frozenset(x.get('consumers', ())),
               x.get('consumer_pipes'), x.get('cycles'), frozenset(x['kinds']))
              for x in d.get('raw_class_floors', {}).get(arch, []))
    _memo_put(_CLASS_RULES, arch, d, r)
    return r


def _memo_put(memo, key, d, value):
    """memo[key] = (d, value), dropping entries of any other data() object."""
    for m in (_CLASS_RULES, _PROVEN_BELOW):
        for k, (old, _v) in list(m.items()):
            if old is not d:
                m.pop(k, None)
    memo[key] = (d, value)


def class_raw_floor(arch, producer, consumer, kind='R'):
    """Class floor ('raw_class_floors'): a RAW from a producer root in a rule's
    list into a consumer root (or consumer pipe) in its list issues >= the
    rule's cycles, for the rule's register kinds, witnessed spelling or not.
    The consumer pipe comes from pipe_class_table; an unknown pipe gets none."""
    rules = _class_rules(canonical_arch(arch))
    if not rules:
        return None
    pr = producer.split('.', 1)[0]
    cr = consumer.split('.', 1)[0]
    best = None
    for prods, cons, pipes, cycles, kinds in rules:
        if kind not in kinds or pr not in prods:
            continue
        if cons:
            v = cycles if cr in cons else None
        else:
            pct = pipe_class_table(arch)
            po = pct.get('pipe_of', {}) if pct else {}
            v = (pipes or {}).get(po.get(consumer) or po.get(cr))
            # an inferred FP64 consumer takes the MAX over its candidate pipes
            for c in _fp64_candidates(arch, consumer, pct):
                w = (pipes or {}).get(c)
                if w is not None and (v is None or w > v):
                    v = w
        if v is not None and (best is None or v > best):
            best = v
    return best


def _pair_base(arch, producer, consumer, kind):
    """The pair record raised by the class floors."""
    base = (raw_evidence(arch, producer, consumer, kind) or {}).get('cycles')
    uc = class_raw_floor(arch, producer, consumer, kind)
    if uc is not None and (base is None or uc > base):
        base = uc
    return base


def raw_floor(arch,producer,consumer,kind='R',pos=None):
    """The pair floor raised by the position tier (``pos`` None: the
    position-blind MAX). A silicon-proven position returns its own word even
    below the pair entry. A read at several positions takes the MAX."""
    base=_pair_base(arch,producer,consumer,kind)
    pf=position_floor(arch,producer,consumer,kind,pos)
    if pf is None:
        return base
    if base is None:
        return pf
    if pf < base and position_proven(arch,producer,consumer,kind,pos):
        return pf
    return max(base,pf)


_PROVEN_BELOW = {}   # arch -> (the data() object, its pairs): the live object's only


def proven_below_pairs(arch):
    """Sig-key triples whose silicon-proven position word sits below the pair
    floor: the only pairs where the base edge asks for the position.
    Memoized per data() object."""
    d = data()
    a = canonical_arch(arch)
    hit = _PROVEN_BELOW.get(a)
    if hit is not None and hit[0] is d:
        return hit[1]
    out = set()
    for key, rec in d.get('position_floors', {}).get(a, {}).items():
        if not rec.get('silicon'):
            continue
        p, c, k, _pd, _cr = key.split('|')
        base = _pair_base(a, p, c, k)
        if base is not None and rec['cycles'] < base:
            out.add((p, c, k))
    out = frozenset(out)
    _memo_put(_PROVEN_BELOW, a, d, out)
    return out


def raw_pair_floor(arch,producer,consumer,kind='R'):
    """The pair record alone, with no position tier. A base edge whose unit a
    later pass floors must not carry the position-blind MAX: F2FP -> STSM at 9
    (the h1 word) on the h3 unit NVIDIA feeds at 5 over-stalled every store
    staircase. The class floors are pair-level laws, so they are included."""
    return _pair_base(arch,producer,consumer,kind)


#: Warp-MMA roots run in order on one tensor pipe, so a wildcard WAW row skips a
#: warp-MMA overwriter. An exact row applies to any writer.
WARP_MMA_ROOTS = frozenset({'HMMA', 'IMMA', 'QMMA', 'OMMA'})


def _dep_row(section,arch,first,writer,wild=True,kind=None):
    """The WAW/WAR law row for sig keys first -> writer: 'FIRST|WRITER', then
    'ROOT.*|WRITER', then 'FIRST|*', then 'ROOT.*|*' (NVIDIA spells
    one root many ways). The narrower row wins; ``wild`` False skips the two
    wildcards. A row's 'kinds' list limits the register kinds it covers;
    ``kind`` None takes any row."""
    t=data().get(section,{}).get(canonical_arch(arch))
    if not t:
        return None
    first='LOP3' if first=='LOP3.LUT' else first
    writer='LOP3' if writer=='LOP3.LUT' else writer
    keys=[first+'|'+writer, first.split('.',1)[0]+'.*|'+writer]
    if wild:
        keys+=[first+'|*',first.split('.',1)[0]+'.*|*']
    for k in keys:
        e=t.get(k)
        if e is not None and (kind is None or 'kinds' not in e or kind in e['kinds']):
            return e
    return None


def war_evidence(arch,reader,writer,kind=None):
    """Measured WAR floor record for reader -> later writer of its source
    ('war_floors', via _dep_row)."""
    return _dep_row('war_floors',arch,reader,writer,kind=kind)


def war_floor(arch,reader,writer,kind=None):
    return (war_evidence(arch,reader,writer,kind) or {}).get('cycles')


def waw_evidence(arch,producer,writer,kind=None):
    """Measured WAW floor record for producer -> later writer of its dest
    ('waw_floors', via _dep_row). A wildcard row skips warp-MMA writers unless
    it says ``mma_overwriters``."""
    mma=writer.split('.',1)[0] in WARP_MMA_ROOTS
    e=_dep_row('waw_floors',arch,producer,writer,not mma,kind)
    if e is None and mma:
        w=_dep_row('waw_floors',arch,producer,writer,True,kind)
        if w is not None and w.get('mma_overwriters'):
            return w
    return e


_WAW_SB_ROOTS = {}   # arch -> (the data() object, its roots): the live object's only


def waw_sb_law_roots(arch):
    """Producer roots whose 'waw_floors' rows say ``bind_scoreboarded`` on
    ``arch``, memoized per data() object."""
    a = canonical_arch(arch)
    d = data()
    got = _WAW_SB_ROOTS.get(a)
    if got is not None and got[0] is d:
        return got[1]
    t = d.get('waw_floors', {}).get(a) or {}
    roots = frozenset(k.split('|', 1)[0].split('.', 1)[0]
                      for k, e in t.items() if e.get('bind_scoreboarded'))
    _WAW_SB_ROOTS[a] = (d, roots)
    return roots


def waw_floor(arch,producer,writer,kind=None):
    return (waw_evidence(arch,producer,writer,kind) or {}).get('cycles')


def dep_law(cls,arch,producer,consumer,kind=None,covered=False):
    """Silicon WAW ('waw') or WAR ('war') floor for the pair and register kind,
    or None; raise-only. Under ``covered`` (a wait covers the window) only a
    'bind_covered' row binds."""
    e=(waw_evidence if cls=='waw' else war_evidence)(arch,producer,consumer,kind)
    if e is None or (covered and not e.get('bind_covered')):
        return None
    return e.get('cycles')


def dep_law_max(cls,arch):
    """The largest WAW/WAR law cycles on ``arch``, or None (the walks' horizon)."""
    t=data().get(cls+'_floors',{}).get(canonical_arch(arch)) or {}
    return max((e['cycles'] for e in t.values() if e.get('cycles') is not None),
               default=None)


def war_evidence_names(arch):
    """The reader names the arch's 'war_floors' rows name (sig key or 'ROOT.*')."""
    t=data().get('war_floors',{}).get(canonical_arch(arch)) or {}
    return frozenset(k.split('|',1)[0] for k in t)


#: Warp-MMA roots whose result time follows the form's shape class (mma_form_class).
MMA_CLASS_ROOTS = frozenset({'HMMA', 'IMMA', 'QMMA', 'BMMA'})
#: The class of a warp-MMA spelling mma_form_class cannot read.
MMA_CLASS_UNKNOWN = 'MMA:?'
#: Element bits of the IMMA / QMMA type tokens (HMMA: TF32 32, else 16; BMMA 1).
_MMA_TYPE_BITS = {'S8': 8, 'U8': 8, 'E4M3': 8, 'E5M2': 8, 'S4': 4, 'U4': 4}
#: Every other token mma_form_class reads, per root; any token outside them (an
#: INVALID encoding, a type it has no width for) makes the spelling 'MMA:?'.
_MMA_TOKENS = {'HMMA': frozenset(('SP', 'F32', 'F16', 'BF16', 'TF32')),
               'IMMA': frozenset(('SP', 'SAT', 'S8', 'U8', 'S4', 'U4')),
               'QMMA': frozenset(('SP', 'REGOFFSET', 'F32', 'F16', 'E4M3', 'E5M2')),
               'BMMA': frozenset(('AND', 'XOR', 'POPC'))}


def mma_form_class(pfs):
    """'MMA:m<M>k<B>' for a warp-MMA full sig: M rows, and B the dense K bytes one
    row of A carries (K x element bits / 8; a sparse .SP form's dense K is half its
    K). 'MMA:?' for a warp-MMA spelling it cannot read; None for any other producer.
    One class spells many ways (.BF16, .SAT, .SP, the type pairs), and on sm_80 /
    sm_89 its D lands at one time: HMMA.16816 / HMMA.1688.TF32 / IMMA.16832 /
    IMMA.16864 / QMMA.16832 / BMMA.168256 are all m16k32."""
    parts = (pfs or '').split('.')
    if parts[0] not in MMA_CLASS_ROOTS:
        return None
    mods = parts[1:]
    shapes = [m for m in mods if m.isdigit()]
    if len(shapes) != 1 or any(m not in _MMA_TOKENS[parts[0]] for m in mods if not m.isdigit()):
        return MMA_CLASS_UNKNOWN
    shape = shapes[0]
    if shape.startswith('168') and len(shape) > 3:
        m, k = 16, int(shape[3:])
    elif shape.startswith('88') and len(shape) > 2:
        m, k = 8, int(shape[2:])
    else:
        return MMA_CLASS_UNKNOWN
    if parts[0] == 'HMMA':
        bits = 32 if 'TF32' in mods else 16
    elif parts[0] == 'BMMA':
        bits = 1
    else:
        bits = max((_MMA_TYPE_BITS[t] for t in mods if t in _MMA_TYPE_BITS), default=None)
        if bits is None:
            return MMA_CLASS_UNKNOWN
    if 'SP' in mods:
        k //= 2
    return 'MMA:m%dk%d' % (m, k * bits // 8)


def _prod_rows(arch, pfs):
    """The raw_prod_floors rows that may cover producer ``pfs``: its full-sig row, and
    for a warp-MMA its form class's row (mma_form_class), else the arch's 'MMA:?'."""
    t=data().get('raw_prod_floors',{}).get(canonical_arch(arch))
    if not t or not pfs:
        return []
    rows=[t[pfs]] if pfs in t else []
    mc=mma_form_class(pfs)
    if mc is not None:
        c=t.get(mc) or t.get(MMA_CLASS_UNKNOWN)
        if c is not None:
            rows.append(c)
    return rows


def _prod_covers(arch, e, kind, consumer):
    """True when row ``e`` covers register kind ``kind`` and ``consumer``'s pipe."""
    if not (kind is None or 'kinds' not in e or kind in e['kinds']):
        return False
    cps=e.get('consumer_pipes')
    if cps is not None and consumer:
        pipe=pipe_of(arch,consumer)
        # an inferred FP64 consumer leaves the row only when no candidate pipe is in scope
        if pipe is not None and pipe not in cps and not any(
                c in cps for c in _fp64_candidates(arch, consumer)):
            return False
    return True


def _prod_value(arch, e, consumer):
    """Row ``e``'s cycles; ``consumer_pipe_cycles`` {pipe: cycles} gives a consumer on
    a listed pipe its own value (ptxas spaces a warp-MMA's D 23 to the LSU, 24 to the
    datapath on sm_80 / sm_89). A consumer whose pipe is unknown or ambiguous (an
    inferred FP64 form), or no consumer, takes the MAX."""
    v=e.get('cycles')
    pc=e.get('consumer_pipe_cycles')
    if not pc:
        return v
    pipe=pipe_of(arch,consumer) if consumer else None
    if pipe is None or _fp64_candidates(arch,consumer):
        return max([x for x in [v,*pc.values()] if x is not None])
    return pc.get(pipe,v)


def raw_prod_evidence(arch,pfs,kind=None,consumer=None):
    """Measured RAW floor for every consumer of the producer with full sig
    ``pfs`` ('raw_prod_floors'), if the row covers ``kind``. Keyed by full sig
    because one sig key spells forms with different result times (CS2R pair vs
    CS2R.32). A warp-MMA also takes its form class's row (mma_form_class),
    else the arch's 'MMA:?' row when it has class rows, so an unlisted spelling
    never falls back to the cap; of a full-sig row and a class row the higher
    binds (both are floors). ``consumer_pipes`` scopes a row to consumer pipes;
    an unknown consumer pipe takes the row."""
    best, bv = None, None
    for e in _prod_rows(arch, pfs):
        if not _prod_covers(arch, e, kind, consumer):
            continue
        v=_prod_value(arch, e, consumer)
        if best is None or (v is not None and (bv is None or v > bv)):
            best, bv = e, v
    return best


def raw_prod_floor(arch,pfs,kind=None,consumer=None):
    """The binding row's value for ``consumer`` (_prod_value), or None."""
    e=raw_prod_evidence(arch,pfs,kind,consumer)
    return None if e is None else _prod_value(arch, e, consumer)


def raw_prod_any(arch):
    """True when the arch has at least one raw_prod_floors row."""
    return bool(data().get('raw_prod_floors',{}).get(canonical_arch(arch)))


def raw_law(arch,producer,consumer,kind='R',pos=None,pfs=None):
    """raw_floor raised by the producer's full-sig floor (``pfs`` None: none)."""
    v=raw_floor(arch,producer,consumer,kind,pos)
    p=raw_prod_floor(arch,pfs,kind,consumer)
    return v if p is None or (v is not None and v>=p) else p


def dep_lowered_evidence(cls, arch, pfs, cfs):
    """The lowered WAW ('waw_lowered') or WAR ('war_lowered') record for an
    exact full-sig pair, or None. It applies to the dependency edge too."""
    return data().get(cls + '_lowered', {}).get(canonical_arch(arch), {}).get(
        pfs + '|' + cfs)


def dep_lowered_floor(cls, arch, pfs, cfs):
    return (dep_lowered_evidence(cls, arch, pfs, cfs) or {}).get('cycles')


def dep_lowered_any(arch):
    """True when the arch has at least one lowered WAW or WAR record."""
    a = canonical_arch(arch)
    d = data()
    return bool(d.get('waw_lowered', {}).get(a) or d.get('war_lowered', {}).get(a))


# Pipe-class extrapolation: an unknown pair takes its class floor (producer
# pipe, consumer pipe, role-kind), the MAX of every evidenced pair's position
# minimum, instead of the structural cap. 'pipe_class_floors[arch]' carries
# its pipe map ('pipe_of'), the modifier-sensitive sig keys it excludes and
# the classes (the silicon_rules producer position.py).

def pipe_class_table(arch):
    return data().get('pipe_class_floors', {}).get(canonical_arch(arch))


def pipe_of(arch, sig):
    """The pipe of sig key ``sig`` (sig key, then root), or None."""
    t = pipe_class_table(arch)
    return _label(t.get('pipe_of', {}) if t else {}, sig)


def _label(po, sig):
    """The label pipe map ``po`` gives ``sig``, a sig key or a full sig: its own entry, else its
    sig key's (a full sig names modifiers the map does not), else its root's; None when it has
    none. A modifier key's label is the form's own pipe: F2F.F64 is pipe_fp64 where its root
    F2F is pipe_xu."""
    got = po.get(sig)
    if got is None:
        parts = sig.split('.')
        if len(parts) > 2:
            from analyze_deps import sig_key
            got = po.get(sig_key(None, parts[0], parts[1:]))
        got = got or po.get(parts[0])
    return got





_TYPE64 = frozenset(("F64", "U64", "S64"))


def fp64_inferred_key(arch, sig, t=None):
    """The catalog key of ``sig`` in the arch's inferred FP64 set, or None. A
    measured entry covers only its own spelling; another 64-bit spelling of a
    root with inferred forms counts as inferred (fail closed)."""
    t = pipe_class_table(arch) if t is None else t
    inf = t.get('fp64_inferred') if t else None
    if not inf:
        return None
    po = t.get('pipe_of', {})
    parts = sig.split('.')
    k = None
    for n in range(len(parts), 0, -1):
        c = '.'.join(parts[:n])
        if c in inf:
            return c
        if c in po:
            k = c
            break
    root = parts[0]
    if k != sig and _TYPE64 & set(parts[1:]) \
            and any(x.split('.', 1)[0] == root for x in inf):
        return sig
    return None


def _fp64_candidates(arch, sig, t=None):
    """Candidate pipes of an inferred FP64 sig key, () otherwise."""
    t = pipe_class_table(arch) if t is None else t
    k = fp64_inferred_key(arch, sig, t)
    if k is None:
        return ()
    inf = t['fp64_inferred']
    if k in inf:
        return tuple(inf[k])
    root = k.split('.', 1)[0]
    return tuple(sorted({c for x, cs in inf.items() if x.split('.', 1)[0] == root for c in cs}))


def pipe_candidates(arch, sig, t=None):
    """The pipes a class lookup charges ``sig``: an inferred FP64 form's candidate pipes, else its
    own label (``_label``, as pipe_of reads it) and, where its root's label differs, that too, so
    a lookup takes the MAX over both (sched-floors-07: F2F.F64 is pipe_fp64 where F2F is
    pipe_xu). The census pools a form's windows under its root's label (position.pipe_of), so
    its root's classes hold the form's NVIDIA spacing while its own label names the pipe it
    runs on, and neither alone speaks for it. () when the label is unknown."""
    t = pipe_class_table(arch) if t is None else t
    if not t:
        return ()
    po = t.get('pipe_of', {})
    label = _label(po, sig)
    if not label:
        return ()
    root = po.get(sig.split('.', 1)[0])
    return _fp64_candidates(arch, sig, t) or tuple(sorted({label, root or label}))


# Modifiers that move a form's timing away from its root's. A sig key is
# 'sensitive' when it carries one or is a dual-register producer
# (FFMA2/FADD2/FMUL2). Shared by position.py and the reader below.
SENSITIVE_MODS = frozenset({"WIDE", "HI", "X", "64", "128", "S64", "U64", "F64"})


def is_modded(sig):
    return any(m in SENSITIVE_MODS for m in sig.split(".")[1:])


def class_blind(t, sig):
    """Do the pipe classes of table ``t`` not speak for ``sig``'s timing? True for a form the
    census found sensitive (``t``'s 'sensitive' list) and, by structure, for every form carrying
    a modifier that moves its timing from its root's (``is_modded``): the list names only the
    forms the census saw, so a form it never saw would otherwise take its root pipe's class
    (sched-floors-02: IADD.64's high half into IMAD took alu > fmaheavy's 5, silicon 6)."""
    return sig in t.get('sensitive', ()) or is_modded(sig)


_LATER_REG = re.compile(r'h([1-9]\d*)$')


def later_register(unit):
    """Does a producer's destination unit ``unit`` ("d0h1") name a later register of a
    multi-register result, such as a dual-register producer's high half? Such a register is
    written later than the first, whose timing is what a pipe class pools."""
    return bool(_LATER_REG.search(str(unit or '')))


#: the modifiers of a 64-bit form, whose ends the timing law bounds (forward.wide_bound; the
#: law's resolve._WIDE)
_WIDE_MODS = frozenset({"64", "U64", "S64"})


def law_wide_bound(arch):
    """The timing law's bound for a 64-bit end on ``arch`` (forward.wide_bound), or None where the
    law has none."""
    import stall_laws


    entry = stall_laws._timing_resolve().law()['archs'].get(canonical_arch(arch)) or {}
    fw = entry.get('forward') or {}
    w = fw.get('wide_bound')
    v = w.get('value') if isinstance(w, dict) else w
    return v if isinstance(v, int) and not isinstance(v, bool) else None


# LSU consumers split their classes by operand role: ptxas keeps a sub-word
# store's address 10 cycles behind its ALU producer on sm_103a and its data 5.
ROLE_SPLIT_PIPES = ('pipe_lsu',)
# Operand contexts: 'A' address, 'D' datapath. Any other context keeps the
# pooled class, so the split never guesses a role.
ROLE_CTX = {'A': 'A', 'D': 'D'}


def class_role_kind(consumer_pipe, kr, crole):
    """The role-split class kind ('R.A', 'UR.D', ...) for an LSU consumer, or None."""
    if kr not in ('R', 'UR') or consumer_pipe not in ROLE_SPLIT_PIPES:
        return None
    ctx = ROLE_CTX.get((crole or '')[:1])
    return kr + '.' + ctx if ctx else None


def pipe_class_floor(arch, producer_sig, consumer_sig, kr, crole=None, pdest=None):
    """Class floor for producer_sig -> consumer_sig on role-kind ``kr``, or
    None (keep the cap) when the table is absent, a pipe unknown, or the
    classes do not speak for the read: a side the census found sensitive, a
    side carrying a timing modifier (``class_blind``), or a read of a later
    register of a multi-register result (``later_register`` of the
    producer's destination unit ``pdest``). Of those, a read
    the census never listed that has a 64-bit form (64 / U64 / S64) and no
    other timing modifier takes the larger of its pipes' class and the
    timing law's bound for either half of a 64-bit end (``law_wide_bound``),
    where the law has one, and one whose exact position silicon measured
    (``position_proven``) keeps its class, which that measurement then
    raises (``raw_floor``). An LSU consumer at a known ``crole`` takes its
    role class. A read at several positions takes the MAX, or None when any
    has none. ``pipe_class_raise`` gives what a read this answers None
    for is still raised to."""
    us = _units(crole)
    if us:
        vals = [pipe_class_floor(arch, producer_sig, consumer_sig, kr, u, pdest) for u in us]
        return None if any(v is None for v in vals) else max(vals)
    t = pipe_class_table(arch)
    if not t:
        return None
    producer_sig = 'LOP3' if producer_sig == 'LOP3.LUT' else producer_sig
    consumer_sig = 'LOP3' if consumer_sig == 'LOP3.LUT' else consumer_sig
    sens = t.get('sensitive', ())
    # The class replaces the cap, so it may lower it; pipe_class_bound raises
    # it where the forwarding latency is proven.
    if producer_sig in sens or consumer_sig in sens:
        return None
    wide = None
    if class_blind(t, producer_sig) or class_blind(t, consumer_sig) or later_register(pdest):
        wide = _wide_bound(arch, producer_sig, consumer_sig)
        if wide is None and not (pdest and crole and position_proven(
                arch, producer_sig, consumer_sig, kr.split('.', 1)[0], (pdest, crole))):
            return None
    v = _class_value(arch, t, producer_sig, consumer_sig, kr, crole)
    return v if v is None or wide is None else max(v, wide)


def pipe_class_raise(arch, producer_sig, consumer_sig, kr, crole=None, pdest=None):
    """What a read ``pipe_class_floor`` answers None for is still raised to: the MAX of its
    pipes' classes that exist, over its positions and the pipes it is charged, and for a 64-bit
    form the timing law's bound for a 64-bit end; None when it has none, or when a side is on
    the census's sensitive list, which keeps its estimate as it always has. Such a read is left
    out of the classes by structure alone (sched-floors-02): they no longer replace its
    estimate, so they never lower it, and it never drops below the class it took before."""
    us = _units(crole)
    if us:
        vals = [pipe_class_raise(arch, producer_sig, consumer_sig, kr, u, pdest) for u in us]
        vals = [v for v in vals if v is not None]
        return max(vals) if vals else None
    t = pipe_class_table(arch)
    if not t:
        return None
    producer_sig = 'LOP3' if producer_sig == 'LOP3.LUT' else producer_sig
    consumer_sig = 'LOP3' if consumer_sig == 'LOP3.LUT' else consumer_sig
    sens = t.get('sensitive', ())
    if producer_sig in sens or consumer_sig in sens:
        return None
    vals = [_class_value(arch, t, producer_sig, consumer_sig, kr, crole, every=False),
            _wide_bound(arch, producer_sig, consumer_sig)]
    vals = [v for v in vals if v is not None]
    return max(vals) if vals else None


def _wide_bound(arch, producer_sig, consumer_sig):
    """The law's bound for a 64-bit end when a side is a 64-bit form and neither carries another
    timing modifier, else None."""
    mods = set(producer_sig.split('.')[1:]) | set(consumer_sig.split('.')[1:])
    if mods & _WIDE_MODS and not mods & (SENSITIVE_MODS - _WIDE_MODS):
        return law_wide_bound(arch)
    return None


def _class_value(arch, t, producer_sig, consumer_sig, kr, crole, every=True):
    """The MAX of the classes of every candidate pipe pair (a side charged several pipes takes
    the MAX over them), None when ``every`` and any is missing, or when none exists."""
    pps = pipe_candidates(arch, producer_sig, t)
    cps = pipe_candidates(arch, consumer_sig, t)
    v = None
    for pp in pps:
        for cp in cps:
            w = _class_cycles(t, pp, cp, kr, crole)
            if w is None:
                if every:
                    return None
                continue
            if v is None or w > v:
                v = w
    return v


def _class_cycles(t, pp, cp, kr, crole):
    classes = t.get('classes', {})
    rec = None
    rk = class_role_kind(cp, kr, crole)
    if rk is not None:
        rec = classes.get('%s>%s|%s' % (pp, cp, rk))
    if rec is None:
        rec = classes.get('%s>%s|%s' % (pp, cp, kr))
    return rec['cycles'] if rec else None


# Register crossings whose class value is a forwarding latency every member
# pays (Blackwell datacenter: alu > fma, alu > fmaheavy, fma > alu,
# fmaheavy > alu, all 5 over tens of thousands of clean windows and silicon
# flips). Not a bound: same-pipe MAXes, LSU/XU/fp64/tensor/predicate classes
# (consumer conventions), and the older arches' HFMA2/HADD2 templates. A
# later-collected operand is faster (IMAD.WIDE's high addend: 3), so silicon
# position records of the crossing win where they exist.
BOUND_CROSSINGS = {
    arch: frozenset((("pipe_alu", "pipe_fma"), ("pipe_alu", "pipe_fmaheavy"),
                     ("pipe_fma", "pipe_alu"), ("pipe_fmaheavy", "pipe_alu")))
    for arch in ("sm_100a", "sm_103a")}


def pipe_class_bound(arch, producer_sig, consumer_sig, kr, crole=None,
                     pdest=None):
    'Raise-only bound for a pair on a proven forwarding crossing\n    (BOUND_CROSSINGS), or None.'
    us = _units(crole)
    if us:
        vals = [pipe_class_bound(arch, producer_sig, consumer_sig, kr, u, pdest) for u in us]
        vals = [v for v in vals if v is not None]
        return max(vals) if vals else None
    t = pipe_class_table(arch)
    if not t:
        return None
    producer_sig = 'LOP3' if producer_sig == 'LOP3.LUT' else producer_sig
    consumer_sig = 'LOP3' if consumer_sig == 'LOP3.LUT' else consumer_sig
    pps = pipe_candidates(arch, producer_sig, t)
    cps = pipe_candidates(arch, consumer_sig, t)
    best = None
    crossings = BOUND_CROSSINGS.get(arch)
    if kr == 'R' and crossings:
        po = t.get('pipe_of', {})
        for pp in pps:
            for cp in cps:
                if (pp, cp) not in crossings:
                    continue
                v = _class_cycles(t, pp, cp, kr, crole)
                if v is not None and crole is not None and pdest is not None:
                    pv = _proven_position_bound(arch, po, pp, cp, producer_sig,
                                                consumer_sig, kr, (pdest, crole))
                    if pv is not None and pv < v:
                        v = pv
                if v is not None and (best is None or v > best):
                    best = v
    if fp64_inferred_key(arch, producer_sig, t) is not None \
            or fp64_inferred_key(arch, consumer_sig, t) is not None:
        # an inferred FP64 side: every candidate class that exists raises it
        for pp in pps:
            for cp in cps:
                v = _class_cycles(t, pp, cp, kr, crole)
                if v is not None and (best is None or v > best):
                    best = v
    return best


def _proven_position_bound(arch, po, pp, cp, producer_sig, consumer_sig,
                           kr, pos):
    """MAX over the silicon-proven position records of this crossing matching
    ``pos``, or None."""
    pd, cr = pos
    by_c, by_p = _proven_position_sides(canonical_arch(arch))
    vals = [cyc for p, rpd, rcr, cyc in by_c.get((consumer_sig, kr), ())
            if po.get(p.split('.', 1)[0]) == pp
            and _pos_match(rpd, pd) and _pos_match(rcr, cr)]
    vals += [cyc for c, rpd, rcr, cyc in by_p.get((producer_sig, kr), ())
             if po.get(c.split('.', 1)[0]) == cp
             and _pos_match(rpd, pd) and _pos_match(rcr, cr)]
    return max(vals) if vals else None


@lru_cache(maxsize=None)
def _proven_position_sides(arch):
    """Silicon-proven position records keyed by (consumer, kind) and by
    (producer, kind); position-blind "*" records are left out."""
    by_c, by_p = {}, {}
    for (p, c, k), recs in position_index(arch).items():
        for pd, cr, cyc, sil in recs:
            if sil and pd != '*' and cr != '*':
                by_c.setdefault((c, k), []).append((p, pd, cr, cyc))
                by_p.setdefault((p, k), []).append((c, pd, cr, cyc))
    return by_c, by_p


class IssueFloors:
    'IssueFloors.'
    __slots__ = ("default", "floors", "exempt", "exempt_pipes", "max", "brk")

    def __init__(self, t):
        self.default = t.get('default', 0)
        self.floors = dict(t.get('floors', {}))
        self.exempt = frozenset(t.get('exempt', ()))
        self.exempt_pipes = frozenset(t.get('exempt_pipes', ()))
        self.max = max([self.default] + list(self.floors.values()))
        # ``break``: what a flow break pays (ptxas's own minimum where recorded)
        self.brk = min(self.max, t['break']) if 'break' in t else self.max

    def floor_for(self, root):
        f = self.floors.get(root)
        if f is not None:
            return f
        if root in self.exempt:
            return 0
        if self.exempt_pipes:
            from analyze_deps import pipe_of  # the per-arch pipes table
            if pipe_of(root) in self.exempt_pipes:
                return 0
        return self.default


def alloc_floor(arch, root, nroot, mode='safe'):
    """NVIDIA's clean-window minimum stall for `root` before a
    barrier-allocating `nroot` ('alloc_floors'), or None. The caller clamps
    predict_stall's class value (3) to it; `mode='off'` disables that."""
    if mode == 'off':
        return None
    e = data().get('alloc_floors', {}).get(canonical_arch(arch), {}).get(
        root + '|' + nroot)
    return e.get('cycles') if e else None


#: An arch with no issue-floor table keeps the
#: BAR.SYNC release floor of 6, as every measured table has it; never no floor.
_FALLBACK_ISSUE_FLOORS = {
    "BAR": {"default": 6, "floors": {}, "exempt": [], "break": 6,
            "exempt_pipes": ["pipe_alu", "pipe_fma", "pipe_fmaheavy"],
            "evidence": "Fail-closed default for an arch with no issue-floor table"}}


def _issue_table(arch):
    t = data().get('issue_floors', {})
    a = canonical_arch(arch)
    return t[a] if a in t else _FALLBACK_ISSUE_FLOORS


def issue_floor_producers(arch):
    """Every producer key (root or full mnemonic) with an issue-floor table on
    `arch`, or the fail-closed BAR default."""
    return frozenset(_issue_table(arch).keys())


def issue_floors(arch, producer):
    """IssueFloors for `producer` on `arch` (empty: default 0, max 0)."""
    return IssueFloors(_issue_table(arch).get(producer) or {})

import os as _os


def _war_candidates_opt_in():
    """True when the opt-in, not silicon-proven ``war_elision_candidates`` apply."""
    return _os.environ.get("SASS_WAR_ELISION_CANDIDATES", "") not in ("", "0")


def war_elision_table(arch, include_candidates=None):
    """The ``war_elision`` table for ``arch``: {(reader root, overwriter root):
    cycles}. An overwriter that issues at least that late needs neither the
    reader's read barrier nor a wait. verify_barriers S4 and the generator both
    read it. Candidates (fewer than 30 sites, not silicon-proven) join only
    with ``include_candidates`` or SASS_WAR_ELISION_CANDIDATES."""
    if include_candidates is None:
        include_candidates = _war_candidates_opt_in()
    d = data()
    canon = canonical_arch(arch)
    out = {}
    for section in ('war_elision', 'war_elision_candidates') if include_candidates else ('war_elision',):
        for k, v in d.get(section, {}).get(canon, {}).items():
            if '|' not in k:
                continue
            a, b = k.split('|', 1)
            out[(a, b)] = int(v['cycles'])
    return out


def war_elision(arch, reader, overwriter, include_candidates=None):
    """Elision distance for ``reader`` -> ``overwriter``, or None (never elide)."""
    return war_elision_table(arch, include_candidates).get((reader, overwriter))


# Class equivalence: 'class_equivalence[arch]["members"]' maps a proven member
# (same fixed-latency pipe and read/write shape, RAW/WAR/WAW flips measured
# equal on silicon) to its class representative; 'conflicts' holds members
# that differed, with their own flips. Written only by the silicon_rules
# producer's classeq.py (sass-isa/factory/producers/silicon_rules/).

def fast_pipes(arch):
    'The ``fast_pipes`` section for ``arch`` (exact_fast, sass_sched/fast.py):\n    {pipe: {"members", "pairs", "intervals", "unsettled", "min_spacing",\n    "evidence"}} for pipes whose back-to-back issue is silicon-proven per\n    member; {} when none.'
    t = data().get('fast_pipes', {}).get(canonical_arch(arch), {})
    return {k: v for k, v in t.items() if isinstance(v, dict) and not k.startswith('_')}


def class_equivalence_table(arch):
    return data().get('class_equivalence', {}).get(canonical_arch(arch)) or {}


def class_representative(arch, sig):
    """(representative sig key, full sig) for a proven member, else None."""
    sig = 'LOP3' if sig == 'LOP3.LUT' else sig
    e = class_equivalence_table(arch).get('members', {}).get(sig)
    if not e:
        return None
    return e['representative'], e.get('representative_full') or e['representative']


def class_conflict(arch, sig):
    """The measured {'raw', 'war', 'waw'} flips of a conflicting member, else None."""
    sig = 'LOP3' if sig == 'LOP3.LUT' else sig
    e = class_equivalence_table(arch).get('conflicts', {}).get(sig)
    return e.get('measured') if e else None

















_WIDE_RULES = ("wide_bound", "wide_producer")


def law_class_rule(rule):
    return ":".join(rule.split(":")[:2]) if rule and rule.startswith("pair:") else (rule or "?")


def _wide_root(rule, pfs, cfs):
    if rule not in _WIDE_RULES:
        return ()
    pw = bool(_WIDE_MODS & set(pfs.split(".")[1:]))
    cw = bool(_WIDE_MODS & set(cfs.split(".")[1:]))
    proot, croot = pfs.split(".", 1)[0], cfs.split(".", 1)[0]
    if cw and not pw:
        return ("consumer", croot)
    if pw and not cw:
        return ("producer", proot)
    return ("both" if pw else "hi", proot, croot)


def _law_end(arch, fs, t):
    """One end of a law class: the full form ``fs`` when the pipe classes do not speak for its
    sig key (``class_blind``: the census's sensitive list or a timing modifier) or when it has no
    single known pipe (two candidates, or none), else its one known pipe."""
    pipes = pipe_candidates(arch, fs, t)
    if len(pipes) != 1:
        return fs
    from analyze_deps import sig_key
    parts = fs.split(".")
    return fs if class_blind(t, sig_key(None, parts[0], parts[1:])) else pipes[0]


def law_class_key(arch, rule, value, pfs, cfs, kr, prole, crole=None, t=None):
    """The class of an inferred law answer, as law_class_floors spells it, or None when the read
    has no class: no producer role ``prole`` (the destination half, "d0h1"), or no pipe table.
    ``crole`` None is the class without the operand position. ``t`` is the
    arch's pipe_class_floors table the ends come from (default: the shipped file's), so the
    producer keys a table it is building by that table's own pipe map."""
    t = pipe_class_table(arch) if t is None else t
    if prole is None or not t:
        return None
    pe, ce = _law_end(arch, pfs, t), _law_end(arch, cfs, t)
    parts = [law_class_rule(rule), str(value), pe + ">" + ce, kr, str(prole)]
    if crole is not None:
        parts.append(str(crole))
    return "|".join(parts + list(_wide_root(law_class_rule(rule), pfs, cfs)))







LAW_CLASS_LAYERS = ("", "_campaign")


def law_class_floor(arch, rule, value, pfs, cfs, kr, prole, crole, law_sha=None, layer=""):
    """NVIDIA's pooled clean minimum for the class of this inferred law answer: the class at
    the read's operand position, else the class without it, else None (the read has no class,
    too few clean windows, no table, or a table built from another timing law than
    ``law_sha``). A held class (a drop no silicon check on its arch has cleared
    yet) answers None, so the law's value stands, and a held position never falls
    through to its coarser class, which a release may have cleared alone. ``layer`` names the
    table (LAW_CLASS_LAYERS)."""
    a = canonical_arch(arch)
    d = data()
    meta = d.get('law_class_floors_meta', {}).get(a)
    t = d.get('law_class_floors' + layer, {}).get(a)
    if not t or not meta or (law_sha is not None and meta.get('law_sha') != law_sha):
        return None
    fine = law_class_key(a, rule, value, pfs, cfs, kr, prole, crole)
    if fine is None:
        return None
    e = t.get(fine)
    if e is None and crole is not None:
        e = t.get(law_class_key(a, rule, value, pfs, cfs, kr, prole))
    return None if e is None or e.get('held') else e['cycles']


def law_read_figure(arch, pfs, cfs, kr, prole, crole, law_sha=None, layer=""):
    "NVIDIA's own figure for this exact read at operand position ``crole`` (law_read_figures:\n    the smallest spacing with min(3, n) of its clean windows at or below it, from the position\n    census, else from the floor mine where the census has no window of the read there), which a\n    class never lowers the read's inferred answer below, and without which it does not lower it."
    if prole is None or crole is None:
        return None
    a = canonical_arch(arch)
    d = data()
    meta = d.get('law_class_floors_meta', {}).get(a)
    t = d.get('law_read_figures' + layer, {}).get(a)
    if not t or not meta or (law_sha is not None and meta.get('law_sha') != law_sha):
        return None
    f = t.get("|".join((pfs, cfs, kr, str(prole), str(crole))))
    if f is not None or layer:
        return f


    read = "|".join((pfs, cfs, kr)) + "|"
    known = [v for k, v in t.items() if v is not None and k.startswith(read)]
    return max(known) if known else None
