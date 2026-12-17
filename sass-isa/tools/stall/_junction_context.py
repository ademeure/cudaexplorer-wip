"""Prepared metadata for stock, unpruned junction walks.

Only canonical row and scoreboard facts live here. Each invocation supplies its
own timeline, focus, active rows, records and floor-query memo.
"""
from dataclasses import dataclass
import floor_queries
import hardware_timing as _hardware
import predict_stall as _predictor
import stall_floors as _floor_rules
import verify_barriers as _queues
from sass_sched import barriers as _barriers
from sass_sched import barrier_rules as _barrier_rules
import verify_schedule as _reference
from verify_schedule import (
    GuardMasks,
    _ALWAYS,
    _MemoChain,
    _dep_floor,
    _kind,
    _raw_floor,
    _unsafe_rows,
    async_read_rows,
    cover_tokens,
    earlier_horizon,
    earlier_reader_rows,
    earlier_war_cap,
    earlier_war_floor,
    guard_may_skip,
    guard_only_reg,
    guard_reg_of,
    issue_floor_producers,
    issue_floors,
    low_reg,
    path_edges,
    roles_cached,
    roles_rows_cached,
    raise_to,
    sb_law_pdest,
    sb_raw_law,
    sb_waw_law,
    war_kind,
    write_count,
    xu_order_rows,
)


@dataclass(frozen=True, slots=True)
class Context:
    native: dict
    roles: tuple
    row_facts: tuple = ()
    law: object = None
    callback_texts: tuple = ()
    role_state: object = None


def _row_facts(arch, texts, metas):
    chain=True
    gds = gonly = low_w = cq = cqs = crq = crqs = crqr = crqg = nosb = cwr = cwo = None
    xrd, xor_ = None, []
    skips = [guard_may_skip(t) for t in texts]
    e_late, e_bind, e_grd = earlier_reader_rows(arch, metas, texts)
    e_cap = earlier_war_cap()
    hz = earlier_horizon(arch, e_cap)
    if chain is not None:
        gds = [guard_reg_of(t) for t in texts]
        gonly = [guard_only_reg(t) for t in texts]
        low_w = [low_reg(m[1]) for m in metas]
        cq, cqs, crq, crqs, crqr, crqg, nosb, cwr, cwo = cover_tokens(arch, texts, metas)
        xrd, xor_ = xu_order_rows(arch, texts)
    from sass_sched.barriers import raw_law_producer, waw_law_producer
    rawnb = [raw_law_producer(arch, m[3]) for m in metas]
    wawnb = [waw_law_producer(arch, m[3]) for m in metas]
    roles = roles_rows_cached(texts, reader=roles_cached)
    return (gds, gonly, low_w, cq, cqs, crq, crqs, crqr, crqg, nosb, cwr, cwo,
            xrd, xor_, skips, e_late, e_bind, e_grd, e_cap, hz, rawnb, wawnb, roles)

def prepare(arch,metas,addrs,stalls,ctrls,full_sig,floors,texts,
                 with_prod=False,with_route=False,ldgsts_fill=True,contract_guard=False,
                 *, prepared=None):
    from stall_rows import FOCUS_ROW,FOCUS_CHECK_SPACING,SOURCE_WINDOW,UNPRUNED_WINDOWS
    import barrier_flow, predict_stall as _ps
    import query_reads
    from predict_stall import _memo_arg
    n=len(metas);focus=FOCUS_ROW.get();check_spacing=FOCUS_CHECK_SPACING.get()
    source_window=SOURCE_WINDOW.get()
    # This constructor is admitted only by the pure stock UNPRUNED native path.
    assert _MemoChain.fits(floors,None) and UNPRUNED_WINDOWS.get()
    chain=_MemoChain(floors,scoped=False);base=chain
    unsafe=None
    position_aware=getattr(chain,'position_aware',False)
    waw_regs=getattr(chain,'waw_regs',False)
    facts=_row_facts(arch,texts,metas) if prepared is None else prepared[0]
    (gds,gonly,low_w,cq,cqs,crq,crqs,crqr,crqg,nosb,cwr,cwo,
     xrd,xor_,skips,e_late,e_bind,e_grd,e_cap,hz,rawnb,wawnb,roles)=facts
    asy = async_read_rows(texts, roles)
    war_roles = chain.war_read_roles(arch, full_sig, roles) if getattr(chain, "war_role_falls", None) else {}
    _lawf=None
    if position_aware and _ps._call_state().LAW_CLAMP:
        import hardware_timing
        _lawf=hardware_timing.law_floors(arch)
    descriptions={}
    raw_consumers, raw_producers, dep_consumers, dep_producers = {}, {}, {}, {}
    plain_arguments = {}
    law_token = barrier_flow._Snap((_lawf,))
    missing = object()

    def direct_lookup(kind, pa, ca, kd, clean, ch, role=False):
        if (query_reads._ACTIVE.get() or role or (ch is not None and ch is not chain)
                or plain_arguments.get(id(pa)) is not pa
                or plain_arguments.get(id(ca)) is not ca
                or type(kd) is not str or type(clean) not in (bool, int)):
            return None, missing
        key = (kind, arch, law_token, position_aware, waw_regs, pa, ca, kd, clean)
        return key, chain._memo.get(key, missing)

    def direct_store(key, value):
        if key is not None:
            if len(chain._memo) >= 16384:
                chain._memo.pop(next(iter(chain._memo)))
            chain._memo[key] = value
        return value

    def remember(table, key, value):
        if len(table) >= 4096:
            table.pop(next(iter(table)))
        table[key] = value
        if all(type(v) in (str, int, bool, type(None)) for v in value):
            if len(plain_arguments) >= 8192:
                plain_arguments.pop(next(iter(plain_arguments)))
            plain_arguments[id(value)] = value
        return value
    _ifp=issue_floor_producers(arch)
    _ift={k:issue_floors(arch,k) for k in _ifp}
    pe=path_edges(metas,texts,addrs) if prepared is None else prepared[1]
    gm=(GuardMasks(texts,metas,5,land=(d for _s,d in pe.je[0]))
        if prepared is None else prepared[2])

    def _sb_ca(r, c):
            kd_ = _kind(r)
            if kd_ not in ("P", "UP"):
                kr_ = kd_
            elif r == guard_reg_of(texts[c]):
                kr_ = kd_ + (".G" if r == guard_only_reg(texts[c]) else ".GD")
            else:
                kr_ = kd_ + ".D"
            return (full_sig[c], kr_)
    def _sb_pa(p, r):
            return (full_sig[p], sb_law_pdest(texts[p], r))
    def _sb_from(pa, ca):
            if ca[1].endswith(".GD"):
                kd_ = ca[1][:-3]
                return raise_to(sb_raw_law(arch, pa[0], ca[0], kd_ + ".G", pa[1]),
                                sb_raw_law(arch, pa[0], ca[0], kd_ + ".D", pa[1]))
            return sb_raw_law(arch, pa[0], ca[0], ca[1], pa[1])
    def _sb_law(p, c, r):
            return _sb_from(_sb_pa(p, r), _sb_ca(r, c))
    def _sbw_pa(p):
            return (full_sig[p],)
    def _sbw_from(pa, kd, ca):
            return sb_waw_law(arch, pa[0], ca[1], kd)
    def _sbw_law(p, c, r):
            return _sbw_from(_sbw_pa(p), _kind(r), _dep_ca("waw", r, c))
    def _half(lw, r):
            lo = None if low_w is None else low_w[lw[5]]
            return 0 if (lo is None or r == lo) else 1
    def _ldesc(c, r, side):
            if _lawf is None:
                return None
            key = (c, r, side)
            if key not in descriptions:
                descriptions[key] = _lawf.describe(texts[c], r, side)
            return descriptions[key]
    fixed_raw = floor_queries.prepare_fixed_raw(
        arch, _unsafe_rows, _lawf, unsafe, with_position=position_aware)

    def _raw_ca(r, c):
            key = r, c
            if key in raw_consumers:
                return raw_consumers[key]
            kd = _kind(r)
            if chain is None:
                kr = None
            elif kd in ("R", "UR"):
                kr = kd
            elif r == gds[c]:
                kr = kd + (".G" if r == gonly[c] else ".GD")
            else:
                kr = kd + ".D"
            return remember(raw_consumers, key,
                    (metas[c][2], kr, full_sig[c], roles[c][1].get(r, "?-1h0"),
                     _ldesc(c, r, "c"), (roles[c], texts[c]) if unsafe is not None else None))
    def _raw_pa(lw, r):
            p = lw[5]
            key = lw[1], lw[2], p, r
            if key in raw_producers:
                return raw_producers[key]
            return remember(raw_producers, key,
                    (lw[1], lw[2], roles[p][0].get(r, "d-1h0"), _half(lw, r), _ldesc(p, r, "p"),
                     (roles[p], texts[p], r) if unsafe is not None else None))
    def _raw_uncached(pa, kd, ca, clean, ch=None):
            if chain is None:
                return _raw_floor(floors, arch, pa[0], kd, ca[0], (pa[2], ca[3]), pa[1], ca[2])
            return fixed_raw((chain if ch is None else ch).raw, pa, kd, ca, clean)
    def _raw_from(pa, kd, ca, clean, ch=None):
            key, value = direct_lookup('junction.raw', pa, ca, kd, clean, ch)
            if value is not missing:
                return value
            return direct_store(key, _raw_uncached(pa, kd, ca, clean, ch))
    def _raw_fl(lw, r, c, clean, ch=None):
            return _raw_from(_raw_pa(lw, r), _kind(r), _raw_ca(r, c), clean, ch)
    def _dep_ca(cls, r, c):
            key = cls, r, c
            if key in dep_consumers:
                return dep_consumers[key]
            return remember(dep_consumers, key, (metas[c][2], full_sig[c],
                    write_count(metas[c][1], r)
                    if cls == "waw" and waw_regs else None,
                    (roles[c], texts[c]) if unsafe is not None else None))
    def _dep_pa(cls, e, r):
            p = e[5]
            key = cls, e[1], e[2], p, r
            if key in dep_producers:
                return dep_producers[key]
            return remember(dep_producers, key, (e[1], e[2], _half(e, r) if cls == "waw" else 0,
                    write_count(metas[p][1], r)
                    if cls == "waw" and waw_regs else None,
                    False, cls == "war" and r in asy[p],
                    war_roles.get((p, r)) if war_roles and cls == "war" else None,
                    (roles[p], texts[p], r) if unsafe is not None else None))
    write_floor, write_order = floor_queries.prepare_fixed_write(
        arch, floors, _dep_floor, _unsafe_rows if unsafe is not None else None, waw_regs, sb_waw_law, raise_to)

    def _order_from(psk, pfs, kd, ck, cfs, clean, ch=None):
        selected = chain if ch is None else ch
        return write_order(None if chain is None else selected.dep, psk, pfs, kd, ck, cfs, clean)

    def _dep_uncached(cls, pa, kd, ca, clean, ch=None, **role):
        selected = chain if ch is None else ch
        return write_floor(None if chain is None else selected.dep, cls, pa, kd, ca, clean,
                           use_position=ch is None, role=role if ch is None else None)

    def _dep_from(cls, pa, kd, ca, clean, ch=None, **role):
            key, value = direct_lookup(('junction.dep', cls), pa, ca, kd, clean, ch, bool(role))
            if value is not missing:
                return value
            return direct_store(key, _dep_uncached(cls, pa, kd, ca, clean, ch, **role))
    def _war_kd(p, r):
            # a WAR against row p's guard read is dep()'s 'P.G' / 'UP.G' (the guard-read
            # class); a dual-use predicate takes max of guard and data WAR (.GD)
            kd = _kind(r)
            if gonly is None or kd not in ("P", "UP"):
                return kd
            if r == gonly[p]:
                return kd + ".G"
            if gds is not None and r == gds[p]:
                return kd + ".GD"
            return kd
    def _warw_fl(p, r, c, clean):
            kd = _war_kd(p, r)
            # a predicate row p reads as guard and operand: the operand read's WAR with its
            # whole role (no fall of an exclusive role applies), raised by the guard read's WAR
            dual = kd.endswith(".GD")
            if dual:
                kd = kd[:-3]
            role = {"role": war_roles[p, r]} if war_roles and (p, r) in war_roles else {}
            fl = chain.dep("war", arch, metas[p][2], metas[c][2], full_sig[p], full_sig[c],
                           clean, kind=kd, **role)
            if dual:
                fl = raise_to(fl, chain.dep("war", arch, metas[p][2], metas[c][2], full_sig[p],
                                            full_sig[c], clean, kind=kd + ".G",
                                            **({"role": "G-1h0"} if role else {})))
            return (raise_to(fl, _order_from(metas[p][2], full_sig[p], kd, metas[c][2],
                                            full_sig[c], clean)) if r in asy[p] else fl)
    def _dep_fl(cls, e, r, c, clean, ch=None, **role):
            return _dep_from(cls, _dep_pa(cls, e, r), _war_kd(e[5], r) if cls == "war" else _kind(r),
                             _dep_ca(cls, r, c), clean, ch, **role)
    def _ewar_pa(e, r):
            return (e[1], e_late[e[5]], e[2] if r in asy[e[5]] else None)
    def _ewar_ca(c):
            return (metas[c][2], full_sig[c])
    def _ewar_from(pa, kd, ca, clean):
            fl = earlier_war_floor(arch, pa[0], ca[0], kd, clean, pa[1], e_cap)
            return (raise_to(fl, _order_from(pa[0], pa[2], kd, ca[0], ca[1], clean))
                    if pa[2] is not None else fl)
    def _ewar_fl(p, r, c, clean):
            return _ewar_from(_ewar_pa((0, metas[p][2], full_sig[p], 7, 0, p, None), r),
                              _kind(r), _ewar_ca(c), clean)

    # Retained earlier-reader windows need the same horizon as the complete verifier.
    writers = {}
    for c, meta in enumerate(metas):
        for r in meta[1]:
            writers.setdefault(r, []).append(c)
    for p, regs in enumerate(asy):
        for r in regs:
            for c in writers.get(r, ()):
                for clean in (True, False):
                    hz = raise_to(hz, _ewar_fl(p, r, c, clean))
    def _pkey(p, r):
            e = (0, metas[p][2], full_sig[p], 7, 0, p, None)
            return (_memo_arg(_raw_pa(e, r)[:-1]), _memo_arg(_dep_pa("waw", e, r)[:-1]),
                    rawnb[p], wawnb[p], _sb_pa(p, r) if rawnb[p] else None)
    def _ckey(cls, r, c):
            if cls == "waw":
                return (_memo_arg(_dep_ca("waw", r, c)[:-1]),)
            return (_memo_arg(_raw_ca(r, c)[:-1]), _sb_ca(r, c))
    def _floor_of(cls, p, r, c, clean):
            e = (0, metas[p][2], full_sig[p], 7, 0, p, None)
            m = (_raw_fl(e, r, c, clean, base) if cls == "raw"
                 else _dep_fl("waw", e, r, c, clean, base))
            if (rawnb if cls == "raw" else wawnb)[p]:
                # The barrier-free window above does not ask the law
                law = (_sb_law if cls == "raw" else _sbw_law)(p, c, r)
                if law is not None and (m is None or law > m):
                    m = law
            return m
    def _native_ctx():
            return {
                "metas": metas, "texts": texts, "ctrls": ctrls, "stalls": stalls,
                "full_sig": full_sig, "gm": gm, "pe": pe, "addrs": addrs,
                "arch": arch, "chain": chain, "cq": cq, "cqs": cqs, "crq": crq,
                "crqs": crqs, "crqr": crqr, "crqg": crqg, "cwr": cwr, "cwo": cwo,
                "xrd": xrd, "xor_": xor_, "nosb": nosb, "rawnb": rawnb,
                "wawnb": wawnb, "_sbw_pa": _sbw_pa, "_sbw_law": _sbw_law,
                "e_bind": e_bind, "e_grd": e_grd, "e_late": e_late,
                "e_cap": e_cap, "skips": skips, "hz": hz, "_ifp": _ifp,
                "_ift": _ift, "_raw_pa": _raw_pa, "_raw_ca": _raw_ca,
                "_dep_pa": _dep_pa, "_dep_ca": _dep_ca, "_sb_pa": _sb_pa,
                "_sb_ca": _sb_ca, "_ewar_pa": _ewar_pa, "_ewar_ca": _ewar_ca,
                "_pkey": _pkey,
                "_vforms": _vforms, "_raw_fl": _raw_fl, "_dep_fl": _dep_fl,
                "_war_kd": _war_kd, "_sb_law": _sb_law, "_hb": _hb, "_ckey": _ckey,
                "_floor_of": _floor_of,
                "_warw_fl": _warw_fl, "_ewar_fl": _ewar_fl,
                "active_rows": None if source_window is None else source_window.rows,
                "needed_rawfl": needed_rawfl,
                "erep": lambda p: (0, metas[p][2], full_sig[p], 7, 0, p, None)}

    # The compact native packet reconstructs foreign forms itself. Preserve a
    # lazy exact fallback for any caller that requests the old form interface.
    vforms={};consumer_rows=None
    def _vforms(kind,r):
        nonlocal consumer_rows
        if consumer_rows is None:
            rd,wr={},{}
            for i,m in enumerate(metas):
                for tab,regs in ((rd,m[0]),(wr,m[1])):
                    for reg in regs:tab.setdefault(reg,[]).append(i)
            consumer_rows=(rd,wr)
        key=(kind,r)
        if key not in vforms:
            vforms[key]=_ps.consumer_forms(
                consumer_rows[0 if kind=='raw' else 1].get(r,()),r,
                lambda c:metas[c][0] if kind=='raw' else metas[c][1],
                lambda c:((_raw_ca(r,c),_sb_ca(r,c)) if kind=='raw' else
                           _ewar_ca(c) if kind=='war_e' else _dep_ca(kind,r,c)),
                cq if kind in ('war','war_e') else None)
        return vforms[key]
    _hb=lambda p,r:_ALWAYS
    # Runtime records belong to each invocation, rather than the prepared context.
    contracts=None;needed_rawfl=set();haz=[];_rawfl={}
    native = _native_ctx()
    native.update(unpruned=True, focus=None, check_spacing=False,
                  active_rows=None, needed_rawfl=frozenset())
    from _junction_metadata import role_receipt
    return Context(native, tuple(roles), facts, _lawf, tuple(texts), role_receipt(roles))


def _binding_state(value, *, capture=False):
    """Capture helper code, defaults and class methods by value."""
    from copy import deepcopy

    def function_state(fn):
        defaults, keywords = getattr(fn, "__defaults__", None), getattr(fn, "__kwdefaults__", None)
        return (getattr(fn, "__code__", None), deepcopy(defaults) if capture else defaults,
                deepcopy(keywords) if capture else keywords)

    if isinstance(value, type):
        attrs = tuple(vars(value).items())
        functions = tuple((name, function_state(fn.__func__ if isinstance(fn, (classmethod, staticmethod)) else fn))
                          for name, fn in attrs if callable(fn) or isinstance(fn, (classmethod, staticmethod)))
        return attrs, functions
    return function_state(value)


_BINDINGS = tuple((module, name, getattr(module, name), _binding_state(getattr(module, name), capture=True))
                  for module, names in (
                      (_reference, ('GuardMasks', '_ALWAYS', '_MemoChain', '_dep_floor', '_kind',
                                    '_raw_floor', '_unsafe_rows', 'async_read_rows', 'cover_tokens', 'earlier_horizon',
                                    'earlier_reader_rows', 'earlier_war_cap', 'earlier_war_floor', 'guard_may_skip',
                                    'guard_only_reg', 'guard_reg_of', 'issue_floor_producers',
                                    'issue_floors', 'low_reg', 'path_edges', 'roles_cached',
                                    'roles_rows_cached', 'raise_to', 'read_setter_tokens', 'sb_law_pdest', 'sb_raw_law', 'sb_waw_law',
                                    'war_kind', 'write_count', 'xu_order_rows')),
                      (floor_queries, ('prepare_fixed_raw', 'prepare_fixed_write')),
                      (_predictor, ('_memo_arg', '_call_state', 'consumer_forms')),
                      (_hardware, ('law_floors',)),
                      (_barriers, ('raw_law_producer', 'waw_law_producer', 'cover_token',
                                   'read_cover_token', 'sb_value_noop')),
                      (_barrier_rules, ('arch_gates', 'cover_pipe_of', 'cover_pipe_on',
                                       'w_gated_out', 'xu_widths', 'dsetp_value_noop',
                                       'cover_rule_inputs')),
                      (_queues, ('guard_of', 'guard_never_runs', 'guard_may_skip',
                                 'xu_war_result_rows', 'guarded_rcover_forms',
                                 'xu_order_pairs', 'xu_ordered_forms')))
                  for name in names)


def bindings_current():
    """A patched reference helper uses the complete verifier instead."""
    return all(getattr(module, name, None) is value and _binding_state(value) == state
               for module, name, value, state in _BINDINGS)


_RULE_STATES = {}


def rule_state(arch):
    """The mutable rules retained in prepared row, queue and path metadata."""
    gates = _barrier_rules.arch_gates(arch)
    canon = gates.canon
    values = (
        _reference.earlier_war_cap(), _floor_rules.EARLY_FIXED_PIPES,
        _floor_rules.EARLY_BY_SEQUENCING_PIN,
        _reference.PATH_PASSES, _reference.PATH_PASSES_MAX,
        _reference.SAT_INTERLOCKED, _reference.SAT_MMA_TRAIN,
        _reference.ISSUE_FLOOR_BREAKS, _reference.CROSS_LANE_READERS,
        _reference.XU_ORDER_TRIES, _reference._ALWAYS,
        gates, _barrier_rules.FP64_ARCH_W, _barrier_rules.COVER_PIPE,
        _barrier_rules.cover_rule_inputs(),
        _queues.FP64_INORDER_ROOTS, _queues.FP64_INORDER_ARCHES,
        _queues.HMMA_NOOP_ARCHES, _queues.DOP_RAW_PRODUCERS, _queues.IMMA_RAW_PRODUCERS,
        _queues.GRP, _queues.COVER_R_OK, _queues._STRICT_XU_PREFIX,
        _queues.guarded_rcover_forms(canon), _queues.xu_order_pairs(canon),
        _queues.XU_RCOVER.get(canon))
    hit = _RULE_STATES.get(arch)
    if hit is not None and values == hit[0]:
        return hit[1]
    from copy import deepcopy
    snapshot = deepcopy(values)
    token = object()
    if values == snapshot:
        # These are shipped rule tables and an architecture, never caller rows
        # or floor answers. A deep snapshot detects nested edits and restores.
        if len(_RULE_STATES) >= 32:
            _RULE_STATES.pop(next(iter(_RULE_STATES)))
        _RULE_STATES[arch] = snapshot, token
    return token


def finish(context, floors, stalls, ctrls, focus, window, contracts, needed,
           initial_records, with_prod=False, with_route=False, ldgsts_fill=True,
           contract_guard=False, *, rawfl=None):
    """Finish the live timeline using the verifier's shared footer.

    ``initial_records`` already uses the requested producer/route format.
    ``rawfl`` carries maxima from earlier passes that no longer have hazards.
    """
    c = dict(context.native, floors=floors, roles=context.roles, unsafe=None,
             stalls=stalls, ctrls=ctrls)
    return _reference._finish_walk(c, list(initial_records), {} if rawfl is None else rawfl,
                                  focus=focus, source_window=window, contracts=contracts,
                                  needed_rawfl=needed, with_prod=with_prod,
                                  with_route=with_route, ldgsts_fill=ldgsts_fill,
                                  contract_guard=contract_guard)
