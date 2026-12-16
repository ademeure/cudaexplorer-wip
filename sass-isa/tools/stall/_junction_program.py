"""Floor-free junction programs, with live floors and invocation-local results."""
from collections import OrderedDict
import os

import analyze_deps as A
import barrier_flow as BF
import hardware_timing as H
import floor_bounds as FB
import native_lib
import predict_stall as PS
import query_reads as QR
import sass_rw
import silicon_rules as SR
import stallwalk_native as SW
import verify_schedule as V
from rsi_core import identity, serve_mode
from sass_sched.cfg import context_key
from stall_rows import FOCUS_ROW, FOCUS_CHECK_SPACING, PROBE_COVERAGE, SOURCE_WINDOW, UNPRUNED_WINDOWS

_PROGRAMS = OrderedDict()
_MAX_PROGRAMS = 256


def _state(floors, arch):
    import _junction_context as C
    import _junction_sources as sources
    return (BF._reads(), BF._walk_rules(), context_key(), sass_rw.rw_generation(), C.rule_state(arch),
            floors.position_aware, floors.waw_regs,
            floors.war_role_state(arch) if getattr(floors, 'war_role_falls', None) else (),
            sources.key(arch))


def _is_bank_row(m):
    return (type(m) is tuple and len(m) == 5 and type(m[0]) is A.BankReads
            and type(m[0].war) is A.RegSet)


def _owned_rows(metas):
    """The rows as an immutable tuple a program may keep, or None when a row is mutable.

    An R2P or UR2UP reads its whole predicate bank, so its reads are a BankReads that carries
    the narrower WAR reads in ``.war``. FrozenMetas cannot hold one, because its hash ignores
    ``.war``, so such rows stay a plain tuple keyed by A.metas_key, which snapshots the WAR
    reads. Each bank row is copied, so a caller that later reassigns ``.war`` cannot reach a
    kept program."""
    if type(metas) is A.FrozenMetas:
        return metas
    rows = tuple(metas)
    if not any(_is_bank_row(m) for m in rows):
        frozen = A.FrozenMetas(rows)
        return frozen if type(frozen) is A.FrozenMetas else None
    plain = A.FrozenMetas((A.RegSet(m[0]),) + m[1:] if _is_bank_row(m) else m for m in rows)
    if type(plain) is not A.FrozenMetas:
        return None
    return tuple((A.BankReads(m[0], war=m[0].war),) + m[1:] if _is_bank_row(m) else m
                 for m in rows)


def _get(arch, metas, addrs, fsig, floors, texts, ctrls, *, build_plan=True):
    import _junction_context as C
    import _junction_metadata as metadata
    if not C.bindings_current():
        return None
    metas = _owned_rows(metas)
    if metas is None:
        return None
    state = _state(floors, arch)
    if state[-1] is None:
        return None
    floor_state = FB.state(floors)
    if floor_state is None:
        return None
    # Async-reader windows retain their largest write-order floor as a horizon.
    # A changed floor map must rebuild that metadata as well as its numeric answers.
    control_rows = tuple((i, t) for i, (m, t) in enumerate(zip(metas, texts))
                         if m[3] in A.CONTROL_ROOTS)
    key = (arch, control_rows, A.metas_key(metas), tuple(addrs), tuple(fsig),
           tuple(tuple(c[2:5]) for c in ctrls), QR.owner_key(floors),
           floor_state, state, BF._Snap((SR.data(),)))
    memo = serve_mode.memo('junction.programs', _PROGRAMS)
    hit = memo.get(key) if memo is not None else None
    context = None
    prepared = inherited_packet = inherited_plan = None
    if hit is not None and hit[1].current():
        if isinstance(memo, OrderedDict):
            memo.move_to_end(key)
        identity.note_reads(hit[1])
        context, plan, _arena = hit[0]
        if tuple(texts) != context.native['texts']:
            with identity.reading() as validation:
                identity.note_reads(hit[1])
                prepared = metadata.matching(context, arch, texts, metas, addrs)
                same_callbacks = (prepared is not None
                                  and metadata.callbacks_match(context, arch, texts, metas, floors))
            checked = validation.capture()
            if prepared is None or checked is None or not checked.current():
                hit = None
                prepared = None
            else:
                inherited_plan = plan
                inherited_packet = context.native['prepared_packet']
                if same_callbacks:
                    packet = SW.PreparedVerifyPacket()
                    packet.arena = inherited_packet.arena
                    # Dense grouping reads these same certified callbacks.
                    packet._bases.update(inherited_packet._bases)
                    native = dict(context.native, texts=tuple(texts), pe=prepared[1],
                                  gm=prepared[2], prepared_packet=packet)
                    context = C.Context(native, context.roles, prepared[0], context.law,
                                        context.callback_texts, context.role_state)
                hit = hit[0], checked
            if hit is None or not same_callbacks:
                context = None
        elif not build_plan or plan is not None:
            return hit[0], hit[1], state
    else:
        hit = None
    unit = tuple((1, *c[1:]) for c in ctrls)
    # Own every input retained past the call (the rows are owned above). Mutable callers
    # never alias a prepared program or a callback's captured row description.
    owned_metas = metas
    with identity.reading() as reading:
        if hit is not None:
            identity.note_reads(hit[1])
        if context is None:
            context = C.prepare(arch, owned_metas, tuple(addrs), (1,) * len(texts),
                                unit, tuple(fsig), floors, tuple(texts), prepared=prepared)
            packet = SW.PreparedVerifyPacket()
            if inherited_packet is not None:
                packet.arena = inherited_packet.arena
                # Dense foreign-consumer grouping reads the current callbacks.
                # Only the compact structural packet is independent of them.
                if False in inherited_packet._bases:
                    packet._bases[False] = inherited_packet._bases[False]
            context.native.update(row_arena=packet.arena, prepared_packet=packet)
        else:


            identity.note_reads(hit[1])
        plan = inherited_plan
        if build_plan and plan is None:
            plan, why = SW.compile_verify(context.native)
            if plan is None:
                return None
    reads = reading.capture()
    if reads is None:
        return None
    program = context, plan, context.native['row_arena']
    if memo is not None:
        if len(memo) >= _MAX_PROGRAMS:
            memo.pop(next(iter(memo)))
        memo[key] = program, reads
    return program, reads, state


def _query(c, plan, uid):
    kind, p, x, r, clean, chain = plan.query(uid)
    if chain != 0:
        raise SW.Refused('gate: an unexpected alternate floor chain')
    metas, fsig, arch = c['metas'], c['full_sig'], c['arch']
    e = (0, metas[p][2], fsig[p], 7, 0, p, None)
    if kind == SW.K_RAW:
        return c['_raw_fl'](e, r, x, clean)
    if kind == SW.K_WAW:
        return c['_dep_fl']('waw', e, r, x, clean)
    if kind == SW.K_WARO:
        return c['_dep_fl']('war', e, r, x, clean)
    if kind == SW.K_WARW:
        return c['_warw_fl'](p, r, x, clean)
    if kind == SW.K_EWAR:
        return c['_ewar_fl'](p, r, x, clean)
    if kind == SW.K_LAW:
        return c['_sb_law'](p, x, r)
    if kind == SW.K_SBW:
        return c['_sbw_law'](p, x, r)
    raise SW.Refused('gate: an unknown floor query')


def _unit_records(c, plan, row, window, needed, with_prod, with_route):
    addrs, fsig = c['addrs'], c['full_sig']
    a2i = {a: i for i, a in enumerate(addrs)}
    offsets, uids, last = plan.select(row, None if window is None else window.rows,
                                     ((p, a2i[a], r) for p, a, r in needed))
    # Query order matters for refusals and earlier-pass RAW markers. Do not
    # reduce this to the queries in the final pass's surviving hazards.
    values = {uid: _query(c, plan, uid) for uid in uids}
    haz, rawfl = [], {}
    for offset in offsets:
        kind, x, p, rid, spacing, uid, rt, key, pas = plan.record(offset)
        floor = values[uid] if uid >= SW.PLAN_BASE else uid
        if floor is None or spacing >= floor:
            continue
        r = plan.regs[rid] if rid >= 0 else ''
        if kind in (0, 1) and rt == 0 and spacing >= V._sat_spacing(c['ctrls'], p, x):
            query_kind = plan.query(uid)[0] if uid >= SW.PLAN_BASE else -1
            if query_kind not in (SW.K_LAW, SW.K_SBW):
                refuses = (V._sat_refuses(c['arch'], fsig[p], fsig[x], c['texts'][x], r)
                           if kind == 0 else V._sat_waw_refuses(c['arch'], fsig[p], fsig[x]))
                if not refuses:
                    continue
        if kind == 0:
            pair = (p, addrs[x], r)
            rawfl[pair] = max(rawfl.get(pair, -1), floor)
        if pas >= 0 and pas != last:
            continue
        rec = (('bar', addrs[x], plan.ifkeys[key], fsig[x], '', spacing, floor)
               if kind == 3 else
               (SW.REC_KINDS[kind], addrs[x], fsig[p], fsig[x], r, spacing, floor))
        haz.append(rec + ((p, plan.route(rt)) if with_route else (p,) if with_prod else ()))
    if plan.path:
        haz.append(('path', addrs[0] if addrs else 0, '', '', '', 0, 1)
                   + ((None, None) if with_route else (None,) if with_prod else ()))
    return haz, rawfl


def verify(arch, metas, addrs, stalls, ctrls, fsig, floors, texts,
           with_prod=False, with_route=False, ldgsts_fill=True, contract_guard=False):
    """None declines the optimization; the complete verifier remains authoritative."""
    row = FOCUS_ROW.get()
    if (row is None or not UNPRUNED_WINDOWS.get() or not with_route
            or V.EDGE_SINK is not None or PS._call_state().REASONS
            or not V._MemoChain.fits(floors, None)
            or native_lib.mode(os.environ.get('SASS_NATIVE_WALK')) != '1'):
        return None
    import _junction_context as C
    context = None
    try:
        state = FB.state(floors)
        if state is None:
            return None
        effective = ctrls
        if PROBE_COVERAGE.get():
            effective = [list(c) for c in ctrls]
            for i in range(1, len(stalls)):
                if stalls[i - 1] >= 2:
                    for b in effective[i - 1][2:4]:
                        if b != 7:
                            effective[i][4] &= ~(1 << b)
        unit_probe = not FOCUS_CHECK_SPACING.get() and all(s == 1 for s in stalls)
        program = _get(arch, metas, addrs, fsig, floors, texts, effective,
                       build_plan=unit_probe)
        if program is None:
            return None
        (context, plan, arena), reads, policy = program
        if contract_guard:
            V.contract_refresh()
        contracts = V.contract_violations(arch, texts, metas, fsig, ctrls, addrs) if contract_guard else None
        needed = ({(p, addrs[x], r) for p, x, r, _d, _ct, _rows, span in contracts
                   if (p <= row < x if span is None else row in span)} if contracts is not None else set())
        # Module code and rule tables are fixed for share_scope, as for the
        # other kept analyses. Floor maps can still change inside that scope.
        # Their revisions key this cache, and actual file reads validate hits.
        cache = None
        if not QR._ACTIVE.get():
            owner = ('junction.numeric', QR.owner_key(floors), state, policy)
            cache = (serve_mode.memo(owner, None) if serve_mode.keep_nothing()
                     else BF.scoped_memo(lambda: owner))
        hit = cache.get('values') if cache is not None else None
        if hit is not None and not hit[1].current():
            hit = None
        with identity.reading() as numeric_reading:
            identity.note_reads(reads)
            if hit is not None:
                identity.note_reads(hit[1])
            context.native['chain']._memo.clear()
            if hit is not None:
                context.native['chain']._memo.update(hit[0])
            window = SOURCE_WINDOW.get()
            c = dict(context.native, stalls=stalls, ctrls=effective, focus=row,
                     check_spacing=FOCUS_CHECK_SPACING.get(), needed_rawfl=needed,
                     active_rows=None if window is None else window.rows, row_arena=arena)
            if unit_probe:
                haz, rawfl = _unit_records(c, plan, row, window, needed, with_prod, with_route)
            else:
                out, why = SW.verify_walk(c, compact=True)
                if out is None:
                    return None
                haz, rawfl = [], {}
                def append(items):
                    for rec, p, route in items:
                        if rec[0] == 'raw' and p is not None:
                            pair = p, rec[1], rec[4]
                            rawfl[pair] = max(rawfl.get(pair, -1), rec[6])
                        haz.append(rec + ((p, route) if with_route else (p,) if with_prod else ()))
                for items in out.passes:
                    haz.clear()
                    append(items)
                if out.path:
                    haz.append(('path', addrs[0] if addrs else 0, '', '', '', 0, 1)
                               + ((None, None) if with_route else (None,) if with_prod else ()))
                append(out.opaque)
            result = C.finish(context, floors, stalls, effective, row, window, contracts, needed,
                              haz, with_prod, with_route, ldgsts_fill, contract_guard, rawfl=rawfl)
        numeric_reads = numeric_reading.capture()
        if numeric_reads is None or not numeric_reads.current():
            return None
        if (FB.state(floors) != state or not reads.current() or not C.bindings_current()
                or _state(floors, arch) != policy):
            return None
        # Publish only after every source and floor-state check passed. A
        # failed evaluation never adds entries to another invocation's memo.
        if cache is not None:
            cache['values'] = dict(context.native['chain']._memo), numeric_reads
        return result
    except Exception:
        # Custom readers and unsupported native shapes retain the reference's
        # refusal order. No failed computation is published as a numeric answer.
        return None
    finally:
        if context is not None:
            context.native['chain']._memo.clear()
