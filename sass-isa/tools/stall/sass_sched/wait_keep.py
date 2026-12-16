"""Keep the ptxas barriers no checked dependency explains (the realloc wait guard, "explain or pin").

A fill tier that regenerates scoreboard SETs (barrier-realloc, full-refill, a free row at minimal-pin)
renumbers the producers, then ORs ptxas's own wait masks back unchanged (partial.py O3). A kept wait
keeps ptxas's old index, so it only still retires its producer if that producer kept the index.
generate_barriers and verify_barriers re-cover every dependency they model at the new indices: a
register a consumer reads or writes that a producer writes (a write barrier), or writes that a
producer reads (a read barrier). Every other wait ptxas emitted orders something the scheduler cannot
check, such as the memory a fence or EXIT waits for, a branch or a call, or a counted DEPBAR, so a
renumbering silently loses it.

This module reads ptxas's own words and finds every relation (consumer row c, producer row p, barrier
kind) that one of ptxas's waits retires, over every path of ptxas's program: CFG edges, jump-table
landings, resolvable calls and their returns, and DEPBAR operand waits. A relation is *explained* when
a register dependency of that barrier's kind links p and c, read by the generator's own row reader,
and the generator and the strict verifier own it. For every other relation, and every producer still
pending at a transfer the CFG cannot resolve, the fill keeps ptxas's SET of that kind on ptxas's
index (a pin through generate_barriers' ``keep_bits``), so ptxas's kept wait still covers it. Nothing
is moved and no wait beyond ptxas's is added: a consumer row whose wait the caller cleared gets
ptxas's own bit back. A row whose opcode or modifiers the edit changed contributes no producer events,
because its old SET belonged to another instruction; a row that only renames registers (regflow's
discharge, or a text edit of a register) is still ptxas's producer. A row whose opcode cannot set a
barrier of some kind (the gate's S2 and S3) makes no event of that kind either, whatever control
word it kept.

The scoreboard model is the hardware's: six shared indices (0-5; 7 is none), a write barrier (wrtdb)
or a read barrier (readb) sets one, and a wait-mask bit waits that index to drain, retiring every set
still pending on it. A row's own wait acts before its own sets.
"""
from __future__ import annotations

import collections
import dataclasses

import sass_rw
import verify_barriers as _vb
from rsi_core import serve_mode
from rsi_core.sass_text import depbar_form
from analyze_deps import refine_metas

from . import cfg as _cfg

from .words import READB_SHIFT, WAIT_KEEP_MASK, WATDB_SHIFT, WRTDB_SHIFT, is_fence_nop

NOBAR = 7


def fields(h):
    """(wrtdb, readb, watdb) of one high control word."""
    return (h >> WRTDB_SHIFT) & 7, (h >> READB_SHIFT) & 7, (h >> WATDB_SHIFT) & 0x3F


@dataclasses.dataclass
class Program:
    """One program's flow facts: ``rel`` is {(p, kind, c, src)} (src "wait" for a control-word
    wait, "depbar" for a DEPBAR operand wait); ``leaving`` maps each transfer the CFG cannot resolve
    to the events still pending when it leaves; ``counted`` maps a counted DEPBAR row to (index, the
    events pending on it); ``unresolved`` names those transfers."""
    rel: set
    leaving: dict
    counted: dict
    unresolved: frozenset
    #: {counted DEPBAR row: (index, count, paths)}, only with an arch: ``paths`` holds one tuple per
    #: path of the events pending on the index there, newest first, each ``(row, kind, rank, done)``
    #: (``rank`` counts that row's own pending instances from the newest, ``done`` says the count
    #: retires it), or None when the paths outgrow the flow's caps (COUNTED_PATHS, COUNTED_LEN)
    counted_seq: dict = dataclasses.field(default_factory=dict)
    #: each row's CFG block
    block_of: tuple = ()
    #: each block's successors, the flow's own edges (CFG edges, landings, calls and returns)
    succ: tuple = ()


@dataclasses.dataclass
class KeepPlan:
    """What a fill must keep. ``pins``: {fill row: {"w"|"r": index}} SETs kept on ptxas's index;
    ``waits``: {fill row: mask} ptxas's own wait bits a consumer gets back; ``why``: {(fill row,
    kind): (fill consumer row or None, the transfer row or None, the fill row whose explained
    relation shares the consumer's wait index or None)}; ``counted``: [(fill DEPBAR row, index,
    need, same, order)] and ``leaving``: [(fill transfer row, fill producer, kind, a row that
    lost its wait on that index)] for ``output_check``. ``need`` is the frozenset of (fill
    producer, kind, rank) instances ptxas's count retired on some path, or None when ptxas's
    orders outgrew the flow; ``same`` = (ptxas's DEPBAR row, its count, its guard, ((ptxas
    producer, kind, its fill rows in this DEPBAR's copy, its guard), ...) for every event pending
    there) is what the check past the caps compares (``_same_queue``); ``order`` lists the fill producers of retired events that
    ptxas issued before the DEPBAR. ``flow`` = (ptxas's block of each row, ptxas's block
    successors, the fill rows' ptxas rows) lets that check compare the two control flows.
    ``refusals``: [(rule, i, j, note)]; ``landings``: {fill BRX row: (fill target rows)} for the
    output's flow."""
    pins: dict = dataclasses.field(default_factory=dict)
    waits: dict = dataclasses.field(default_factory=dict)
    why: dict = dataclasses.field(default_factory=dict)
    counted: list = dataclasses.field(default_factory=list)
    leaving: list = dataclasses.field(default_factory=list)
    refusals: list = dataclasses.field(default_factory=list)
    landings: dict = dataclasses.field(default_factory=dict)
    flow: tuple = ()

    def __bool__(self):
        return bool(self.pins or self.waits or self.refusals or self.counted or self.leaving)


def _depbar_operand(text):
    """(full mask, counted (index, count) or None, guarded) of a DEPBAR row's operand wait. A
    register count and a spelling the parser does not know are neither: plan refuses one in
    ptxas's program (keep-depbar), and an edited one no longer counts its index."""
    f = depbar_form(text)
    guarded = f.guarded if f is not None else _vb.may_skip(text)
    if f is None or not f.known:
        return 0, None, guarded
    if f.sb is None:
        return sum(1 << b for b in f.listed), None, guarded
    if f.count == 0:
        return 1 << f.sb, None, guarded
    if f.count is None:
        return 0, None, guarded
    return 0, (f.sb, f.count), guarded


def _transfers(texts, addrs, metas, cfg, landings=None):
    """(extra edges {block: set(blocks)}, unresolved rows) beyond ``cfg.raw_succ``: proven jump-table
    landings, a resolvable CALL's callee and its RETs' continuations. A transfer whose target no row
    names, a register CALL, a RET with no known caller, an unpaired BSYNC or an unresolved collective
    is unresolved."""
    a2i, roots, tgt = _cfg._targets(texts, addrs, metas)
    bo = cfg.block_of
    proven = _cfg.proven_landings(texts, roots, a2i, landings)
    extra = collections.defaultdict(set)
    unresolved = set()
    for k, r in enumerate(roots):
        if _cfg.indirect(r):
            if k in proven:
                extra[bo[k]].update(bo[t] for t in proven[k])
            else:
                unresolved.add(k)
        elif r in ("BRA", "JMP") and tgt[k] is None and _cfg.may_take(texts[k]):
            unresolved.add(k)
    for k, (_ts, un) in _cfg.bsync_resume(texts, addrs, metas, landings=proven).items():
        if un:
            unresolved.add(k)
    label, own = _cfg.collective_regions(roots, texts, a2i.get)
    unresolved.update(k for k, v in (*label.items(), *own.items()) if v is None)
    calls = {k: _cfg.call_target(texts[k], a2i.get) for k, r in enumerate(roots) if r == "CALL"}
    unresolved.update(k for k, t in calls.items() if t is None)
    calls_unresolved = any(t is None for t in calls.values())
    callee_rets = {}
    for c, t in calls.items():
        if t is None:
            continue
        extra[bo[c]].add(bo[t])
        if bo[t] not in callee_rets:
            seen, work = set(), [bo[t]]
            while work:
                b = work.pop()
                if b not in seen:
                    seen.add(b)
                    work.extend(v for v, _k in cfg.raw_succ[b])
            callee_rets[bo[t]] = [k for b in seen for k in range(*cfg.blocks[b]) if roots[k] == "RET"]
    ret_cont = collections.defaultdict(set)
    for lb, rets in callee_rets.items():
        cont = {v for c, t in calls.items() if t is not None and bo[t] == lb
                for v, _k in cfg.raw_succ[bo[c]]}
        for r in rets:
            ret_cont[r].update(cont)
    for k, r in enumerate(roots):
        if r != "RET":
            continue
        if k in ret_cont and not calls_unresolved:
            extra[bo[k]].update(ret_cont[k])
        else:
            unresolved.add(k)
    return extra, frozenset(unresolved), roots


#: issue orders a counted DEPBAR's index keeps per block, and pending events per order, before the
#: flow reads the index as unknown (fail closed)
COUNTED_PATHS = 32
COUNTED_LEN = 48


def _inorder_anywhere(f, e):
    """verify_barriers._completes_after with every arch gate read as met: ``f`` (newer than ``e``
    on one index) cannot release its slot while ``e`` is pending wherever silicon showed that order
    on some arch. A never-running ``f`` counts for nothing."""
    if _vb.guard_never_runs(f.guard):
        return False
    if e.kind == "W":
        if f.kind != "W":
            return False
        wq = _vb._wq(e.grp)
        if _vb._wq(f.grp) == wq and (
                wq in _vb.COUNTED_INORDER_WQ or wq in _vb.COUNTED_INORDER_WQ_ARCHES
                or (e.root == f.root and e.root in _vb.COUNTED_PTXAS_WROOTS)):
            return True
        return e.root in _vb.COUNTED_INORDER_WROOTS and f.root in _vb.COUNTED_INORDER_WROOTS
    if e.root in _vb.COUNTED_INORDER_RTOKEN:
        return f.kind == "R" and f.root == e.root and not f.guard and not e.guard
    return False


def _ptxas_drain(texts, roots, seq, cnt, arch):
    'Which events of ``seq`` ([(row, "w" | "r")], oldest first) ptxas\'s ``DEPBAR.LE SBx, cnt``\n    retires, read as ptxas read it: verify_barriers.counted_drain_rows, except that a completion\n    order silicon shows on some arch (LDS writes on probe B\'s arches, the fp64 and XU queues, DMMA)\n    is assumed on every arch, because ptxas\'s count relied on it there too.'
    if cnt <= 0:
        return (True,) * len(seq)
    canon = _vb.ARCH_ALIAS.get(arch, arch)
    rows = [r for r, _k in seq]
    grps = _vb._strict_grps([texts[r] for r in rows], [roots[r] for r in rows], canon)
    fg = _vb._fp64_grp(canon, anywhere=True)
    evs = [_vb.Ev("W" if k == "w" else "R", -1, r, 0, roots[r], fg if g == "fp64" else g, (),
                  _vb.guard_of(texts[r]))
           for (r, k), g in zip(seq, grps)]
    out = []
    for i, e in enumerate(evs):
        n = sum(1 for f in evs[i + 1:] if _inorder_anywhere(f, e))
        out.append(n >= cnt)
    return tuple(out)


def _counted_flow(texts, roots, blocks, succ, seeds, wat, wr, rd, dep, arch):
    """Per counted DEPBAR row: (index, count, paths) as Program.counted_seq has it. Each path keeps
    every pending instance in issue order (a loop's row re-issued is a second instance), because
    the verifier's counted_drain retires an event once ``count`` newer events can only complete
    after it, and a dropped instance would hide one. A full wait empties the order, a counted DEPBAR
    retires what counted_drain_rows retires, and a guarded one, which may not run, retires
    nothing.

    The count is read as ptxas read it (``_ptxas_drain``), on both sides."""
    xs = sorted({d[1][0] for d in dep.values() if d[1] is not None})
    if not xs:
        return {}
    memo = {}
    empty = frozenset({()})

    def drained(seq, cnt):
        got = memo.get((seq, cnt))
        if got is None:
            got = memo[(seq, cnt)] = _ptxas_drain(texts, roots, seq, cnt, arch)
        return got

    def join(a, b):
        if a is None or b is None:
            return None
        u = a | b
        return None if len(u) > COUNTED_PATHS else u

    entry = [None] * len(blocks)
    seen = [False] * len(blocks)
    for b in seeds:
        entry[b] = {x: empty for x in xs}
        seen[b] = True
    work = list(seeds)
    at = {}
    while work:
        b = work.pop()
        st = dict(entry[b])
        for k in range(*blocks[b]):
            m = wat[k]
            for x in xs:
                if (m >> x) & 1:
                    st[x] = empty
            d = dep.get(k)
            if d is not None:
                full, cnt, guarded = d
                for x in xs:
                    if (full >> x) & 1 and not guarded:
                        st[x] = empty
                if cnt is not None:
                    x, c = cnt
                    cur = st[x]
                    old = at.get(k)
                    at[k] = (x, c, cur if old is None else join(old[2], cur))
                    if not guarded and cur is not None:
                        st[x] = frozenset(tuple(e for e, dn in zip(seq, drained(seq, c)) if not dn)
                                          for seq in cur)
            for idx, kind in ((wr[k], "w"), (rd[k], "r")):
                if idx in st and st[idx] is not None:
                    nxt = frozenset(seq + ((k, kind),) for seq in st[idx])
                    st[idx] = None if any(len(q) > COUNTED_LEN for q in nxt) else nxt
        for v in succ[b]:
            nw = dict(st) if not seen[v] else {x: join(entry[v][x], st[x]) for x in xs}
            if not seen[v] or nw != entry[v]:
                entry[v] = nw
                seen[v] = True
                work.append(v)
    out = {}
    for k, (x, c, seqs) in at.items():
        if seqs is None:
            out[k] = (x, c, None)
            continue
        paths = set()
        for seq in seqs:
            rank, row = collections.Counter(), []
            for e, dn in zip(reversed(seq), reversed(drained(seq, c))):
                rank[e] += 1
                row.append((e[0], e[1], rank[e], dn))
            paths.add(tuple(row))
        out[k] = (x, c, frozenset(paths))
    return out


def analyze(texts, his, addrs, metas, landings=None, arch=None):
    """The relations, unresolved transfers and counted DEPBARs of the program ``texts``/``his``;
    with ``arch``, also each counted DEPBAR's pending orders (``counted_seq``). Raises when the
    CFG cannot be built (the caller refuses)."""
    n = len(texts)
    cfg = _cfg.build_cfg(texts, addrs, metas, landings=landings)
    extra, unresolved, roots = _transfers(texts, addrs, metas, cfg, landings)
    wr, rd, wat = [], [], []
    for h in his:
        w, r, t = fields(h)
        wr.append(w)
        rd.append(r)
        wat.append(t)
    dep = {k: _depbar_operand(texts[k]) for k in range(n) if roots[k] == "DEPBAR"}
    blocks = cfg.blocks
    nb = len(blocks)
    succ = [sorted({v for v, _k in cfg.raw_succ[b]} | extra.get(b, set())) for b in range(nb)]
    # every block: those no edge reaches start empty (an unresolved transfer's events are judged where
    # they leave, so a landing the CFG cannot see adds nothing here)
    reach, work = set(), [0] if nb else []
    while work:
        b = work.pop()
        if b not in reach:
            reach.add(b)
            work.extend(succ[b])
    seeds = [b for b in range(nb) if b == 0 or b not in reach]
    empty = tuple(frozenset() for _ in range(6))
    entry = [None] * nb
    for b in seeds:
        entry[b] = empty
    work = list(seeds)
    rel, leaving, counted = set(), {}, {}
    while work:
        b = work.pop()
        st = [set(x) for x in entry[b]]
        for k in range(*blocks[b]):
            m = wat[k]
            for x in range(6):
                if (m >> x) & 1 and st[x]:
                    rel.update((p, kind, k, "wait") for p, kind in st[x])
                    st[x] = set()
            d = dep.get(k)
            if d is not None:
                full, cnt, guarded = d
                for x in range(6):
                    if (full >> x) & 1 and st[x]:
                        rel.update((p, kind, k, "depbar") for p, kind in st[x])
                        if not guarded:
                            st[x] = set()
                if cnt is not None and st[cnt[0]]:
                    x = cnt[0]
                    # a counted wait retires all but the newest events: every pending one may be
                    # among the retired, so each is a relation, and the state keeps them all
                    rel.update((p, kind, k, "depbar") for p, kind in st[x])
                    old = counted.get(k)
                    counted[k] = (x, frozenset(st[x]) | (old[1] if old else frozenset()))
            if wr[k] != NOBAR:
                st[wr[k]].add((k, "w"))
            if rd[k] != NOBAR:
                st[rd[k]].add((k, "r"))
            if k in unresolved:
                leaving[k] = leaving.get(k, frozenset()) | frozenset().union(*st)
        out = tuple(frozenset(x) for x in st)
        for v in succ[b]:
            old = entry[v]
            nw = out if old is None else tuple(old[x] | out[x] for x in range(6))
            if nw != old:
                entry[v] = nw
                work.append(v)
    seq = _counted_flow(texts, roots, blocks, succ, seeds, wat, wr, rd, dep, arch) \
        if arch is not None and any(d[1] is not None for d in dep.values()) else {}
    return Program(rel, leaving, counted, unresolved, seq, tuple(cfg.block_of),
                   tuple(tuple(x) for x in succ))


#: The rows' answers of each R/W owner (its identity token, sass_rw.rw_generation()[0]) for its
#: latest table generation, a few owners at once: two engines' plans never share an answer.
_OWNERS: dict = {}
_OWNERS_KEPT = 8
_UNSURE: dict = {}      # the table of the owner and generation _unsure_sync last bound
_UNSURE_GEN = [None]


def _unsure_sync():
    """Bind the row answers to the loaded R/W tables (sass_rw.rw_generation): the active owner's
    table for its generation, a new one when either changed. Once per plan, not per row, as
    barrier_flow._rw_unsure_sync does; plans run one at a time (posture's lock)."""
    global _UNSURE
    g = sass_rw.rw_generation()
    owner = g[0] if isinstance(g, tuple) else None
    got = _OWNERS.get(owner)
    if got is None or got[0] != g:
        _OWNERS.pop(owner, None)
        while len(_OWNERS) >= _OWNERS_KEPT:
            _OWNERS.pop(next(iter(_OWNERS)))
        got = _OWNERS[owner] = (g, {})
    _UNSURE, _UNSURE_GEN[0] = got[1], g


def _unsure(text):
    """The row reader is not sure of this row's registers: a guessed or unknown shape. Memoized
    per R/W owner and generation, as _unsure_sync last bound them; a request that keeps nothing
    (rsi_core.serve_mode) keeps its rows in its batch's own memo only."""
    table = _UNSURE
    hit = table.get(text)
    if hit is None:
        kept = serve_mode.memo(("wait_keep", "unsure", _UNSURE_GEN[0]), table)
        if kept is not None and kept is not table:
            hit = kept.get(text)
        if hit is None:
            hit = _unsure_of(text)
            if kept is not None:
                kept[text] = hit
    return hit


def _unsure_of(text):
    try:
        rw = sass_rw.classify(text, allow_guess=True)
    except Exception:  # noqa: BLE001 -- a row the reader cannot classify explains nothing
        return True
    return bool(rw.unknown) or rw.tier == "guess"



def explained(model_p, meta_c, kind, text_p, text_c):
    """generate_barriers' own model plans a wait for this dependency: ``model_p`` is the producer's
    ``(w_regs, r_regs)`` from barrier_rules.dependency_regs (the registers the generator covers
    with that barrier kind, None for no register dependency). A write barrier is explained when the
    consumer reads or writes one of its registers, a read barrier when the consumer writes one.
    False when the reader is unsure of either row."""
    regs = model_p[0] if kind == "w" else model_p[1]
    if not regs or _unsure(text_p) or _unsure(text_c):
        return False
    if kind == "w":
        return bool(regs & (set(meta_c[0]) | set(meta_c[1])))
    return bool(regs & set(meta_c[1]))


_PROGRAM_MEMO = collections.OrderedDict()


def _program(texts, his, addrs, metas, arch):
    # keyed on everything analyze reads: the words, the R/W tables the metas come from, and the
    # context's jump-table landings and proven traps for these texts (cfg.jump_table_landings,
    # cfg.given_traps)
    key = (tuple(texts), tuple(his), tuple(addrs), arch, sass_rw.rw_generation(),
           _cfg_context(texts))
    got = _PROGRAM_MEMO.get(key)
    if got is not None:
        _PROGRAM_MEMO.move_to_end(key)
        return got
    # a request that keeps nothing keeps its kernel in its batch's own memo only
    kept = serve_mode.memo(("wait_keep", "program"), _PROGRAM_MEMO)
    got = None if kept is None or kept is _PROGRAM_MEMO else kept.get(key)
    if got is None:
        got = analyze(texts, his, addrs, metas, None, arch=arch)
        if kept is None:
            return got
        kept[key] = got
        while len(kept) > 4:
            kept.popitem(last=False)
    return got


def _cfg_context(texts):
    """The context entries build_cfg and proven_landings read for ``texts``."""
    lands = _cfg.LANDINGS.get()
    traps = _cfg.given_for(texts)
    if not lands and traps is None:
        return None
    fk = _cfg.function_key(texts)
    return (tuple(sorted((b, tuple(ts)) for (k, b), ts in (lands or {}).items() if k == fk)),
            None if traps is None else tuple(sorted(traps)))


def plan(texts, addrs, metas, input_waits, set_pinned=None, ptxas=None, arch=None):
    """The KeepPlan of a fill of ``texts`` whose input waits are ``input_waits``.

    ``ptxas`` = ``(texts, his, addrs, rows)`` is ptxas's own program and, per fill row, its original
    row (None for an inserted row); a copy of an original row (ktime's dual copy) names that row
    too. A fill row whose opcode or modifiers differ from its original's is no producer, while a
    register rename keeps it one (``_same_instruction``). Nor is a fill row whose opcode cannot
    set that kind of barrier (S2, S3), whatever control word it kept. ``set_pinned(i)``: the
    fill keeps row i's SETs anyway (O2), so nothing is pinned there. ``arch`` reads the
    generator's own dependency model (barrier_rules.dependency_regs). Returns an empty plan when
    there is nothing to keep.

    The jump-table landings come from the context for ptxas's own texts (cfg.jump_table_landings).
    A caller that files them for the edited texts only (sassedit plan.py) leaves ptxas's BRX
    unresolved here, which pins every event pending at it: conservative, never unsound."""
    from .barrier_rules import dependency_regs
    if ptxas is None:
        raise ValueError("wait_keep.plan needs ptxas's program")
    if arch is None:
        raise ValueError("wait_keep.plan needs the arch (the generator's dependency model)")
    ptexts, phis, paddrs, rows = ptxas
    if set_pinned is None:
        set_pinned = lambda i: False  # noqa: E731
    _unsure_sync()
    kp = KeepPlan()
    pn = len(ptexts)
    if not any(fields(h)[0] != NOBAR or fields(h)[1] != NOBAR for h in phis):
        return kp  # ptxas sets no barrier: nothing to keep
    for d, t in enumerate(ptexts):
        f = depbar_form(t)
        if f is not None and (not f.known or (f.sb is not None and f.count is None)):
            kp.refusals.append((
                "keep-depbar", d, -1,
                "row %d's DEPBAR waits by a register count or in a spelling the parser does not "
                "know, so the fill cannot tell which of the original's barriers it retired" % d))
            return kp
    pmetas = refine_metas(ptexts, [_cfg_meta(t) for t in ptexts])
    try:
        prog = _program(ptexts, phis, paddrs, pmetas, arch)
    except Exception as e:  # noqa: BLE001 -- no CFG: refuse, never fail open
        kp.refusals.append(("keep-cfg", -1, -1,
                            "the original program's control flow could not be built (%s), so the "
                            "fill cannot tell which of its barriers a wait relies on" % (
                                str(e).splitlines()[0][:160] if str(e) else type(e).__name__)))
        return kp
    inv_any, inv_same = collections.defaultdict(list), collections.defaultdict(list)
    copy = {}  # fill row -> which of its ptxas row's fill rows it is (ktime's dual copy: 0 or 1)
    for i, o in enumerate(rows):
        if o is None or not 0 <= o < pn:
            continue
        copy[i] = len(inv_any[o])
        inv_any[o].append(i)
        if _same_instruction(texts[i], ptexts[o]):
            inv_same[o].append(i)

    def pairs(p, c):
        # each copy of a relation pairs with the rows of its own copy when both rows have as many
        # copies; else every pair, which keeps at least as much
        fps, fcs = inv_same.get(p, ()), inv_any.get(c, ())
        if len(inv_any.get(p, ())) == len(fcs):
            return [(fp, fc) for fp in fps for fc in fcs if copy[fp] == copy[fc]]
        return [(fp, fc) for fp in fps for fc in fcs]
    rmetas = refine_metas(texts, list(metas))
    model = dependency_regs(texts, rmetas, arch)
    pf = [fields(h) for h in phis]
    s3_roots = _vb.arch_rule_sets(arch)[2]

    def _pin(fp, kind, why):
        idx = pf[rows[fp]][0 if kind == "w" else 1]
        if idx == NOBAR:
            return None
        # A fixed-latency root (the gate's S3) sets no barrier and a dest-less root (S2) sets no
        # write barrier, so such a row makes no event, whatever control word it kept. With no ptxas
        # program given, an FCHK edited into a NOP still carries the FCHK's SET.
        root = metas[fp][3]
        if root in s3_roots or (kind == "w" and root in _vb.S2_ROOTS):
            return None
        kp.pins.setdefault(fp, {})[kind] = idx
        kp.why.setdefault((fp, kind), why)
        return idx

    rel = sorted(prog.rel)
    # a consumer's wait index that an explained relation also uses: its pin note says so
    shared = {}
    for (p, kind, c, src) in rel:
        if src != "wait":
            continue
        idx = pf[p][0 if kind == "w" else 1]
        for fp, fc in pairs(p, c):
            if explained(model[fp], rmetas[fc], kind, texts[fp], texts[fc]):
                shared.setdefault((fc, idx), fp)
    for (p, kind, c, src) in rel:
        for fp, fc in pairs(p, c):
            if set_pinned(fp):
                continue
            if src == "wait" and explained(model[fp], rmetas[fc], kind, texts[fp], texts[fc]):
                continue
            idx = pf[p][0 if kind == "w" else 1]
            if _pin(fp, kind, (fc, None, shared.get((fc, idx)) if src == "wait" else None)) \
                    is None:
                continue
            if src == "wait" and not (input_waits[fc] >> idx) & 1:
                kp.waits[fc] = kp.waits.get(fc, 0) | (1 << idx)
    # per index, the first row whose input lost ptxas's wait on it (none when the fill keeps them all)
    lost_at = {}
    for i, o in enumerate(rows):
        if o is None or not 0 <= o < pn:
            continue
        gone = pf[o][2] & ~(input_waits[i] | kp.waits.get(i, 0))
        for x in range(6):
            if (gone >> x) & 1:
                lost_at.setdefault(x, i)
    for t, evs in sorted(prog.leaving.items()):
        fts = inv_any.get(t) or [None]
        for (p, kind) in sorted(evs):
            for fp in inv_same.get(p, ()):
                if set_pinned(fp):
                    continue
                idx = _pin(fp, kind, (None, fts[0] if fts[0] is not None else t, None))
                if idx is None:
                    continue
                # the unseen consumer keeps ptxas's wait only if no row lost one on this index;
                # else the output must retire the event before it leaves (output_check)
                lost = lost_at.get(idx)
                if lost is None:
                    continue
                if fts[0] is None:
                    kp.refusals.append((
                        "keep-transfer", fp, lost,
                        "row %d's barrier is still pending at a transfer the control flow cannot "
                        "resolve, which the edit removed, so the fill cannot tell where it goes"
                        % fp))
                else:
                    kp.leaving.extend((ft, fp, kind, lost) for ft in fts)
    # each counted DEPBAR: the instances ptxas's count retired on some path (a superset of what it
    # guaranteed), which the output must still retire there (output_check)
    for d, (x, evs) in sorted(prog.counted.items()):
        fds = inv_any.get(d, ())
        if not fds:
            continue
        got = prog.counted_seq.get(d)
        need = None
        if got is None or got[2] is None:
            gone = set(evs)
        else:
            gone = {(p, kind) for path in got[2] for p, kind, _r, dn in path if dn}
            need = frozenset((fp, kind, r) for path in got[2] for p, kind, r, dn in path if dn
                             for fp in inv_same.get(p, ()))
        op = _depbar_operand(ptexts[d])
        for fd in fds:
            # the producers ptxas issued before the DEPBAR, anywhere in the program; a copy's
            # DEPBAR (ktime's dual copy) is judged against its own copy's producers
            order = tuple(sorted({(fp, kind) for p, kind in gone if p < d
                                  for fp, _fd in pairs(p, d) if _fd == fd}))
            same = (d, op[1][1] if op[1] is not None else 0, _vb.guard_of(ptexts[d]),
                    tuple((p, kind, tuple(fp for fp, _fd in pairs(p, d) if _fd == fd),
                           _vb.guard_of(ptexts[p])) for p, kind in sorted(evs)))
            kp.counted.append((fd, x, need, same, order))
    if kp.counted:
        kp.flow = (prog.block_of, prog.succ, tuple(rows))
    # jump-table landings of ptxas's program, as fill rows, for the output's own flow
    a2i, roots, _tgt = _cfg._targets(ptexts, paddrs, pmetas)
    for k, ts in _cfg.proven_landings(ptexts, roots, a2i).items():
        fks = inv_any.get(k, ())
        fts = tuple(inv_any[t][0] if inv_any.get(t) else None for t in ts)
        if fks and all(t is not None for t in fts):
            for fk in fks:
                kp.landings[fk] = fts
    return kp


def _same_instruction(text, ptext):
    """The fill row ``text`` is still ptxas's row ``ptext`` as a producer: the same opcode with the
    same modifiers, whatever its registers or guard. regflow's discharge and a text edit can rename
    a register and keep the instruction, whose SET ptxas's waits still rely on; an LDG edited into
    an IADD3 is a new instruction."""
    return _vb.opcode_tok(str(text)) == _vb.opcode_tok(str(ptext))


def _cfg_meta(text):
    from analyze_deps import classify_cached
    return classify_cached(text, allow_guess=True)


def _same_flow(kp, out):
    """The output's control flow is ptxas's: the fill rows of each ptxas block make one output block
    of their own, every output block holds some of them, and the blocks' edges match."""
    pbo, psucc, rows = kp.flow
    m = {}
    for i, o in enumerate(rows):
        if o is None or not 0 <= o < len(pbo):
            continue
        b = out.block_of[i]
        if m.setdefault(pbo[o], b) != b:
            return False
    if len(set(m.values())) != len(m) or set(m.values()) != set(out.block_of):
        return False
    return all({m.get(v) for v in psucc[b]} == set(out.succ[b2]) for b, b2 in m.items())


def _same_queue(kp, out, texts, sets, fd, x, same):
    """The check of a counted DEPBAR that needs no path, for when the issue orders outgrow the flow's
    caps: None when nothing about index ``x`` changed that could weaken ptxas's count at ``fd``,
    else (row, kind or None, why).

    It accepts when the control flow is ptxas's (``_same_flow``), the DEPBAR still counts ``x``
    with a count no larger than ptxas's ``k`` and no new guard, and every event ptxas had pending
    there comes from a fill row of the DEPBAR's own copy that is still its producer, keeps its
    guard exactly, still sets ``x``, and issues in ptxas's relative order, across the whole program
    and against the DEPBAR. Other events may join ``x``.
    Why that keeps every event ptxas's count retired, on every path: the blocks and their edges
    are ptxas's, so each path through the output is a path through ptxas, and on it ptxas's events
    on ``x`` issue in ptxas's order. Where the queue completes in order, the count retires all but
    the newest ``k`` events, and an added event, older or newer, never makes one of ptxas's events
    newer than it was, so none leaves the retired set; a smaller count retires more; and a full
    wait that now retires one of ptxas's events earlier also retires every older one, which is
    stronger. Where completion may be out of order, ptxas's count guaranteed no particular event,
    only that at most ``k`` stay pending, and that bound still holds over ptxas's events when
    others are added. An event that leaves a path (the edit removed it, moved it off ``x``,
    moved it to the other side of the DEPBAR, or guarded it so it may not run) can shift an older
    one into the newest ``k``, so each of those refuses.

    A known limit, which fails closed: an unedited dual copy of a kernel with branches refuses here,
    because the copy puts one ptxas block's rows in two output blocks. SASS Trace's copy, which
    copy_body builds with keep_controls=False so the scheduler fills its control words, may still
    meet this limit."""
    d, k, guard, evs = same
    _full, cnt, _guarded = _depbar_operand(texts[fd])
    if cnt is None or cnt[0] != x:
        return fd, None, "the edited DEPBAR no longer counts that index"
    if cnt[1] > k:
        return fd, None, "the edited DEPBAR's count is larger than the original's"
    g = _vb.guard_of(texts[fd])
    if g and g != guard:
        return fd, None, "the edited DEPBAR has another guard, so it may not run"
    if not kp.flow or not _same_flow(kp, out):
        return fd, None, "the control flow changed"
    last = None
    for p, kind, fps, pguard in evs:
        fp = next((f for f in fps if sets[kind][f] == x), None)
        if fp is None:
            return (fps[0] if fps else fd), kind, (
                "the edit removed the producer or moved it off that index")
        if _vb.guard_of(texts[fp]) != pguard:
            return fp, kind, "the edit changed the producer's guard, so it may not run"
        if (p < d) != (fp < fd):
            return fp, kind, "it now issues on the other side of the DEPBAR"
        if last is not None and last[0] != p and fp < last[1]:
            return fp, kind, "the producers on that index issue in another order"
        last = (p, fp)
    return None


def _counted_miss(kp, out, texts, sets, fd, x, need, same, order):
    """The first (fill row, kind or None, why) ptxas's count at ``fd`` retired that the output's
    may not, or None."""
    for fp, kind in order:
        if fp > fd:
            return fp, kind, "it now issues after the DEPBAR"
    full, _cnt, _guarded = _depbar_operand(texts[fd])
    g = _vb.guard_of(texts[fd])
    if (full >> x) & 1 and (not g or g == same[2]):
        return None  # the edit made the count a full drain of the index, which retires every event
    paths = None
    if need is not None:
        if not need:
            return None
        got = out.counted_seq.get(fd)
        if got is None or got[0] != x:
            r, kind, _rank = min(need)
            return r, kind, "the edited DEPBAR no longer counts that index"
        if g and g != same[2]:
            return fd, None, "the edited DEPBAR has another guard, so it may not run"
        paths = got[2]
    if paths is None:
        # ptxas's orders, or the output's, outgrew the flow's caps
        miss = _same_queue(kp, out, texts, sets, fd, x, same)
        if miss is None:
            return None
        return miss[0], miss[1], "the check gave up on too many paths, and " + miss[2]
    # a needed event missing from an output path counts as retired there: a full wait retired it,
    # or the edit deleted the producer. A known limit: a hand edit of a kept row's control word
    # that moves the producer off the index also drops it from the path, and is not caught here.
    for path in paths:
        done = {(r, kind, rank): dn for r, kind, rank, dn in path}
        for e in sorted(need):
            if done.get(e) is False:
                return e[0], e[1], "it is still among the newest pending events on that index"
    return None


def output_check(kp, texts, addrs, metas, wrtdb, readb, watdb, arch):
    """The refusals ``(rule, i, j, note)`` the output's own flow finds: a counted DEPBAR that no
    longer guarantees an event ptxas's count retired (on some path it is still among the newest
    pending events on its index), and a kept barrier still pending where it leaves through a
    transfer the control flow cannot resolve while a row lost its wait on that index."""
    if not (kp.counted or kp.leaving):
        return []
    his = [(w << WRTDB_SHIFT) | (r << READB_SHIFT) | (t << WATDB_SHIFT)
           for w, r, t in zip(wrtdb, readb, watdb)]
    try:
        out = analyze(texts, his, addrs, metas, kp.landings or None, arch=arch)
    except Exception as e:  # noqa: BLE001 -- no CFG for the output: refuse
        return [("keep-cfg", -1, -1, "the filled program's control flow could not be built "
                 "(%s), so the fill cannot check the barriers it kept" % type(e).__name__)]
    bad = []
    sets = {"w": wrtdb, "r": readb}
    for fd, x, need, same, order in kp.counted:
        miss = _counted_miss(kp, out, texts, sets, fd, x, need, same, order)
        if miss is not None:
            r, kind, why = miss
            if kind is None:
                note = ("row %d's DEPBAR on index %d may no longer retire every barrier the "
                        "original's count retired (%s), so a wait the original had could be lost"
                        % (fd, x, why))
            else:
                note = ("row %d's DEPBAR on index %d no longer guarantees that row %d's %s "
                        "barrier has retired, which the original's count did (%s), so a wait the "
                        "original had would be lost" % (fd, x, r, "write" if kind == "w" else "read",
                                                       why))
            bad.append(("keep-counted", fd, r, note))
            break
    for ft, fp, kind, lost in kp.leaving:
        if (fp, kind) in out.leaving.get(ft, ()):
            bad.append(("keep-transfer", fp, ft,
                        "row %d's barrier is still pending at row %d, a transfer to a target the "
                        "control flow cannot resolve, and the edit cleared row %d's wait on its "
                        "index, so the fill cannot tell whether that wait was the one that retired it"
                        % (fp, ft, lost)))
            break
    return bad


def refill_losses(texts, addrs, metas, before, after, arch):
    """What a refill in place lost of the orderings ptxas's barriers held and no checked dependency explains, as
    refusals ``(rule, i, j, note)``, none when it kept them all. ``before`` and ``after`` are the rows' high control
    words, ptxas's and the refill's. It asks of finished words what a fill here asks of its own plan: each barrier
    ``plan`` keeps is still set on ptxas's index, each row that waited for it still waits, a fence NOP keeps its whole
    wait, and ``output_check`` holds. It is for a planner with a rule of its own for such barriers (the Rust scheduler), because no verifier asks for
    them."""
    wrtdb, readb, watdb = ([fields(h)[k] for h in after] for k in range(3))
    kp = plan(texts, addrs, metas, watdb, ptxas=(texts, before, addrs, list(range(len(texts)))), arch=arch)
    lost = list(kp.refusals)
    for p, kinds in sorted(kp.pins.items()):
        for kind, idx in sorted(kinds.items()):
            if (wrtdb if kind == "w" else readb)[p] != idx:
                lost.append(("keep-set", p, -1, "row %d no longer sets its barrier on index %d, which a wait of the "
                             "original relies on" % (p, idx)))
    for c, mask in sorted(kp.waits.items()):
        lost.append(("keep-wait", c, -1, "row %d no longer waits on the barriers of mask %#x, which the original "
                     "waited for there" % (c, mask)))
    for i, (text, was, now) in enumerate(zip(texts, before, after)):
        if is_fence_nop(text, was) and was & ~now & WAIT_KEEP_MASK:
            lost.append(("keep-fence", i, -1, "row %d is a fence and no longer waits on every barrier the original "
                         "waited for there" % i))
    return lost or output_check(kp, texts, addrs, metas, wrtdb, readb, watdb, arch)
