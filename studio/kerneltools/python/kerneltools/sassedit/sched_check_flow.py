"""Control-flow graph, call-graph, and flow-diff checks extracted from sassedit.sched_check."""
from __future__ import annotations

import hashlib
import os
import re
from collections import Counter

def _stall(word: int) -> int:
    return int(_cubin.decode_control_word(word)["stall"])


def _moved(k: int, o: int, origin_of) -> bool:
    """Whether row ``k`` no longer follows its source predecessor; new rows between are skipped."""
    j = k - 1
    while j >= 0 and origin_of(j) is None:
        j -= 1
    return o != 0 if j < 0 else origin_of(j) != o - 1


_HEX = re.compile(r"0x[0-9a-fA-F]+")


def _control_rows(texts: list[str]):
    """{row: (text without hex, successors)} of every control row, or None when the CFG is unvouched."""
    g = _vouched_cfg(texts)
    if g is None:
        return None
    try:
        from sass_sched.cfg import ends_block, metas_for
        roots = [m[3] for m in metas_for([t.split(";", 1)[0].strip() for t in texts])]
    except Exception:
        return None
    norm = lambda t: " ".join(_HEX.sub("", t.split(";", 1)[0]).split())  # noqa: E731
    out = {}
    for b, (s, e) in enumerate(g.blocks):
        edges = sorted(g.raw_succ.get(b) or ())
        if e > s and edges != [(b + 1, "ft")]:
            out[e - 1] = (norm(texts[e - 1]), sorted(g.blocks[v][0] for v, _k in edges))
        for k in range(s, e):
            if k not in out and (ends_block(roots[k]) or roots[k] == "BSSY"):
                out[k] = (norm(texts[k]), None)
    return out


#: the routes past a refusal of ``_control_change`` on the call graph, or of a changed LEPC on either
#: graph
_FLOW_ROUTE = ("give this window its fix, or let the scheduler place the changed rows' words: "
               "text-edit --ctrl-mode auto")


def _control_change(before_rows: list[str], after_rows: list[str], origin_of,
                    edited=(), cfg=None) -> str | None:
    """Why the edit adds, removes or rewrites a control row or a LEPC (``_lepc_change``, on either
    graph), or None; an unvouched CFG counts as a change. A kernel sass_sched.cfg does not vouch for (a
    CALL, RET or collective region) is compared on ``_call_graph``, as ``_flow_rows_changed``
    compares it, while each CALL is a leaf call the ``edited`` rows leave alone (``_callee_why``);
    before, ptxas's tcgen05 dealloc guardrail CALLs refused every pinned edit to their kernel.
    A control row that compares equal through the origin map, such as a helper's RET whose literal the
    retargeter rebased after a row inserted above it, is no edit of its callee here; it still counts on
    every window path through it (``window_touches``). A jump table on either side still refuses: its
    landings come from the cubin's records, not from the rows, so a rewritten table load would go
    unseen. ``cfg``: ``window_touches``' cache, which keeps the edited kernel's call graph."""
    ca, cb = _control_rows(after_rows), _control_rows(before_rows)
    graph = None
    if ca is None or cb is None:
        sides = (("edited", after_rows), ("input", before_rows))
        jt = next(((s, k, t) for s, rows in sides for k, t in enumerate(rows)
                   if _opcode(t).startswith(("BRX", "JMX"))), None)
        if jt:
            return ("row [%d] `%s` of the %s kernel is a jump table, whose landings come from the "
                    "cubin's jump-table records and not from the edited rows, so a rewritten table "
                    "load would go unseen and nothing shows the edit kept every path (%s)"
                    % (jt[1], jt[2].split(";", 1)[0].strip(), jt[0], _FLOW_ROUTE))
        (ga, wa), (gb, wb) = _sc._call_graph_why(list(after_rows)), _sc._call_graph_why(list(before_rows))
        if cfg is not None:
            cfg["callgraph"] = ga
        if ga is None or gb is None:
            side, why = ("edited", wa) if ga is None else ("input", wb)
            unv, rows = sides[0] if ca is None else sides[1]
            return ("the %s kernel's control flow cannot be followed: in its call graph %s, and the "
                    "call graph stands in because sass_sched.cfg cannot vouch for %s edges (%s), so "
                    "nothing shows the edit kept every path (%s)"
                    % (side, why, "its" if unv == side else "the %s kernel's" % unv,
                       _followed_cfg(rows)[1] or "its rows could not be classified", _FLOW_ROUTE))
        graph = ga
        ca, cb = _graph_rows(list(after_rows), ga), _graph_rows(list(before_rows), gb)
    ca, cb = _routing(ca, after_rows), _routing(cb, before_rows)
    diff, seen = _flow_diff(ca, cb, len(after_rows), len(before_rows), origin_of)
    if diff:
        k = min(diff)
        return diff[k] % ("[%d] %s" % (k, _opcode(after_rows[k])))
    why = graph is not None and _callee_why(graph, after_rows, set(edited) - set(ca))
    if why:
        return ("the edited kernel's CALLs are not leaf calls the edit leaves alone (%s), so "
                "nothing shows the edit kept every path (%s)" % (why, _FLOW_ROUTE))
    gone = sorted(set(cb) - seen)
    if gone:
        return "the edit removes control flow (input row [%d] %s)" % (
            gone[0], _opcode(before_rows[gone[0]]))
    why = _lepc_change(before_rows, after_rows, origin_of)
    return why and ("%s, a return address no graph here follows, so nothing shows the edit kept every "
                    "path (%s)" % (why, _FLOW_ROUTE))


def _spacing_drop(f: dict, base_spacing: dict, key) -> str | None:
    """Why ``f`` is shorter than the input's copy, or None (the verifier caps spacing at 16)."""
    sp, was = f.get("spacing"), base_spacing.get(key)
    if sp is None or was is None or sp >= was:
        return None
    return "its issue spacing drops from %d to %d cycles" % (was, sp)


def _pair_rewritten(f: dict, rows: list[str], base_rows: list[str], origin_of) -> str | None:
    """Why a sub-floor window record's pair changed opcode root, or None. The WAR floor follows the
    roots, so STG -> LDS R7 at 3 rewritten to STG -> IADD3 R7 (floor 6) would read as the same record."""
    for role in ("producer", "consumer"):
        k = f[role]
        o = origin_of(k)
        if o is None or not (0 <= k < len(rows) and 0 <= o < len(base_rows)):
            continue
        now, was = (_opcode(t).split(".", 1)[0] for t in (rows[k], base_rows[o]))
        if now != was:
            return "its %s [%d] is now %s (was %s), which can raise its floor" % (role, k, now, was)
    return None


def _raw_stall(cw: dict) -> int:
    return int(cw["stall"])


def _issue_gap(cw: dict) -> int:
    """A control word's issue cycles by the scheduler's law (sass-isa analyze_deps.effective_issue_gap):
    a cleared yield holds a stall of 0 or 1 to 2, so setting it shortens the row."""
    return max(int(cw["stall"]), 2 if int(cw["yield"]) == 0 else 1)


def _run_stall(k: int, rows: list[str], after: list[int], origin_of, count=_raw_stall) -> int:
    """Row ``k``'s stall to the next kept row on its fall-through: its own plus the inserted
    rows' after it, through the first control row among them (a taken edge may skip the rest); its own
    alone when ``k`` is a control row. ktime's exact mode moves a kept row's stall onto the clock row
    it inserts after it, so the window's kept rows issue no sooner. ``count`` reads each row: raw
    stalls, as verify_barriers counts spacing, or the issue law; a row must keep both."""
    from rsi_core import pristine_waiver as _pw
    from rsi_core import sass_text as _st

    def control(r: int) -> bool:
        t = rows[r] or ""
        return _pw.opcode_root(t) in _CONTROL_ROOTS or \
            _st.PCREL_RE.match(t.split(";", 1)[0].strip()) is not None

    total = count(_cubin.decode_control_word(after[k]))
    if control(k):
        return total
    r = k + 1
    while r < len(rows) and origin_of(r) is None:
        total += count(_cubin.decode_control_word(after[r]))
        if control(r):
            break
        r += 1
    return total


def _window_shrunk(f: dict, marks, rows: list[str], cfg: dict, before: list[int],
                   after: list[int], origin_of) -> str | None:
    """Why the input's spacing no longer vouches for window record ``f``: an edited window row issues
    sooner, waits on fewer scoreboards, or sets others. Spacing stops counting at 16, so the rows decide."""
    for k in marks:
        if not window_touches(f, [k], rows, cfg):
            continue
        o = origin_of(k)
        if o is None:
            continue
        now, was = (_cubin.decode_control_word(w) for w in (after[k], before[o]))
        # the consumer's own stall runs after it issues; a stall the inserted rows after it carry
        # still spaces the window. Judged by raw stalls and by the issue law, so a yield
        # bit set on a stall-0 or stall-1 row shortens it too
        if (k != f["consumer"] or k == f["producer"]) and any(
                count(now) < count(was) and _run_stall(k, rows, after, origin_of, count) < count(was)
                for count in (_raw_stall, _issue_gap)):
            return "[%d] issues sooner (a lower stall or issue gap than its source row's)" % k
        if _moved(k, o, origin_of):
            return "a row was moved or removed before [%d]" % k
        # one record per pair: a path a wait covered in the input hides behind the input's record
        lost = int(was["wait_mask"]) & ~int(now["wait_mask"])
        if lost:
            return "[%d] waits on fewer scoreboards than its source row (drops %s)" % (
                k, ",".join("B%d" % b for b in range(6) if lost >> b & 1))
        # a wait in the window may cover the pair through another row's scoreboard
        if any(int(now[x]) != int(was[x]) for x in ("rd_barrier", "wr_barrier")):
            return "[%d] sets other scoreboards than its source row" % k
    return None

# control transfers sass_sched.cfg does not model: its back edges are unvouched
_CFG_UNMODELED = frozenset(("CALL", "CALLU", "CALLA", "RET", "RETU", "LONGJMP"))


_CFG_UNMODELED_PREFIXES = ("BRX", "JMX", "JCAL")


def _followed_cfg(texts: list[str]):
    """``(cfg, None)``, or ``(None, why)``: the graph sass_sched.cfg vouches for, or why it declines, naming
    the first row of every construct it does not model, because removing one kind leaves the kernel declined
    while another remains."""
    pair, why = _graph_with_metas(texts)
    return (pair[0] if pair is not None else None), why


def _graph_with_metas(texts: list[str]):
    """Return the accepted graph and the exact classifications that built it together."""
    if not _sched.stall_on_path():
        return None, "the scheduler bundle is not on this host"
    try:
        from sass_sched.cfg import build_cfg, metas_for
        ctx = [t.split(";", 1)[0].strip() for t in texts]
        metas = metas_for(ctx)
        unmodeled: dict[str, list[int]] = {}
        for i, m in enumerate(metas):
            if m[3] in _CFG_UNMODELED or m[3].startswith(_CFG_UNMODELED_PREFIXES):
                unmodeled.setdefault(m[3], []).append(i)
            elif m[3] == "WARPSYNC" and ".COLLECTIVE" in ctx[i]:
                unmodeled.setdefault("WARPSYNC.COLLECTIVE", []).append(i)
        if unmodeled:
            return None, _unmodeled_why(ctx, unmodeled)
        stats: Counter = Counter()
        cfg = build_cfg(ctx, [16 * i for i in range(len(ctx))], metas, stats=stats)
    except Exception as exc:  # a graph that cannot be built vouches for nothing
        return None, "its graph could not be built (%s)" % type(exc).__name__
    if stats["bra_unresolved"] or stats["term_indirect"] or stats["bssy_unresolved"]:
        return None, _unresolved_why(ctx, metas, stats)
    return (cfg, metas), None


def _unmodeled_why(ctx: list[str], unmodeled: dict[str, list[int]]) -> str:
    """Each construct's first row and how many more of it there are, in row order."""
    parts = []
    for kind, rows in sorted(unmodeled.items(), key=lambda kv: kv[1][0]):
        more = " (and %d more %s row%s)" % (len(rows) - 1, kind, "" if len(rows) == 2 else "s") if len(rows) > 1 else ""
        parts.append("row [%d] `%s`%s" % (rows[0], ctx[rows[0]], more))
    return "%s %s sass_sched.cfg does not model" % (
        ", ".join(parts), "is a transfer" if sum(map(len, unmodeled.values())) == 1 else "are transfers")


def _unresolved_why(ctx: list[str], metas: list, stats: Counter) -> str:
    """The first branch whose target names no row, else what build_cfg counted (a BSYNC's dropped resume or
    an ENDCOLLECTIVE with no region)."""
    from rsi_core import sass_text as _st
    for k, t in enumerate(ctx):
        if metas[k][3] == "BRA":
            m = _st.PCREL_RE.match(t)
            target = m.group("target") if m else ""
            target = int(target, 16) if re.fullmatch(r"0x[0-9a-fA-F]+", target) else None
            if target is None or target % 16 or not 0 <= target // 16 < len(ctx):
                return "row [%d] `%s` branches to a target that names no row" % (k, t)
    return "sass_sched.cfg left edges unresolved (%s)" % ", ".join(
        "%s %d" % (key, stats[key]) for key in ("bra_unresolved", "term_indirect", "bssy_unresolved") if stats[key])


def _vouched_cfg(texts: list[str]):
    return _followed_cfg(texts)[0]


# the call graphs one session keeps (_call_graph_why): an apply builds the input's and the edit's, and the
# next apply of the same workspace reuses the input's
_CALL_GRAPHS_MAX = 4


def _scoped_cfg_key(texts: list[str], engine=None):
    """``(key, held)``: what the scheduler's walk and CFG of ``texts`` read besides the texts, for a cache
    that keeps their answers across applies, and the objects the cached value must keep alive so
    no id in the key is reused; ``(None, None)`` when some part cannot be read (keep nothing then). The
    scheduler's part is sass_sched.kept_answer_key's (share_scope's contract: the landings and traps in
    scope for these texts, the environment, the dependency catalog, the predictor policy and the
    classifier's tables in ``engine``'s resource scope, the silicon rules and the timing law); this
    adds the material SM, which the apply reads."""
    try:
        from sass_sched import kept_answer_key  # any failure to load the scheduler keys nothing
        key, held = kept_answer_key(texts, engine)
        if key is None:
            return None, None
        key = (key, _session.material_sm())
        hash(key)  # an SM that is no hashable value keys nothing
        return key, held
    except Exception:  # noqa: BLE001 - an unreadable part keys nothing
        return None, None


def _share_check(cached, fresh) -> None:
    """SASS_SCHED_SHARE_CHECK=1 (sass_sched.share_scope's check): a cached answer a fresh one does not
    equal raises, so a key that misses an input fails loudly in the tests that run with it."""
    import sass_sched
    raise sass_sched.KeptAnswerDiffers(
        "a cached answer of sched_check differs from a fresh one: its key misses an input "
        "(%s versus %s)" % (repr(cached)[:200], repr(fresh)[:200]))


def _graphs_equal(a, b) -> bool:
    return a[1] == b[1] and (a[0] is None) == (b[0] is None) and (
        a[0] is None or (dict(a[0]) == dict(b[0]) and a[0].calls == b[0].calls and a[0].rets == b[0].rets))


def _call_graph_why(texts: list[str]):
    """``_build_call_graph_why``, cached per session by the texts and ``_scoped_cfg_key``. Only a graph
    that was built is kept: a refusal may be this process's alone (a proof that raised reads as an
    unproven RET). The graph is shared: callers only read it."""
    if not _sched.stall_on_path():
        return None, "the scheduler bundle is not on this host"
    texts = [str(t) for t in texts]
    scoped, held = _scoped_cfg_key(texts)
    if scoped is None:
        return _sc._build_call_graph_why(texts)
    key = (hashlib.sha256("\0".join(texts).encode()).hexdigest(), len(texts), scoped)
    sess = _session.current()
    with sess.call_graphs_lock:  # threads share a session
        hit = sess.call_graphs.get(key)
        if hit is not None:
            sess.call_graphs[key] = sess.call_graphs.pop(key)  # most recent last
    if hit is not None:
        if os.environ.get("SASS_SCHED_SHARE_CHECK") == "1":
            fresh = _sc._build_call_graph_why(texts)
            if not _graphs_equal(hit[0], fresh):
                _share_check(hit[0], fresh)
        return hit[0]
    got = _sc._build_call_graph_why(texts)
    # kept only under the state it was built in: a knob or file that changed during the build would
    # file the answer under a key it was not made with (as barrier_flow's _kept_reach checks)
    if got[0] is not None and _scoped_cfg_key(texts)[0] == scoped:
        with sess.call_graphs_lock:
            sess.call_graphs[key] = (got, held)
            while len(sess.call_graphs) > _CALL_GRAPHS_MAX:
                sess.call_graphs.pop(next(iter(sess.call_graphs)))
    return got


def _build_call_graph_why(texts: list[str]):
    """``(graph, None)``, or ``(None, why)`` naming the first unproven edge's row. The graph is
    ``{row: successor rows}`` at row grain for a kernel ``_vouched_cfg`` does not vouch for (a CALL,
    RET, jump table or collective region). A CALL.REL goes to
    its callee and past it; a RET or jump table to the landings sass_sched.retaddr proves; a BSYNC to the
    resume rows sass_sched.cfg.bsync_resume pairs (the model of record's pairing); an ENDCOLLECTIVE back
    to its regions' WARPSYNC.COLLECTIVE (sass_sched.cfg.collective_regions); every row that may skip
    (rsi_core's may_fall_through) to the next too. A CALL.ABS only goes past itself, as the model has it.
    The graph's ``calls`` ({CALL.REL row: callee row}) and ``rets`` ({RET row: its proven returns}) let a
    walk carry the CALLs it entered (``_call_path_rows``)."""
    from rsi_core import sass_text as _st
    if not _sched.stall_on_path():
        return None, "the scheduler bundle is not on this host"
    n = len(texts)
    try:
        from sass_sched import cfg as _scfg
        ctx = [t.split(";", 1)[0].strip() for t in texts]
        metas = _scfg.metas_for(ctx)
        roots = [m[3] for m in metas]
        addrs = [16 * i for i in range(n)]
        resolved = _waiver._proven_transfers(texts, addrs)
        # the context files the tables' landings under the texts as given, not these: name them outright
        tables = {k: tuple(ts) for k, ts in resolved.items()
                  if roots[k].startswith(("BRX", "JMX"))}
        resume = _scfg.bsync_resume(ctx, addrs, metas, landings=tables)
        row_of = {a: i for i, a in enumerate(addrs)}.get
        label, own = _scfg.collective_regions(roots, ctx, row_of)
    except Exception as exc:
        return None, "it could not be built (%s)" % type(exc).__name__

    def target(k):
        m = _st.PCREL_RE.match(ctx[k])
        if m is None:
            return None
        try:
            a = int(m.group("target"), 0)
        except ValueError:
            return -1
        return a // 16 if a % 16 == 0 and 0 <= a // 16 < n else -1

    def no(k, why):
        return None, "row [%d] `%s` %s" % (k, ctx[k], why)
    succ, calls, rets = _CallGraph(), {}, {}
    for k, t in enumerate(ctx):
        root = roots[k]
        skip = _st.may_fall_through(t)
        nxt = [k + 1] if k + 1 < n else []
        if root in ("EXIT", "KILL"):
            out = nxt if skip else []
        elif root.startswith(("RET", "BRX", "JMX")):
            if k not in resolved:
                return no(k, "lands where sass_sched.retaddr proves no landing" if root.startswith("RET")
                          else "is a jump table whose landings no jump-table record in scope names")
            out = list(resolved[k]) + (nxt if skip else [])
            if root.startswith("RET"):
                rets[k] = tuple(resolved[k])
        elif root in ("BRA", "JMP"):
            # an absolute JMP's trailing literal names its row, as sass_sched.cfg reads it
            tg = target(k) if root == "BRA" else _scfg.branch_target(ctx[k], row_of)
            if tg is None or tg < 0:
                return no(k, "branches to a target that names no row")
            out = [tg] + (nxt if skip else [])
        elif root == "CALL":
            if ".ABS" in t.split(None, 1)[0]:
                out = nxt
            else:
                tg = target(k)
                if tg is None or tg < 0:
                    return no(k, "calls a target that names no row")
                out = [tg] + nxt
                calls[k] = tg
        elif root == "WARPSYNC" and ".COLLECTIVE" in t:
            if label.get(k) is None:
                return no(k, "has no collective region")
            out = nxt + [label[k]]
        elif root == "ENDCOLLECTIVE":
            if own.get(k) is None:
                return no(k, "ends no collective region")
            out = nxt + list(own[k])
        elif root == "BSYNC":
            r = resume.get(k)
            if r is None or r[1]:
                return no(k, "resumes where the model pairs no BSSY")
            out = nxt + list(r[0])
        elif root == "BPT" and _opcode(t) == "BPT.TRAP":
            # a trap ends the warp, or a debugger resumes it at the next row, so the fall-through
            # covers both: more paths, never fewer, as stall_paths walks it (sass_sched/CFG.md "Traps")
            out = nxt
        elif root in ("CALLU", "CALLA", "JCAL", "LONGJMP", "BPT", "RTT"):
            return no(k, "is a transfer the call graph does not model")
        else:
            out = nxt
        succ[k] = list(dict.fromkeys(x for x in out if 0 <= x < n))
    succ.calls, succ.rets = calls, rets
    return succ, None


class _CallGraph(dict):
    """``_call_graph``'s ``{row: successor rows}``, with its ``calls`` and ``rets``."""
    calls: dict
    rets: dict


def _callee_why(g, rows: list[str], edited) -> str | None:
    """Why ``_call_graph`` ``g`` holds a CALL that is not a leaf call ``edited`` leaves alone, or None.
    Each CALL must be a CALL.REL (a CALL.ABS runs code the graph does not hold), and its callee (the rows
    it reaches before its RETs return) must be entered only by CALLs, hold no CALL of its own and hold no
    edited row. sass_sched.retaddr has already proven each RET's landings, and it refuses a CALL in a
    callee it walks, but it walks a callee only to prove a RET, so one that never returns is checked
    here alone."""
    body: dict = {}
    for call, entry in sorted(g.calls.items()):
        todo = [entry]
        while todo:
            k = todo.pop()
            if k not in body:
                body[k] = call
                todo.extend(y for y in g.get(k, ()) if y not in g.rets.get(k, ()))
    for k, t in enumerate(rows):
        if _opcode(t).split(".", 1)[0] == "CALL":
            if k in body:
                return "the callee of the CALL at [%d] holds a CALL of its own ([%d])" % (body[k], k)
            if k not in g.calls:
                return "row [%d] `%s` calls code outside the kernel" % (k, _opcode(t))
        into = [y for y in g.get(k, ()) if y in body and g.calls.get(k) != y and k not in body]
        if into:
            return "row [%d] enters the callee of the CALL at [%d] other than by a CALL" % (k, body[into[0]])
    hit = sorted(set(edited) & set(body))
    if hit:
        return "the edit touches row [%d], inside the callee of the CALL at [%d]" % (hit[0], body[hit[0]])
    return None


def _call_path_rows(p: int, c: int, rows: list[str], cfg: dict):
    """``_path_rows`` on ``_call_graph``: the rows on some path from ``p`` to its first reach of ``c``,
    both included; None when the graph is unproven or no path reaches ``c``. A path carries the CALLs it
    entered (rsi_core.pristine_waiver.call_context_step), so a RET goes back only to its own CALL's
    continuation: soft_fail's RET in t007_layer otherwise led a 10-row window through every call site
    of the kernel. A walk that starts inside a callee returns to every call site."""
    from rsi_core import pristine_waiver as _pw
    if "callgraph" not in cfg:
        cfg["callgraph"] = _sc._call_graph(rows)
    succ = cfg["callgraph"]
    if succ is None or not (0 <= p < len(rows) and 0 <= c < len(rows)):
        return None
    calls, rets = getattr(succ, "calls", {}), getattr(succ, "rets", {})
    start = (p, ())
    # forward over (row, stack) states, stopping at each reach of c; then back from those reaches
    seen, ends, back, todo = {start}, set(), {}, [start]
    while todo:
        k, st = todo.pop()
        nxt = _pw.call_context_step(k, list(succ.get(k, ())), st, callee=calls.get(k),
                                    returns=rets.get(k))
        for y in nxt:
            back.setdefault(y, set()).add((k, st))
            if y[0] == c:
                ends.add(y)
            elif y not in seen:
                seen.add(y)
                todo.append(y)
    if not ends:
        return None
    on, todo = set(ends), list(ends)
    while todo:
        for u in back.get(todo.pop(), ()):
            if u not in on:
                on.add(u)
                todo.append(u)
    return {k for k, _st in on} | {p, c}


def _call_reach(texts: list[str]):
    """The rows a path from row 0 reaches on ``_call_graph`` (None: unproven)."""
    succ = _sc._call_graph(texts)
    if succ is None:
        return None
    seen: set = set()
    todo = [0]
    while todo:
        k = todo.pop()
        if k in seen or not 0 <= k < len(texts):
            continue
        seen.add(k)
        todo.extend(succ.get(k, ()))
    return seen


def bsync_resume(texts: list[str], addrs: list[int]):
    """``{BSYNC row: (resume rows, unresolved)}`` from the verifier's CFG; None without one (every BSYNC
    unresolved)."""
    if not _sched.stall_on_path():
        return None
    try:
        from sass_sched.cfg import bsync_resume as _resume, metas_for
        ctx = [t.split(";", 1)[0].strip() for t in texts]
        return _resume(ctx, list(addrs), metas_for(ctx))
    except Exception:
        return None


def _back_edges(texts: list[str]):
    cfg = _vouched_cfg(texts)
    if cfg is None:
        return None
    return sorted((cfg.blocks[src][1] - 1, cfg.blocks[dst][0]) for src, dst in cfg.back_edges)


# sass_sched.cfg's block ends
_RUN_ENDS = frozenset(("BRA", "BRX", "BRXU", "JMP", "JMX", "JMXU", "EXIT", "RET", "RETU",
                       "CALL", "CALLU", "CALLA", "KILL", "BREAK", "BSYNC", "WARPSYNC",
                       "ENDCOLLECTIVE", "JCAL", "LONGJMP"))


def _straight(rows: list[str], p: int, c: int) -> bool:
    return not any(_opcode(rows[k]).split(".", 1)[0] in _RUN_ENDS for k in range(p, c))


def _path_rows(p: int, c: int, rows: list[str], cfg: dict, every: bool = False):
    """The rows on some path from ``p`` to its first reach of ``c`` (``p >= c``: around a loop);
    ``every`` keeps the blocks every path passes. None when no vouched path exists."""
    if "graph" not in cfg:
        cfg["graph"] = _vouched_cfg(rows)
    g = cfg["graph"]
    if g is None and not every:
        # a CALL or RET: the row-grain graph whose every edge is proven
        return _call_path_rows(p, c, rows, cfg)
    if g is None or not (0 <= p < g.n and 0 <= c < g.n):
        return None
    bp, bc = g.block_of[p], g.block_of[c]
    if bp == bc and p < c:
        return set(range(p, c + 1))
    seen, todo = set(), [v for v, _k in g.succ[bp]]
    while todo:
        b = todo.pop()
        if b in seen:
            continue
        seen.add(b)
        if b != bc:
            todo.extend(v for v, _k in g.succ[b])
    if bc not in seen:
        return None
    on, todo = set(), [bc]
    while todo:
        b = todo.pop()
        for u, _k in g.pred[b]:
            if u in seen and u not in on and u != bc:
                on.add(u)
                todo.append(u)
    if every:
        on = {x for x in on if not _reaches(g, bp, bc, seen, avoid=x)}
    out = set(range(p, g.blocks[bp][1])) | set(range(g.blocks[bc][0], c + 1))
    for b in on:
        out |= set(range(*g.blocks[b]))
    return out


def _reaches(g, bp: int, bc: int, inside: set, avoid: int) -> bool:
    seen, todo = set(), [v for v, _k in g.succ[bp]]
    while todo:
        b = todo.pop()
        if b == bc:
            return True
        if b in seen or b == avoid or b not in inside:
            continue
        seen.add(b)
        todo.extend(v for v, _k in g.succ[b])
    return False

# rows that move control or name a pc (``_flow_rows_changed``): the block ends, a BSSY / BMOV a BSYNC
# pairs with, an LEPC return address
_FLOW_ROOTS = _RUN_ENDS | frozenset(("BSSY", "BMOV", "LEPC"))


def _lepc_landings(rows: list[str]) -> dict:
    """``{row: the row its literal names, -1 for none}`` for each LEPC of ``rows``, in the spelling of
    the scheduler's texts (``_sched_texts``, sched.SCHED_LEPC), as sass_sched.cfg's
    control_flow_change reads it: a displacement from the LEPC's own pc, so ``LEPC R20, 0x20`` at row
    k names row k + 2. A literal that is no multiple of 16 names no row."""
    out = {}
    for k, t in enumerate(rows):
        if _opcode(t).split(".", 1)[0] == "LEPC":
            m = _common.LEPC_RE.match((t or "").split(";", 1)[0].strip())
            try:
                pc = int(m.group("target"), 0) + (16 * k if _sched.SCHED_LEPC == "displacement" else 0)
            except (AttributeError, ValueError):
                pc = -1
            out[k] = pc // 16 if pc % 16 == 0 and 0 <= pc < 16 * len(rows) else -1
    return out


def _fwd(r: int, n: int, origin_of):
    """Row ``r`` of an ``n``-row edited kernel as the input row it falls into (an inserted row reads as
    the next original row), "end" past the last row, None before the first."""
    while 0 <= r < n and origin_of(r) is None:
        r += 1
    return origin_of(r) if 0 <= r < n else ("end" if r >= n else None)


def _lepc_change(before_rows: list[str], after_rows: list[str], origin_of, la=None) -> str | None:
    """Why the edit adds, removes or rewrites a LEPC, or None. A LEPC bakes the pc that code no graph
    here follows returns to (a CALL.ABS's callee, a trap an RPCMOV aims), so no row stands for such a
    change: each LEPC must keep its text and its landing (``_lepc_landings``, through ``_fwd``), and a
    literal that names no row is compared as written. Only a landing change of a LEPC in ptxas's
    system-call shape in both kernels (``_common.syscall_call_row``, the pair edits._syscall_return_call
    proves: an unguarded ``LEPC R20`` naming the row after an unguarded CALL.ABS.NOINC below it) is let
    pass, as on main, because that row deleted or replaced by a new one is a change at the CALL: its
    successor in the graphs, or, row by row where a CALL.ABS has no successor, the moved or new landing
    row itself, which puts each window across it in play. ``la``: ``_lepc_landings(after_rows)``, when
    the caller has it."""
    la, lb = _lepc_landings(after_rows) if la is None else la, _lepc_landings(before_rows)

    def key(t, r):
        body = (t or "").split(";", 1)[0].strip()
        return " ".join(_HEX.sub("", body).split()) if r >= 0 else body

    def past_call(rows, k, r):
        return _common.syscall_call_row(rows, [hex(16 * j) for j in range(len(rows))], k, 16 * r) is not None
    for k, r in la.items():
        o = origin_of(k)
        if o not in lb:
            return "the edit adds the LEPC at [%d]" % k
        if key(after_rows[k], r) != key(before_rows[o], lb[o]) or (
                r >= 0 and _fwd(r, len(after_rows), origin_of) != lb[o]
                and not (past_call(after_rows, k, r) and past_call(before_rows, o, lb[o]))):
            return "the edit rewrites the LEPC at [%d] or moves the row it returns to" % k
    gone = sorted(set(lb) - set(map(origin_of, la)))
    return "the edit removes the input's LEPC at [%d]" % gone[0] if gone else None


def _graph_rows(rows: list[str], succ: dict) -> dict:
    """``_control_rows`` on ``_call_graph``: ``{row: (text without hex, successors)}`` for every row
    whose edges are not one fall-through, and every flow root (a BSSY arms a BSYNC's resume). A
    CALL.ABS keeps its text as written: its literal, if it has one, names code outside the kernel. A
    LEPC's literal is ``_lepc_change``'s."""
    out = {}
    for k, t in enumerate(rows):
        body = (t or "").split(";", 1)[0].strip()
        s_ = sorted(succ.get(k, ()))
        root = _opcode(body).split(".", 1)[0]
        if s_ != [k + 1] or root in _FLOW_ROOTS:
            out[k] = (body if root == "CALL" and ".ABS" in _opcode(body)
                      else " ".join(_HEX.sub("", body).split()), s_)
    return out


def _routing(ctl: dict, rows: list[str]) -> dict:
    """``ctl`` (``_control_rows`` or ``_graph_rows``) without the rows that have no successor and are no
    flow root. The last row is listed whatever it is, and a pad NOP off the end is no control flow: a
    row appended after it would otherwise read as removed and added control."""
    return {k: v for k, v in ctl.items()
            if v[1] != [] or _opcode(rows[k]).split(".", 1)[0] in _FLOW_ROOTS}


def _flow_diff(ca: dict, cb: dict, n: int, nb: int, origin_of, skip=None) -> tuple[dict, set]:
    """``({row: why, as a template for "[row] OPCODE"}, the input rows matched)``: each row of ``ca``,
    the ``n``-row edited kernel's control rows, that the edit adds (unless ``skip(row)`` says that
    inserted row is no change), makes control flow, or changes against ``cb``, the ``nb``-row input's:
    its text, or its successors through ``_fwd``."""
    def fwd(r):
        return _fwd(r, n, origin_of)

    diff, seen = {}, set()
    for k in sorted(ca):
        o = origin_of(k)
        if o is None:
            if skip is None or not skip(k):
                diff[k] = "the edit adds control flow (%s)"
        elif o not in cb:
            diff[k] = "the edit makes %s control flow"
        else:
            seen.add(o)
            (txt, succ), (btxt, bsucc) = ca[k], cb[o]
            if txt != btxt or (None if succ is None else sorted(map(str, map(fwd, succ)))) != (
                    None if bsucc is None else sorted(str(r) if 0 <= r < nb else "end" for r in bsucc)):
                diff[k] = "the edit changes the control flow at %s (its text or its targets)"
    return diff, seen


def _reached(ctl: dict, n: int) -> set:
    """The rows of an ``n``-row program a path from row 0 reaches by ``_control_rows``' edges (a row
    not listed, or listed with no edges, falls through). Sound only on a graph that holds every edge."""
    seen: set = set()
    todo = [0]
    while todo:
        k = todo.pop()
        if not 0 <= k < n or k in seen:
            continue
        seen.add(k)
        succ = ctl[k][1] if k in ctl else None
        todo.extend(succ if succ is not None else (k + 1,))
    return seen


def _flow_rows_changed(before_rows: list[str], after_rows: list[str],
                       origin_of, unreached=frozenset(), sides=None) -> tuple[set, bool]:
    """``(rows, everywhere)``: the rows of ``after_rows`` where the edit adds, rewrites or retargets
    control flow, and True when no edited row stands for the change (a removed control row, one side's
    edges unproven, a LEPC added, removed or changed: ``_lepc_change``). Compared as ``_control_rows``
    when sass_sched.cfg vouches for both, else on ``_call_graph``, else row by row (the
    ``_FLOW_ROOTS`` rows and pc-relative literals). Hex literals drop from the text compare; an inserted
    non-control row, or an inserted forward branch over inserted rows only, is no change.
    ``unreached``: removed input rows the caller proved route no path (the copy image's,
    ``_copy_twins``). ``sides``, a dict: its ``one_sided`` says whether only one program's edges
    were known."""
    from rsi_core import sass_text as _st
    n = len(after_rows)

    def rows_of(rows):
        out = {}
        for k, t in enumerate(rows):
            body = (t or "").split(";", 1)[0].strip()
            m = _st.PCREL_RE.match(body)
            if m is None and _opcode(body).split(".", 1)[0] not in _FLOW_ROOTS:
                continue
            tgt = None
            if m is not None:
                try:
                    tgt = [int(m.group("target"), 0) // 16]
                except ValueError:
                    tgt = None
            out[k] = (" ".join(_HEX.sub("", body).split()), tgt)
        return out

    ca, cb = _control_rows(after_rows), _control_rows(before_rows)
    one_sided = False
    if ca is None or cb is None:
        # a CALL, RET or jump table: compare each row's proven successors, so a new RET landing, BSYNC
        # resume or jump-table case off the window's path is still a change
        ga, gb = _sc._call_graph(list(after_rows)), _sc._call_graph(list(before_rows))
        if ga is not None and gb is not None:
            ca, cb = _graph_rows(list(after_rows), ga), _graph_rows(list(before_rows), gb)
        elif (ca is None and ga is None) != (cb is None and gb is None):
            # one program's edges known and the other's not: the change has no place
            one_sided = True
    vouched = ca is not None and cb is not None
    reach = _reached(cb, len(before_rows)) if vouched else None
    if not vouched:
        ca, cb = rows_of(after_rows), rows_of(before_rows)
    else:
        ca, cb = _routing(ca, after_rows), _routing(cb, before_rows)
    land = _lepc_landings(after_rows)

    def body_of(k):
        return (after_rows[k] or "").split(";", 1)[0].strip()

    def target_of(k):
        if k in land:
            return land[k] if land[k] >= 0 else None
        m = _st.PCREL_RE.match(body_of(k))
        try:
            return int(m.group("target"), 0) // 16 if m is not None else None
        except ValueError:
            return None

    def terminal(k):
        # control never falls through: an EXIT, RET or KILL, or a bare BRA / BRA.U / JMP with a target,
        # that may not skip (`EXIT P0`, `EXIT !PT`, `KILL P0` fall through)
        b = body_of(k)
        if _st.may_fall_through(b):
            return False
        if _opcode(b).split(".", 1)[0] in ("EXIT", "RET", "KILL"):
            return True
        return _opcode(b) in ("BRA", "BRA.U", "JMP") and target_of(k) is not None

    # detached inserted runs that end the warp (ktime's exit-stamp block, from a `BRA.U !UP3` before
    # each EXIT): entered only after a terminal row or by an inserted branch, no control row but a last
    # unguarded EXIT, so a path into one never reaches another original row
    into = {}
    for k in range(n):
        if origin_of(k) is not None:
            t = target_of(k)
            if t is not None:
                into[t] = k
    exit_run = set()
    k = 0
    while k < n:
        if origin_of(k) is not None:
            k += 1
            continue
        a = k
        while k < n and origin_of(k) is None:
            k += 1
        b = k - 1
        last = body_of(b)
        if (a > 0 and terminal(a - 1) and _opcode(last) == "EXIT" and terminal(b)
                and not any(r in into for r in range(a, b + 1))
                and not any(_opcode(body_of(r)).split(".", 1)[0] in _FLOW_ROOTS
                            or target_of(r) is not None for r in range(a, b))):
            exit_run.update(range(a, b + 1))

    def skips_new_rows_only(k):
        # an inserted BRA / BRA.U forward over inserted rows only (ktime's `BRA.U !UP3` over its probe,
        # the sasstrace prologue), or into an exit run, and that run's EXIT: every path between two
        # original rows still runs the same original rows
        if k in exit_run and _opcode(body_of(k)) == "EXIT":
            return True
        if _opcode(body_of(k)) not in ("BRA", "BRA.U"):
            return False
        t = target_of(k)
        return t is not None and 0 <= t < n and (
            t in exit_run or (k < t and all(origin_of(r) is None for r in range(k + 1, t))))

    diff, seen = _flow_diff(ca, cb, n, len(before_rows), origin_of, skips_new_rows_only)
    changed = set(diff)
    # a removed control row no path from the entry reaches (nvcc's `BRA self` pad past the last EXIT,
    # which the dual copy's image leaves out) routes no path
    removed = set(cb) - seen
    if reach is not None:
        removed &= reach
    if removed and vouched:
        removed -= _closed_regions(before_rows, after_rows, cb, origin_of, n, changed)
    if sides is not None:
        sides["one_sided"] = one_sided
    return changed, (bool(removed - set(unreached)) or one_sided
                     or _lepc_change(before_rows, after_rows, origin_of, land) is not None)


#: rows whose removal moves lanes, not only paths: no closed region holds one
_LANE_ENDS = frozenset(("EXIT", "RET", "KILL", "BPT", "CALL", "BRK", "WARPSYNC", "BSSY", "BSYNC",
                        "BREAK", "BMOV", "BAR", "ENDCOLLECTIVE"))


def _closed_regions(before_rows, after_rows, cb, origin_of, n, changed) -> set:
    """The input rows of the regions the edit removed whole that the input enters only at their first
    row and leaves only into the row after their last (an inline SASS marker loop), as their rows say
    by ``cb``'s edges (a vouched graph: a row it does not list falls through). Every path that crossed
    such a region now crosses the rows standing in its place, so those rows (or, with none, the row
    after it) join ``changed`` and the region's removed control rows are no change elsewhere.

    A region that does not close on its removed rows alone may close from the row above them when that
    row is a stand-in: the NOP ``edits._replace_region_rows`` puts first when a BSSY joins at the
    region's first row. It keeps that row's origin, so the pc the BSSY names survives, but not
    its text, and the loop's back edge targets it. The stand-in then joins ``changed`` with the rows
    after it. The check reads that shape from the rows alone (a NOP kept at the origin of a row that was
    neither a NOP nor a lane end), so a hand edit that turns the row above into a NOP closes the same way,
    which is as sound, because every path across the region runs that NOP. A YIELD of the input kept there
    with its own text is a stand-in too: the apply keeps ptxas's first-row YIELD as the row a kept branch
    of the kernel lands on, in the NOP's place. It writes nothing and ends no lane, and it reads
    nothing but a guard, if it has one, which the check reads with the rest of ``changed``. So every path
    across the region runs it as it would the NOP, guarded or not, because a guard on a YIELD decides only
    whether the hint is given. A region that closed on its removed rows closes as before."""
    kept = {}
    for k in range(n):
        o = origin_of(k)
        if o is not None:
            kept[o] = k
    nb = len(before_rows)

    def statement(row):
        return (row or "").split(";", 1)[0].strip()

    def opcode(row):
        return _opcode(statement(row)).split(".", 1)[0]

    def succ(r):
        got = cb.get(r)
        return [r + 1] if got is None or got[1] is None else list(got[1])

    def closes(s, e):
        # kept rows on both sides, a control row inside, no lane end, left only below, entered only at s
        region = range(s, e + 1)
        return (s - 1 in kept and e + 1 in kept and any(x in cb for x in region)
                and not any(opcode(before_rows[x]) in _LANE_ENDS for x in region)
                and all(y in region or y == e + 1 for x in region for y in succ(x))
                and not any(y in region and y != s for x, (_t, ys) in cb.items()
                            if x not in region for y in (ys or ())))

    def stand_in(r):
        if r not in kept:
            return False
        now, was = after_rows[kept[r]], before_rows[r]
        if opcode(now) == "NOP":
            return opcode(was) != "NOP"
        # ptxas's YIELD, kept as the row a kept branch lands on: the same text before and after
        return opcode(was) == "YIELD" and statement(now) == statement(was)
    out: set = set()
    r = 0
    while r < nb:
        if r in kept:
            r += 1
            continue
        s = r
        while r < nb and r not in kept:
            r += 1
        e = r - 1
        if not closes(s, e):
            if not (stand_in(s - 1) and closes(s - 1, e)):
                continue
            s -= 1
        a, b = kept[s - 1], kept[e + 1]
        changed.update([k for k in range(a + 1, b)
                        if origin_of(k) is None or s <= origin_of(k) <= e] or [b])
        out.update(range(s, e + 1))
    return out

# imported last, for the cycle with sched_check, sched and sched_check_shipped. sched takes bsync_resume
# from here, not from sched_check, so a process may import any of these modules first.
from kerneltools.sassedit import common as _common  # noqa: E402
from kerneltools.sassedit import cubin as _cubin  # noqa: E402
from kerneltools.sassedit import sched as _sched  # noqa: E402
from kerneltools.sassedit import sched_check as _sc  # noqa: E402
from kerneltools.sassedit import sched_waiver as _waiver  # noqa: E402
from kerneltools.sassedit import session as _session  # noqa: E402
from kerneltools.sassedit.landings_base import _CONTROL_ROOTS  # noqa: E402
from kerneltools.sassedit.sched_check import _opcode  # noqa: E402
from kerneltools.sassedit.sched_check_shipped import window_touches  # noqa: E402
