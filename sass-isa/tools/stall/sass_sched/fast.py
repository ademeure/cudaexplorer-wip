"""exact_fast: exact_safe plus throughput-only stall lowering (lane AGGR).

``lower`` lowers a finished exact_safe stall only where a silicon-proven pipe
throttle, not a dependency, explains it. tools/stall/EXACT_FAST.md states the
five rules and their evidence; Scheduler._fast_lower re-verifies the result.
"""
from __future__ import annotations

import bisect
import collections
import hashlib
import json
import math
import re

import verify_schedule
import input_identity
import stall_loops
from analyze_deps import _default_pipes, decode_ctrl, refine_metas
from rsi_core.sass_text import guard_may_skip, never_runs
from analyze_deps import CONTROL_ROOTS, dead_transfer
from verify_barriers import may_fall_through
from . import surface
from .words import WAIT_KEEP_MASK

FLOOR = 2
DRAIN = 24
WINDOW = 24        # rows scanned back for a same-pipe partner or guard pair
MAX_PARTNERS = 4   # same-pipe partners kept per pipe
GUARD_PIPES = frozenset("pipe_lsu pipe_xu pipe_adu pipe_tex pipe_misc".split())

#: The scheduler of record's fences: no row moves across one, it never moves
#: (``fence_crossing``, also KernelBox's plan bridge) and exact_fast lowers no
#: stall next to one. Control flow, convergence, barriers and scoreboard waits,
#: plus every root whose effect no operand names, so no dependency edge can
#: stand in for it (setmaxnreg, shared-memory sizing, warpgroup state,
#: mbarrier/async arrivals, B2R, cache control, PC reads, work-id and trace
#: side effects, CTA-id/lmem-base setters, CREDUX). Rootless or unparsed rows
#: are fences too (``is_fence``).
CONTROL = frozenset(
    "BRA BRX BRXU JMP JMX EXIT RET CALL BSSY BSYNC BREAK BAR WARPSYNC NANOSLEEP "
    "YIELD DEPBAR MEMBAR ERRBAR CGAERRBAR KILL BPT ACQBULK SYNCS USYNCS "
    "UCGABAR_ARV "
    "UCGABAR_WAIT CCTL FENCE ELECT VOTE VOTEU ENDCOLLECTIVE PREEXIT RPCMOV LEPC "
    "BMOV WARPGROUP JMXU PMTRIG SETLMEMBASE "
    "USETMAXREG UVIRTCOUNT USETSHMSZ ACQSHMINIT WARPGROUPSET SYNCSU ARRIVES "
    "LDGDEPBAR UTCBAR UTMACMDFLUSH B2R CCTLL CCTLT UCCTL ULEPC UGETNEXTWORKID "
    "UTRACEEVENT SETCTAID CREDUX "
    "CALLA CALLU RETU JCAL LONGJMP BARWARP".split())
# (the last line: every control root of analyze_deps.CONTROL_ROOTS and regflow
# memdeps.FENCE_ROOTS. Keep the literal free of comments: KernelScope's
# consistency gate parses it.)
#: nvdisasm's root for an encoding it has no mnemonic for
UNKNOWN_ROOT_PREFIX = "__"







WINDOW_BLOCKING_EXTRA = frozenset((
    "RTT", "TRAP",
    # the contract walk's opaque rows CONTROL does not name: cluster barrier, PRET
    "CGABAR", "PRET",
    # the L2/bulk cache controls and rare rows of unknown timing: fail closed
    "UBLKL2CCTL", "UTMAL2CCTL", "CSMTEST", "UMEMSETS", "UTCATOMSWS",
    # schema roots with no public name: their semantics are unknown
    "__HIR0X1C0", "__HIR0X1D0", "__HIR0X1E0"))
WINDOW_BLOCKING = frozenset(CONTROL | CONTROL_ROOTS | WINDOW_BLOCKING_EXTRA)



WINDOW_RULE = "yield-point-raw0+window-blocking+endpoint:" + hashlib.sha256(
    " ".join(sorted(WINDOW_BLOCKING)).encode()).hexdigest()[:12]
# Rows whose next executed row may not be the next row; EXIT has none. BSYNC
# resumes at its paired BSSY target (cfg 'bsync'). B registers are warp state
# that only decides where a BSYNC resumes (D107); no data unit carries them.
OUTGOING = frozenset("BRA BRX BRXU JMP JMX JMXU CALL RET BREAK BSYNC".split())
# successors not written in the row: an indirect target can be any row
INDIRECT = frozenset("BRX BRXU JMX JMXU".split())
# `BMOV.32 B0, R20` loads a convergence barrier from data, so the BSYNC/BREAK
# on it resumes anywhere: any BMOV into a non-general register refuses.
_BMOV_DST_RE = re.compile(r"^\s*(?:@!?U?P[T0-9]+\s+)?BMOV(?:\.\w+)*\s+(\S+?)\s*,")
# A CALL / JMP whose target adds a register is indirect too. BRA's register
# operand (`BRA.DIV UR9, 0x1b80`) is a condition, not part of the target.
REG_TARGET = frozenset("CALL JMP".split())
_REG_RE = re.compile(r"\bU?R(?:Z|\d+)\b")
_OPC_RE = re.compile(r"^\s*(?:@!?U?P[T0-9]+\s+)?([A-Z0-9_]+)((?:\.[A-Z0-9_]+)*)")
# `RET.REL.NODEC R20 0x0` returns to the address in R20, which the caller sets
# right before the CALL; R21 stays a plain register.
_RET_RE = re.compile(r"\bRET(?:\.\w+)*\s+(R\d+)\b")
# an unpredicated register copy: the return address may move through one
_COPY_RES = (re.compile(r"^\s*MOV(?:\.\w+)*\s+(R\d+)\s*,\s*(R\d+)\s*;?\s*$"),
             re.compile(r"^\s*IMAD\.MOV(?:\.\w+)*\s+(R\d+)\s*,\s*RZ\s*,\s*RZ\s*,"
                        r"\s*(R\d+)\s*;?\s*$"))
# the caller's return-address setup: an unpredicated literal MOV
_MOVLIT_RE = re.compile(
    r"^\s*(?:@PT\s+)?MOV(?:\.\w+)*\s+(R\d+)\s*,\s*0x([0-9a-fA-F]+)\s*;?\s*$")
# the trailing absolute target literal; a signed one is an offset, not a row
_TGT_RE = re.compile(r"(?<![-\w])0x([0-9a-fA-F]+)\s*;?\s*$")


def _opcode(text):
    """(root, root + modifiers); a dead transfer (`BRA.U !UPT`) is a NOP."""
    m = _OPC_RE.match(text or "")
    if not m:
        return ("?", "?")
    if dead_transfer(m.group(1), text):
        return ("NOP", "NOP")
    return (m.group(1), m.group(1) + m.group(2))


def _fence_root(root):
    return root in CONTROL or root == "?" or root.startswith(UNKNOWN_ROOT_PREFIX)


def is_fence(text, hi=None):
    """True when ``text`` is a fence: a CONTROL root, no mnemonic or no parse. ptxas 13.5 adds two
    fences that no root names (CUDA_13_5_TRANSITION.md at tag archive-tier1-20261129 section 1): a ``NOP`` that carries
    a scoreboard wait (seen only with ``hi``, the row's high control word; without it the text
    cannot tell), and a ``UIADD3`` that writes ``URZ`` and no predicate (``UIADD3 URZ, UPT, UPT, ...``: PTX 9.5's
    ``trace.mark``; one that writes a predicate is a compare, not a mark). A row that never
    runs (``@!PT``) is no fence."""
    if never_runs(text):
        return False
    root = _opcode(text)[0]
    if _fence_root(root):
        return True
    if root == "NOP":
        return hi is not None and (hi & WAIT_KEEP_MASK) != 0
    ops = [o.strip() for o in _operands(text).split(",")]
    return root == "UIADD3" and ops[:3] == ["URZ", "UPT", "UPT"]


#: special-register reads whose value depends on when they run (clocks,
#: perf monitors, tickets, async error words; KernelBox's _CLOCK_READ too)
TIME_SR_RE = re.compile(
    r"\bSR_(?:CLOCK|GLOBALTIMER|PM|SNAP_PM|ORDERING_TICKET|THREAD_KILL"
    r"|GLOBALERRORSTATUS|WARPERRORSTATUS|CGAERRORSTATUS|CIRCULARQUEUEENTRY"
    r"|SW_SCRATCH|ESR_PC)", re.I)
# rows whose written literal is a landing (branch, call, jump, BSSY, collective)
_TARGETED = frozenset("BRA JMP CALL BSSY".split())


def _landing(text, root, full):
    """The absolute target a row names, None for none, False when no literal
    names it (indirect, register or symbolic)."""
    from rsi_core.sass_text import PCREL_RE
    from verify_barriers import BRANCH_TGT_RE
    if root in INDIRECT:
        return False
    if root not in _TARGETED and not _collective(root, full):
        return None
    m = PCREL_RE.match(text)
    if m is not None:
        try:
            return int(m.group("target"), 0)
        except ValueError:
            return False
    if root == "JMP" or root == "CALL":
        if root in REG_TARGET and _REG_RE.search(_operands(text).split(",")[-1]):
            return False
        mj = BRANCH_TGT_RE.search(text)
        return int(mj.group(1), 16) if mj is not None else False
    return False


def row_fences(texts, addrs=None, landings=(), his=None):
    """``(fences, landings, why)`` for a reorder of ``texts`` (``addrs``
    default ``16 * i``): ``fences[i]`` is why row i may not move (is_fence, a
    TIME_SR_RE read, a regflow motion fence), else None; ``landings`` are
    the slots no row may cross; ``why`` names an unnameable landing set, which
    refuses every reorder. ``landings`` (argument): more known targets. ``his``:
    each row's high control word, which is_fence needs to see a waiting NOP."""
    n = len(texts)
    if addrs is None:
        addrs = [16 * i for i in range(n)]
    fences = [None] * n
    for i, t in enumerate(texts):
        if never_runs(t):
            continue                  # executes nothing: no fence, no landing
        if is_fence(t, his[i] if his is not None else None):
            fences[i] = "a fence (%s)" % _opcode(t)[0]
        elif TIME_SR_RE.search(t or ""):
            fences[i] = "a time-dependent special-register read"
    try:
        from regflow import mobility
        from regflow.program import Program
        prog = Program(list(texts), addrs=list(addrs))
        for i, inst in enumerate(prog.insts):
            if fences[i] is None and not never_runs(texts[i]) \
                    and mobility.is_motion_fence(inst):
                fences[i] = "a regflow motion fence (%s)" % inst.root
    except Exception as e:             # fail closed: nothing may move
        return [None] * n, set(), "regflow could not read the kernel: %r" % (e,)
    a2i = {a: i for i, a in enumerate(addrs)}
    lo, hi = (min(addrs), max(addrs)) if addrs else (0, -1)
    extra = list(landings)
    landings = set()
    targets = [(None, "", a) for a in extra]
    for i, t in enumerate(texts):
        if never_runs(t):
            continue
        root, full = _opcode(t)
        tgt = _landing(t, root, full)
        if tgt is None:
            continue
        if tgt is False:
            return fences, landings, ("row %d (%s) transfers to a target no "
                                      "literal names" % (i, t.strip()))
        targets.append((i, t, tgt))
    for i, t, tgt in targets:
        if i is None:
            t = "a left-out row"
        if tgt in a2i:
            landings.add(a2i[tgt])
        elif lo <= tgt <= hi:
            # a row the caller left out: the block entry is the first row after it
            if list(addrs) != sorted(addrs):
                return fences, landings, ("row %s (%s) targets %#x, no row of "
                                          "the kernel" % (i, t.strip(), tgt))
            landings.add(bisect.bisect_left(list(addrs), tgt))
    return fences, landings, None


def fence_crossing(texts, new_order, addrs=None, landings=(), his=None):
    """None when ``new_order`` (position p gets original row new_order[p])
    keeps every fence in place with the same rows before it and moves no row
    across a landing, else ``(fence, row, why)``. Raises ValueError when
    ``new_order`` is not a permutation."""
    n = len(texts)
    if len(new_order) != n or sorted(new_order) != list(range(n)):
        raise ValueError("new_order is not a permutation of range(%d)" % n)
    if all(o == p for p, o in enumerate(new_order)):
        return None
    fences, landings, why = row_fences(texts, addrs, landings, his)
    if why is not None:
        first = next(p for p, o in enumerate(new_order) if o != p)
        return (first, first, why)
    hi = -1                     # the largest original row placed so far
    for p, o in enumerate(new_order):
        if p in landings and hi >= p:   # a row from below now precedes it
            return (p, next(x for x in new_order[:p] if x >= p),
                    "a branch landing")
        if fences[o] is not None:
            if p != o:
                return (o, o, fences[o])
            if hi > o:
                return (o, next(x for x in new_order[:p] if x > o), fences[o])
        hi = max(hi, o)
    return None


def crossing_reason(texts, cross):
    """The refusal sentence for ``fence_crossing``'s ``(fence, row, why)``."""
    f, r, why = cross
    if f == r:
        return "row %d (%s) may not move: %s" % (f, texts[f].strip(), why)
    return "row %d (%s) moved across row %d (%s): %s" % (
        r, texts[r].strip(), f, texts[f].strip(), why)


def _collective(root, full):
    """WARPSYNC.COLLECTIVE[.ALL] Rm, L opens a collective region (rule 5)."""
    return root == "WARPSYNC" and ".COLLECTIVE" in full


def _operands(text):
    m = _OPC_RE.match(text or "")
    return (text or "")[m.end():] if m else (text or "")


_PIPE_MAPS = {}    # (path, sha256 of the bytes read, arch) -> {root: pipe}


def load_pipe_map(path, arch):
    """{root: pipe} from a pipes.json for ``arch`` (or arch-less), else {}; read once per file
    version (a rewrite in place misses)."""
    try:
        return input_identity.cached(_PIPE_MAPS, path, lambda b: _pipe_map_from(b, arch),
                                     extra=(arch,), missing=True)
    except (OSError, TypeError):    # no file, or no path at all
        return {}


def _pipe_map_from(data, arch):
    try:
        raw = json.loads(data) if data is not None else {}
    except (ValueError, TypeError):
        raw = {}
    meta = (raw.get("_meta") or {}).get("arch") if isinstance(raw, dict) else None
    ok = isinstance(raw, dict) and meta in (None, arch)
    # a pipe_control entry keeps its pre-control label in scheduling_pipe
    return {r: v.get("scheduling_pipe", v.get("pipe")) for r, v in raw.items()
            if isinstance(v, dict) and v.get("scheduling_pipe", v.get("pipe"))} \
        if ok else {}


def guard_window(reach):
    """Rule 3b's window in issuing rows: WINDOW, or the kernel's longest
    measured or unsettled interval."""
    return max([WINDOW] + [r for r in reach if r is not None])


def issue_rows(stalls):
    """Prefix counts of rows with a stall >= 1: a stall-0 row may take no
    issue cycle, so only these bound cycles by rows."""
    c = [0]
    for s in stalls:
        c.append(c[-1] + (1 if s >= 1 else 0))
    return c


def row_pipes(roots, fulls, members, pmap):
    """Each row's pipe: its member pipe, else its root's (None: unknown)."""
    return [members[f][0] if f in members else pmap.get(r) for r, f in zip(roots, fulls)]


def _tested(members, pairs, fulls, k, m, p):
    """Rows k and m are a tested directed member pair of pipe p (rule 3)."""
    a, b = members.get(fulls[k]), members.get(fulls[m])
    return bool(a and b and a[0] == p and b[0] == p
                and (fulls[k], fulls[m]) in pairs.get(p, ()))


_GUARD_RE = re.compile(r"^\s*@(!?)(U?P[0-6T])\s")


def _exclusive(ta, tb):
    """True when the two rows cannot both run (``@!PT``, or opposite senses of
    one predicate), so their spacing explains nothing."""
    ga, gb = _GUARD_RE.match(ta or ""), _GUARD_RE.match(tb or "")
    if any(g and g.group(1) == "!" and g.group(2) == "PT" for g in (ga, gb)):
        return True
    return bool(ga and gb and ga.group(2) == gb.group(2) and ga.group(2) != "PT"
                and ga.group(1) != gb.group(1))


def guard_skips(texts):
    """[bool]: the row's guard may be false, so it may not issue (rule 3)."""
    return [guard_may_skip(t or "") for t in texts]


def _links(members, pairs, fulls, k, rest, p, skip):
    """Rule 3: k joins the tested chain ``rest`` when its pair with the next op
    is tested, and with every op after it across skippable guarded ops."""
    for x in rest:
        if not _tested(members, pairs, fulls, k, x, p):
            return False
        if not skip[x]:
            return True
    return True


def guard_constraints(roots, fulls, members, stalls, pmap, pairs=None, bodies=(),
                      intervals=None, skip=None, unsettled=None):
    """Rule 3b: [(floor, rows)] for every guard-pipe pair (k, m) in the window
    that is not a tested chain; floor = min(spacing, k's reach) or the full
    spacing. Every pair is enumerated: capped pairs do not bound the outer
    one. ``bodies``' loop-carried pairs cover rows k..b and h..m-1."""
    pairs = pairs or {}
    intervals = intervals or {}
    skip = skip or [False] * len(roots)
    pipes = row_pipes(roots, fulls, members, pmap)
    reach = [reach_of(f, p, members, intervals) for f, p in zip(fulls, pipes)]
    win = guard_window([extent_of(f, p, members, intervals, unsettled)
                        for f, p in zip(fulls, pipes)])
    cnt = issue_rows(stalls)

    def floor_of(k, span, p):
        return span if reach[k] is None else min(span, reach[k])

    out = []
    seq = collections.defaultdict(list)
    for m, p in enumerate(pipes):
        if p not in GUARD_PIPES:
            continue
        lst = seq[p]
        rest, chain = [m], True               # the chain's ops after k
        for k in reversed(lst):
            if cnt[m] - cnt[k] > win:
                break
            chain = chain and _links(members, pairs, fulls, k, rest, p, skip)
            if not chain:
                out.append((floor_of(k, sum(stalls[k:m]), p), tuple(range(k, m))))
            rest.insert(0, k)
        lst.append(m)
        while lst and cnt[m] - cnt[lst[0]] > win:
            lst.pop(0)
    for h, b in bodies:
        for p in sorted(GUARD_PIPES):
            ops = [i for i in range(h, b + 1) if pipes[i] == p]
            for ci, m in enumerate(ops):
                rest, chain = [m], True
                for k in reversed(ops[:ci]):        # this iteration: pairs above
                    if cnt[m] - cnt[k] > win:
                        break
                    chain = chain and _links(members, pairs, fulls, k, rest, p, skip)
                    rest.insert(0, k)
                else:
                    for k in reversed(ops[ci:]):    # the previous iteration
                        if (cnt[b + 1] - cnt[k]) + (cnt[m] - cnt[h]) > win:
                            break
                        chain = chain and _links(members, pairs, fulls, k, rest, p, skip)
                        if not chain:
                            span = sum(stalls[k:b + 1]) + sum(stalls[h:m])
                            out.append((floor_of(k, span, p),
                                        tuple(range(k, b + 1)) + tuple(range(h, m))))
                        rest.insert(0, k)
    return out


def interval_table(pipes, key="intervals"):
    """{full token: (pipe, cycles)} from the ``intervals`` (or, with
    key="unsettled", the ``unsettled``) entries of every pipe."""
    out = {}
    for pipe, tab in (pipes or {}).items():
        for full, ii in (tab.get(key) or {}).items():
            if ii is not None:
                out[full] = (pipe, float(ii))
    return out


def reach_of(full, pipe, members, intervals):
    """Rule 3b: the longest measured value of form `full` (member ii or
    interval entry), or None (the pair keeps its spacing)."""
    vals = []
    for tab in (members, intervals):
        e = tab.get(full)
        if e and e[0] == pipe and e[1] is not None:
            vals.append(int(math.ceil(e[1])))
    return max(vals) if vals else None


def extent_of(full, pipe, members, intervals, unsettled=None):
    """Rule 3b's window and rule 5's drain for form `full`: its reach, or its
    longer unsettled run (which caps no pair), or None."""
    vals = [v for v in (reach_of(full, pipe, members, intervals),
                        reach_of(full, pipe, {}, unsettled or {})) if v is not None]
    return max(vals) if vals else None


def ambiguous_forms(pipes):
    """Full tokens more than one pipe's section names; one would replace the
    other's reach, so lower() lowers nothing then."""
    seen = collections.defaultdict(set)
    for pipe, tab in (pipes or {}).items():
        if not isinstance(tab, dict):
            continue
        for key in ("members", "intervals", "unsettled"):
            for full in (tab.get(key) or {}):
                seen[full].add(pipe)
    return sorted(f for f, ps in seen.items() if len(ps) > 1)


def pair_table(pipes):
    """{pipe: frozenset((first, second))} of tested member pairs; a pipe
    without the list has none (fail closed)."""
    out = {}
    for pipe, tab in (pipes or {}).items():
        if int(tab.get("min_spacing", FLOOR)) > FLOOR:
            continue
        out[pipe] = frozenset((a, b) for a, b in (tab.get("pairs") or ()))
    return out


def member_table(pipes):
    """{full token: (pipe, ii or None)} over every pipe's members, skipping a
    pipe whose evidence starts above FLOOR."""
    out = {}
    for pipe, tab in (pipes or {}).items():
        if int(tab.get("min_spacing", FLOOR)) > FLOOR:
            continue
        for full, ii in (tab.get("members") or {}).items():
            out[full] = (pipe, None if ii is None else float(ii))
    return out


def constraints(arch, texts, his, addrs, metas, fsig, floors, *, ctrls=None):
    """-> ([(floor, rows)], loop bodies): the pairs a single-row lowering could
    break, each on its shortest path at the all-1 probe (D101); other paths
    are left to the full verify. ``metas`` must be refined."""
    n = len(texts)
    if ctrls is None:
        ctrls = [list(decode_ctrl(h)) for h in his]
    c1 = [list(c) for c in ctrls]
    for c in c1:
        c[0] = 1
    ones = [1] * n
    recs = verify_schedule.verify_kernel(arch, metas, addrs, ones, c1, fsig,
                                         floors, texts, with_prod=True,
                                         with_route=True, contract_guard=True)
    # The classic single-block bodies: rule 3b's loop pairs and the drain's
    # modelled back edges time a body by its linear rows. Other loops' windows
    # are the path walks' records, guarded on their route (D108).
    bodies = list(stall_loops.iter_loop_bodies(metas, texts, addrs))
    a2i = {a: i for i, a in enumerate(addrs)}
    out = []
    for r in recs:
        rows = surface.verify_path(r, a2i.get(r[1]), ones, lambda: bodies)
        if rows:
            out.append((r[6], rows))
    out.extend(set_wait_constraints(texts, ctrls))
    return out, bodies


def set_wait_constraints(texts, ctrls):
    """S7 windows: a wait at least two issue cycles after the row that set its index."""
    import barrier_flow
    return barrier_flow.kept(
        lambda: ('set_wait_constraints', tuple(texts),
                 tuple((c[2], c[3], c[4]) for c in ctrls)),
        lambda: _set_wait_constraints(texts, ctrls), list)


def _set_wait_constraints(texts, ctrls):
    out = []
    last_set = {}
    for i in range(len(texts)):
        wm = ctrls[i][4]
        if wm:
            for b in range(6):
                if wm >> b & 1 and b in last_set:
                    out.append((2, tuple(range(last_set[b], i))))
        root = _opcode(texts[i])[0]
        if root in OUTGOING or root == "EXIT":
            last_set.clear()
        if ctrls[i][2] != 7:
            last_set[ctrls[i][2]] = i
        if ctrls[i][3] != 7:
            last_set[ctrls[i][3]] = i
    return out


def _copy_of(text):
    for rx in _COPY_RES:
        m = rx.match(text or "")
        if m:
            return m.group(1), m.group(2)
    return None


def _return_carried(creg, ret_reg, t0, i, texts, roots, metas_r, tgt_of,
                    cond, coll):
    """True when every path from t0 to the RET at i carries the return address
    from ``creg`` into ``ret_reg`` (unpredicated register copies pass it on)."""
    bssy_in = [g for q, g in tgt_of.items() if roots[q] == "BSSY" and t0 <= g <= i]
    coll_in = [q for q in range(t0, i + 1) if coll[q]] + \
        [g for q, g in tgt_of.items() if coll[q] and t0 <= g <= i]

    def succ(q):
        r = roots[q]
        if r == "RET" or (r == "EXIT" and not cond[q]):
            return []
        if r in ("BREAK", "BSYNC"):
            return [q + 1] + bssy_in
        if r == "ENDCOLLECTIVE":
            return [q + 1] + coll_in
        if q in tgt_of:
            ft = cond[q] or coll[q] or r == "BSSY"   # cond: may_fall_through
            return [tgt_of[q]] + ([q + 1] if ft else [])
        return [q + 1]

    state = {t0: frozenset([creg])}
    work = [t0]
    while work:
        q = work.pop()
        cur = set(state[q])
        cp = _copy_of(texts[q])
        out = cur - set(metas_r[q][1])
        if cp and cp[1] in cur:
            out.add(cp[0])
        out = frozenset(out)
        for s in succ(q):
            if not t0 <= s <= i:
                return False
            new = out if s not in state else state[s] & out
            if s not in state or new != state[s]:
                state[s] = new
                work.append(s)
    return ret_reg in state.get(i, ())


def _falls_into(t, texts, roots, cond, incoming):
    """True when row t can be reached by falling through from above (ptxas puts
    callees after `EXIT; BPT.TRAP` or `EXIT; BRA <self>`)."""
    q = t - 1
    while q >= 0:
        txt = texts[q] or ""
        term = roots[q] in ("EXIT", "BRA", "JMP", "RET") \
            or (roots[q] == "BPT" and ".TRAP" in txt)      # cond: may_fall_through
        if term and not cond[q]:
            return False
        if q in incoming:
            return True
        q -= 1
    return True


def entries(texts, roots, metas_r, a2i, back_head, coll, out_row, cond, addrs):
    """Rule 5 entries -> (rows a taken edge may enter, None) or (None, why)."""
    n = len(texts)
    incoming = {0}  # the function entry
    tgt_of = {}  # row -> its resolved target
    calls_to = collections.defaultdict(list)
    for i, t in enumerate(texts):
        r = roots[i]
        if r in INDIRECT or (r in REG_TARGET and _REG_RE.search(_operands(t))):
            return None, "indirect_branch"
        if r == "BMOV":
            m = _BMOV_DST_RE.match(t or "")
            if not (m and re.fullmatch(r"R\d+|RZ", m.group(1))):
                return None, "indirect_branch"
        if r == "CALL" and i + 1 < n:
            incoming.add(i + 1)             # the return point: RET's successor
        if coll[i]:
            incoming.add(i)                 # the region may be re-entered
        if r in ("RET", "BREAK", "BSYNC", "ENDCOLLECTIVE"):
            continue                        # successors named elsewhere
        if r in OUTGOING or r == "BSSY" or coll[i]:
            mt = _TGT_RE.search(t or "")
            tgt = a2i.get(int(mt.group(1), 16)) if mt else None
            if tgt is None:
                return None, "unresolved_target"
            tgt_of[i] = tgt
            if r == "CALL":
                calls_to[tgt].append(i)
            if back_head.get(i) != tgt:
                incoming.add(tgt)
    # Accept a RET only when (i) its callee (from the nearest call target at or
    # before it) is entered only by CALLs at that target and left only by the
    # RET, and makes no call; (ii) every call sets one register to its
    # successor by an unpredicated literal MOV in its own block; (iii) every
    # path carries that value to the RET's register. A RET with no caller
    # returns externally, and its register must stay untouched.
    tgts = sorted(calls_to)
    for i in range(n):
        if roots[i] != "RET":
            continue
        mr = _RET_RE.search(texts[i] or "")
        if not mr:
            return None, "unresolved_target"
        t0 = max((c for c in tgts if c <= i), default=0)
        for q, g in tgt_of.items():
            if (t0 <= g <= i and not t0 <= q <= i and roots[q] != "CALL") \
                    or (t0 < g <= i and not t0 <= q <= i) \
                    or (t0 <= q < i and not t0 <= g <= i):
                return None, "computed_return"
        if any(roots[q] == "CALL" for q in range(t0, i)):
            return None, "computed_return"
        if t0 in calls_to and _falls_into(t0, texts, roots, cond, incoming):
            return None, "computed_return"
        creg = None if t0 in calls_to else mr.group(1)
        for c in calls_to.get(t0, ()):
            if c in incoming:
                return None, "computed_return"  # a path joins at the CALL itself
            q, reg, later = c - 1, None, set()
            while q >= 0 and not out_row[q]:
                m = _MOVLIT_RE.match(texts[q] or "")
                if m and c + 1 < n and int(m.group(2), 16) == addrs[c + 1] \
                        and m.group(1) not in later:
                    reg = m.group(1)
                    break
                later |= set(metas_r[q][1])
                if q in incoming:
                    break                   # a block start: other paths join
                q -= 1
            if reg is None or creg not in (None, reg):
                return None, "computed_return"
            creg = reg
        if not _return_carried(creg, mr.group(1), t0, i, texts, roots, metas_r,
                               tgt_of, cond, coll):
            return None, "computed_return"
    return incoming, None


def lower(arch, texts, his, stalls, ylds, addrs, metas, fsig, floors, pipes,
          frozen=(), pipe_map=None):
    """-> (stalls', report). ``pipes`` = silicon_rules.fast_pipes(arch);
    ``frozen`` rows are never lowered; yields are untouched; ``pipe_map``
    defaults to the arch's pipes.json. report["lowered"] = {row: old stall}."""
    n = len(texts)
    rep = {"rows": 0, "cycles": 0, "by_pipe": collections.Counter(),
           "skipped": collections.Counter(), "lowered": {}}
    members = member_table(pipes)
    if not members or n < 3:
        rep["by_pipe"] = {}
        rep["skipped"] = {}
        return list(stalls), rep
    if ambiguous_forms(pipes):
        rep["by_pipe"], rep["skipped"] = {}, {"ambiguous_pipe_tables": 1}
        return list(stalls), rep
    pmap = pipe_map if pipe_map is not None else load_pipe_map(_default_pipes(arch), arch)
    if not pmap:
        rep["by_pipe"], rep["skipped"] = {}, {"no_pipe_map": 1}
        return list(stalls), rep
    metas_r = refine_metas(texts, metas)
    cons, bodies = constraints(arch, texts, his, addrs, metas_r, fsig, floors)
    ops = [_opcode(t) for t in texts]
    roots = [o[0] for o in ops]
    # rows exact_fast never lowers next to: the fence roots plus ptxas 13.5's waiting NOP and trace.mark
    fence_row = [_fence_root(r) or is_fence(t, h) for r, t, h in zip(roots, texts, his)]
    fulls = [o[1] for o in ops]
    ptab = pair_table(pipes)
    itab = interval_table(pipes)
    utab = interval_table(pipes, "unsettled")
    skip = guard_skips(texts)
    cons = list(cons) + guard_constraints(roots, fulls, members, stalls, pmap,
                                          ptab, bodies, itab, skip, utab)
    rpipe = row_pipes(roots, fulls, members, pmap)
    cur = list(stalls)
    ctrls = [decode_ctrl(h) for h in his]
    frozen = set(frozen)

    by_row = collections.defaultdict(list)
    for k, (fl, rows) in enumerate(cons):
        for j in rows:
            by_row[j].append(k)

    # rule 3's tested chains (k, m, ii of k, pipe); any op of the pipe is a
    # link, and a non-member or untested pair ends the chain
    pairs_by_row = collections.defaultdict(list)
    seq = collections.defaultdict(list)
    for m in range(n):
        if fence_row[m]:
            seq.clear()
            continue
        pm = rpipe[m]
        if pm is None:
            continue
        mem = members.get(fulls[m])
        if mem is not None and mem[0] == pm:
            rest, found = [m], 0
            for k in reversed(seq[pm]):
                if m - k > WINDOW or found >= MAX_PARTNERS \
                        or not _links(members, ptab, fulls, k, rest, pm, skip):
                    break
                ii = members[fulls[k]][1]
                if ii is not None and not _exclusive(texts[k], texts[m]):
                    for j in range(k, m):
                        pairs_by_row[j].append((k, m, ii, pm))
                    found += 1
                rest.insert(0, k)
        seq[pm].append(m)

    # block structure for the drain rule
    a2i = {a: i for i, a in enumerate(addrs)}
    back_head = {b: h for h, b in bodies}   # modelled back edge -> its head
    modeled_back = set(back_head)
    coll = [_collective(roots[i], fulls[i]) for i in range(n)]
    # rule 5a: rows that may transfer to a row other than the next one
    out_row = [roots[i] in OUTGOING or coll[i] or roots[i] == "ENDCOLLECTIVE"
               for i in range(n)]
    # a conditional transfer: guarded, a predicate operand or a .DIV branch
    cond = [may_fall_through(t or "", roots[i]) for i, t in enumerate(texts)]
    incoming, why = entries(texts, roots, metas_r, a2i, back_head, coll, out_row,
                            cond, addrs)
    if why:
        rep["skipped"][why] = 1
        rep["by_pipe"], rep["skipped"] = {}, dict(rep["skipped"])
        return list(stalls), rep
    # rule 5a: the issue cycles a row needs before the next unmodelled branch's
    # successor (DRAIN, a guard-pipe op's reach, an unsettled form's longer
    # run); rule 5b keeps max(DRAIN, the longest such interval) after an entry
    drain_need = []
    for i in range(n):
        d = DRAIN if (bool(metas_r[i][1]) and ctrls[i][2] == 7) else 0
        if rpipe[i] in GUARD_PIPES:
            r = reach_of(fulls[i], rpipe[i], members, itab)
            d = max(d, DRAIN if r is None else r)
            u = reach_of(fulls[i], rpipe[i], {}, utab)
            if u is not None:
                d = max(d, DRAIN, u)
        drain_need.append(d)
    drain_in = max([DRAIN] + [d for d, p in zip(drain_need, rpipe) if p in GUARD_PIPES])

    def span(a, b):          # issue cycles from row a to row b (a <= b)
        return sum(cur[a:b])

    for j in range(n - 1):
        s = cur[j]
        if s <= FLOOR or j in frozen or fence_row[j] or fence_row[j + 1]:
            continue
        cand = pairs_by_row.get(j)
        if not cand:
            continue
        need = FLOOR
        for k in by_row.get(j, ()):
            fl, rows = cons[k]
            v = fl - (sum(cur[r] for r in rows) - s)
            if v > need:
                need = v
        if need >= s:
            continue
        thr, thr_pipe = 0, None
        for (k, m, ii, pm) in cand:
            v = ii - (span(k, m) - s)
            if v > thr:
                thr, thr_pipe = v, pm
        if thr < s:
            rep["skipped"]["unexplained"] += 1
            continue
        # 5: walk back from j along the fall-through path until every producer
        # is DRAIN cycles clear of the next unmodelled branch b.
        delta = s - need
        # the scan ends in cycles: a stall-0 row makes rows no bound
        b, t_scan = j + 1, s  # t_scan = span(j, b)
        while b < n and t_scan < drain_in + s:
            if roots[b] == "EXIT" and not cond[b]:
                break                       # the path ends
            if out_row[b] and not (b in modeled_back and cond[b]):
                break  # a conditional back edge falls through to the loop exit
            t_scan += cur[b]
            b += 1
        t_jb = None
        if b < n and out_row[b] and b not in modeled_back:
            t_jb = span(j, b) + cur[b]      # j's issue to b's successor
        x = j
        t_xj = 0                            # issue cycles from x to j
        while x >= 0 and delta > 0:
            if t_jb is not None and drain_need[x]:
                delta = min(delta, max(0, t_xj + t_jb - drain_need[x]))
            if x in incoming:
                # unknown producers arrive here on a taken edge
                delta = min(delta, max(0, t_xj + s - drain_in))
                if t_jb is not None:
                    delta = min(delta, max(0, t_xj + t_jb - drain_in))
            limit = drain_in + (s - need)       # drain_in >= every drain_need
            if t_xj >= limit and (t_jb is None or t_xj + t_jb >= limit):
                break
            x -= 1
            if x >= 0:
                t_xj += cur[x]
        if delta <= 0:
            rep["skipped"]["drain"] += 1
            continue
        new = s - delta
        if new >= s:
            continue
        rep["lowered"][j] = s
        cur[j] = new
        rep["rows"] += 1
        rep["cycles"] += s - new
        rep["by_pipe"][thr_pipe] += s - new
    rep["by_pipe"] = dict(rep["by_pipe"])
    rep["skipped"] = dict(rep["skipped"])
    return cur, rep
