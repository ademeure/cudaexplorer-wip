#!/usr/bin/env python3
"""sass_sched.cfg: the control-flow graph of a SASS kernel.

``build_cfg`` is the one implementation of the block/edge conventions
(audit_cross_edges and verify_barriers adapt it); this module adds RPO,
back edges, (post)dominators, natural loops and ``run_dataflow``. The
conventions and their evidence are in CFG.md.
"""

import bisect
import collections
import contextlib
import contextvars
import functools
import hashlib
import json
import os
import re
import sys
from collections import namedtuple

# importable as the package module and as a standalone file
_TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)

from verify_barriers import (BOUNDARY_ROOTS, BRANCH_TGT_RE,  # noqa: E402
                             HEXRE, branch_target,
                             ReturnProof, call_target,
                             collective_regions, guard_of,
                             may_fall_through, may_take, opcode_tok)
import barrier_flow as _bf  # noqa: E402
from barrier_flow import bsync_pairs_traps  # noqa: E402
from analyze_deps import CONTROL_ROOTS, classify_cached, dead_transfer  # noqa: E402

EDGE_KINDS = ("ft", "brft", "br", "bsync", "sync", "call", "back")

_VIRT = -1        # virtual super-root for the dominator computations
_MISSING = object()

CFG = namedtuple("CFG", "blocks succ pred leaders rpo loop_headers "
                        "block_of back_edges raw_succ entries stats n")
CFG.__doc__ += """

Fields (the first seven are the shared interface contract):
  blocks       list[(start, end)] instruction-index ranges, one per block
  succ         dict block -> sorted list[(succ_block, kind)], kind in
               EDGE_KINDS ('back' = RPO-retreating edge)
  pred         dict block -> sorted list[(pred_block, kind)] (mirror)
  leaders      set[int] leader instruction indices (== {s for s,_ in blocks})
  rpo          list[block] reverse postorder, entry block (0) first;
               unreachable components appended per extra DFS root
  loop_headers set[block] targets of 'back' edges
  block_of     list[int] instruction index -> block index
  back_edges   frozenset[(src_block, dst_block)] the 'back' edges
  raw_succ     dict block -> sorted list[(succ_block, raw_kind)] BEFORE
               the 'back' relabel — exactly audit_cross_edges' edges[b]
               (the cycle charge classes)
  entries      tuple[block] DFS roots: block 0 first, then every block
               unreached from earlier roots, ascending
  stats        collections.Counter: 'bra_unresolved', 'term_indirect'
               (identical to audit_cross_edges' counters) +
               'bssy_unresolved' (a BSYNC that something other than a
               resolvable BSSY reaches; that resume edge dropped
               fail-closed -- this counter is cfg.py-only) +
               'term_trap' (an unguarded BPT.TRAP ptxas's layout proves
               never returns: its block has no successor) +
               'term_noreturn_call' (a CALL whose callee never returns:
               no 'call' edge, CFG.md "Traps") +
               'edge_<kind>' per raw edge
  n            instruction count
"""


def metas_for(texts):
    """The rows' refined metas (refine_metas over classify_cached). Use
    analyze_deps.war_reads for a WAR view of the predicate-bank moves.
    A guessed row raises GuessedRWError."""
    from analyze_deps import classify_cached, refine_metas
    return refine_metas(texts, [classify_cached(t) for t in texts])



def rederive(nb, edges):
    """``(raw_succ, rpo, entries, succ, pred, back_edges)`` of ``nb`` blocks and
    their raw ``edges``, RPO-retreating edges relabeled 'back'. Shared with the
    regflow liveness overlays so overlaid CFGs match native ones."""
    raw_succ = {b: edges[b] for b in range(nb)}
    rpo, entries = _rpo_multi(nb, edges)
    rpos = {b: i for i, b in enumerate(rpo)}
    back = set()
    succ = {}
    pred = {b: [] for b in range(nb)}
    for u in range(nb):
        outs = set()
        for v, k in edges[u]:
            if rpos[v] <= rpos[u]:     # retreating by RPO -> 'back'
                back.add((u, v))
                k = "back"
            outs.add((v, k))
        succ[u] = sorted(outs)
        for v, k in succ[u]:
            pred[v].append((u, k))
    for v in pred:
        pred[v].sort()
    return raw_succ, rpo, tuple(entries), succ, pred, frozenset(back)


def indirect(root):
    """Any BRX*/JMX* root: its target is a register, never a row."""
    return root.startswith(("BRX", "JMX"))


def ends_block(root):
    """BOUNDARY_ROOTS, every indirect branch and ENDCOLLECTIVE."""
    return root in BOUNDARY_ROOTS or root == "ENDCOLLECTIVE" or indirect(root)


def _direct_target(text, a2i):
    """Taken-edge target idx of a BRA/JMP's trailing literal, or None."""
    return branch_target(text, a2i.get)


def _resume(texts, roots, a2i, tgt, fragment=False, landings=None, noreturn=None):
    """``(pairing, noreturn traps, own)``: bsync_pairs_traps over this module's
    branch targets: a resolved BRA/JMP goes to ``tgt``, a jump table to its
    proven landings, any other indirect or unresolved transfer anywhere. The
    landings are taken edges before an unreached block is seeded, so a case's
    BSYNC pairs (tma_ring G1). ``noreturn``: traps proven elsewhere, which end
    their path here unproven, or the context's for these texts
    (``given_traps``). ``own``: the callees whose own BSSY / BSYNC regions the
    pairing confirmed (``own_sync_callees``)."""
    if noreturn is None and _TRAPS.get():
        noreturn = _TRAPS.get().get(function_key(texts))
    proven = proven_landings(texts, roots, a2i, landings)
    taken = {i: (j,) for i, j in enumerate(tgt) if j is not None}
    taken.update(proven)
    anywhere = {i for i, r in enumerate(roots)
                if (indirect(r) and i not in proven)
                or (r in ("BRA", "JMP") and tgt[i] is None)}
    return bsync_pairs_traps(roots, texts, a2i.get, taken, anywhere,
                             fragment=fragment, noreturn=noreturn)


def _targets(texts, addrs, metas):
    a2i = {a: i for i, a in enumerate(addrs)}
    # a meta may name a control root for a row that never transfers: the
    # text decides
    roots = ["NOP" if dead_transfer(m[3], t) else m[3] for m, t in zip(metas, texts)]
    tgt = [_direct_target(t, a2i) if r in ("BRA", "JMP") else None
           for t, r in zip(texts, roots)]
    return a2i, roots, tgt


def _kept_key(name, texts, addrs, metas, fragment, landings):
    """The ``barrier_flow.kept`` key of a whole-kernel analysis here: its arguments by content
    (a landing's targets too, so an iterator, which the call consumes, keeps nothing), and the
    landings and traps this context files (``kept`` adds what else they read)."""
    if landings is not None and type(landings) is not dict:
        return None
    return (name, _bf._seq(texts), _bf._seq(addrs), _bf._seq(metas), bool(fragment),
            None if landings is None else tuple(sorted((k, _bf._seq(v))
                                                       for k, v in landings.items())),
            context_key())


def context_key():
    """The landings and traps this context files (``jump_table_landings``, ``given_traps``), as a
    key part for every kept analysis that reads them."""
    land, traps = LANDINGS.get(), _TRAPS.get()
    return (tuple(sorted(land.items())) if land else None,
            tuple(sorted(traps.items())) if traps else None)


def bsync_resume(texts, addrs, metas, fragment=False, landings=None):
    """``{BSYNC idx: (resume target idxs, unresolved)}`` exactly as build_cfg
    pairs them; the generator drains at an unresolved one. Kept for the scope
    (``barrier_flow.kept``)."""
    return _bf.kept(lambda: _kept_key("bsync_resume", texts, addrs, metas, fragment, landings),
                    lambda: _bsync_resume(texts, addrs, metas, fragment, landings), dict)


def _bsync_resume(texts, addrs, metas, fragment, landings):
    a2i, roots, tgt = _targets(texts, addrs, metas)
    return _resume(texts, roots, a2i, tgt, fragment=fragment,
                   landings=landings)[0]


def noreturn_traps(texts, addrs, metas, fragment=False, landings=None):
    """The BPT.TRAP rows build_cfg ends a path at (CFG.md "Traps"). Kept for the scope."""
    return _bf.kept(lambda: _kept_key("noreturn_traps", texts, addrs, metas, fragment, landings),
                    lambda: _noreturn_traps(texts, addrs, metas, fragment, landings),
                    lambda got: type(got)(got))


def _noreturn_traps(texts, addrs, metas, fragment, landings):
    a2i, roots, tgt = _targets(texts, addrs, metas)
    if not any(r == "BPT" for r in roots):
        return frozenset()
    return _resume(texts, roots, a2i, tgt, fragment=fragment,
                   landings=landings)[1]


def own_sync_callees(texts, addrs, metas, fragment=False, landings=None):
    """The callee entries whose own BSSY / BSYNC regions the pairing confirmed, which a
    ReturnProof of these rows may read so (barrier_flow.ReturnProof ``own_syncs``). Kept for
    the scope."""
    return _bf.kept(lambda: _kept_key("own_sync_callees", texts, addrs, metas, fragment, landings),
                    lambda: _own_sync_callees(texts, addrs, metas, fragment, landings),
                    lambda got: type(got)(got))


def _own_sync_callees(texts, addrs, metas, fragment, landings):
    a2i, roots, tgt = _targets(texts, addrs, metas)
    if "CALL" not in roots:
        return frozenset()
    return _resume(texts, roots, a2i, tgt, fragment=fragment,
                   landings=landings)[2]


Unknown = namedtuple("Unknown", "rows rets calls closed bsync abs_returns unproven")

#: Jump tables' proven landings by (function_key(texts), BRX address), for
#: unknown_transfers calls that name none. Set with ``jump_table_landings``.
LANDINGS = contextvars.ContextVar("sass_sched_jump_table_landings", default=None)


def function_key(texts):
    """Digest of a function's instruction texts, so one function's landings
    never apply to another's BRX at the same pc (see CFG.md). Each text is read
    up to its ``;``, so KernelBox's scheduler texts, which end in one, and the
    same texts cut there share a key."""
    h = hashlib.blake2b(digest_size=16)
    for t in texts:
        h.update(" ".join(str(t).split(";", 1)[0].split()).encode())
        h.update(b"\n")
    return h.hexdigest()


@contextlib.contextmanager
def jump_table_landings(by_addr, texts):
    """File ``by_addr`` ({BRX byte address: (target byte addresses)}) as the
    landings of the program ``texts`` for this block (see CFG.md)."""
    key = function_key(texts)
    val = {k: v for k, v in (LANDINGS.get() or {}).items() if k[0] != key}
    for b, ts in (by_addr or {}).items():
        val[(key, int(b))] = tuple(int(t) for t in ts)
    tok = LANDINGS.set(val or None)
    try:
        yield
    finally:
        LANDINGS.reset(tok)


#: Traps proven elsewhere by function_key(texts): {key: frozenset of rows}. Set
#: with ``given_traps``.
_TRAPS = contextvars.ContextVar("sass_sched_given_traps", default=None)


@contextlib.contextmanager
def given_traps(rows, texts):
    """For this block, the traps of the program ``texts`` that never return are
    ``rows``, proven elsewhere: every walk of these texts ends them and proves
    no other (CFG.md "Traps": an instrumented copy takes its original's)."""
    key = function_key(texts)
    val = {k: v for k, v in (_TRAPS.get() or {}).items() if k != key}
    val[key] = frozenset(int(r) for r in rows)
    tok = _TRAPS.set(val)
    try:
        yield
    finally:
        _TRAPS.reset(tok)


def given_for(texts):
    """The context's traps for ``texts`` (``given_traps``), or None."""
    return (_TRAPS.get() or {}).get(function_key(texts))


def traps_given():
    """Whether this context files traps for any program (``given_traps``). The Rust scheduler cannot see
    them, so the Rust route refuses a verify or schedule while they are set."""
    return bool(_TRAPS.get())


def proven_landings(texts, roots, a2i, landings=None):
    """``{BRX row: (target rows)}``: ``landings`` (row-keyed) or the context's
    entries for ``function_key(texts)``. Keys that are no BRX/BRXU/JMX row and
    targets off the rows are dropped."""
    if landings is None and LANDINGS.get():
        key = function_key(texts)
        landings = {a2i[b]: tuple(a2i.get(t, -1) for t in ts)
                    for (fk, b), ts in LANDINGS.get().items()
                    if fk == key and b in a2i}
    proven = {}
    for k, ts in (landings or {}).items():
        try:
            k, ts = int(k), tuple(int(t) for t in ts)
        except (TypeError, ValueError):
            continue
        if (0 <= k < len(roots) and roots[k] in ("BRX", "BRXU", "JMX")
                and ts and all(0 <= t < len(roots) for t in ts)):
            proven[k] = ts
    return proven


def check_lepc(lepc):
    """``lepc`` when it is a declared LEPC spelling (``LEPC_SPELLINGS``) or None, which declares
    none. Any other value is a caller's slip that would prove no call without a word, so it raises
    ValueError."""
    if lepc is not None and lepc not in LEPC_SPELLINGS:
        raise ValueError("unknown LEPC spelling %r: declare one of %s, or None when the texts' "
                         "spelling is unknown"
                         % (lepc, ", ".join(LEPC_SPELLINGS)))
    return lepc


def proven_call_rows(texts, addrs, metas=None, lepc=None):
    """The CALL rows of the system calls ``proven_syscalls`` proves, whose return a walk may follow
    to the row after the CALL; none without a declared LEPC spelling ``lepc``, or when the proof
    refuses or fails, so every CALL's return stays unfollowed (a failure is counted,
    :func:`proofs_raised`). An unknown spelling raises (:func:`check_lepc`)."""
    if check_lepc(lepc) is None:
        return frozenset()
    try:
        return frozenset(proven_syscalls(texts, addrs, metas, lepc=lepc) or ())
    except Exception:  # noqa: BLE001 -- no proof is no return followed
        _PROOFS_RAISED[0] += 1
        return frozenset()


_PROOFS_RAISED = [0]


def proofs_raised() -> int:
    """How many system-call proofs :func:`proven_call_rows` read as none because they raised, in this
    process: a caller that keeps a walk (kerneltools' ``sched._kept_reach``) keeps none found while the
    count moved, since a raised proof may have cut it short."""
    return _PROOFS_RAISED[0]


def reachable_rows(texts, addrs, lepc=None, calls_return=False, traps_resume=False):
    """The rows a run from row 0 reaches if every proven system call returns: the reach rule's evidence,
    which may leave out a row that runs (a keep it misses costs a raise to the law) but never holds
    one that cannot run while those calls return. It follows a row's fall-through (a conditional
    transfer's too, a guarded CALL's among them), a direct BRA or JMP target, a direct CALL into
    its callee, the jump-table targets the context proves and, given ``lepc`` (the texts' LEPC
    spelling, "absolute" or "displacement"), the return of each system call ``proven_syscalls``
    proves, to the row after it; never another CALL's own row after it, a RET, a BSYNC's resume or
    any register transfer. An unguarded trap or EXIT ends its path. A proven call's routine may
    not return (a failed assert's __assertfail traps), so the rows past it count as reached on the
    routine's return, which ptxas compiles them for (CFG.md "System calls").

    ``calls_return``: also follow a CALL's return to the row after it, proven or not, when its
    callee may return (:func:`_callee_may_return`): the rows a run reaches if every call that may
    return does. ``traps_resume``: also pass every unguarded trap to the row after it, which
    CFG.md "Traps" reads as a possible debugger continuation when the layout does not prove it
    dead. Neither ever reaches a row behind a branch over it, or after a call whose callee in this
    function has no path to a RET (:func:`_callee_may_return`, which counts a path that a nested
    call or a trap may cut short, unless the CFG ends that call or trap) or that the CFG ends
    because its callee never returns (CFG.md "Traps"). vouch.drop_vouched's reach_kept rule
    reads both (CFG.md "Rows the reach cannot prove"), and keeps a pair
    only while the edit leaves the program's control flow as it was (:func:`control_flow_change`),
    so a row these walks hold that never runs still never runs."""
    from rsi_core.sass_text import guard_may_skip
    metas = metas_for(texts)
    a2i, roots, _tgt = _targets(texts, addrs, metas)
    proven = proven_landings(texts, roots, a2i)
    cfg = build_cfg(texts, addrs, metas, landings=proven)
    returns = proven_call_rows(texts, addrs, metas, lepc)
    may_return = {}

    def call_returns(k):
        if k not in may_return:
            may_return[k] = _callee_may_return(texts, cfg, roots, a2i, proven, k)
        return may_return[k]
    seen, todo = set(), [0] if texts else []
    while todo:
        k = todo.pop()
        if k in seen:
            continue
        seen.add(k)
        if opcode_tok(texts[k]).startswith("BPT.TRAP") and not guard_may_skip(texts[k]) \
                and not traps_resume:
            continue        # an unguarded trap ends the launch
        b = cfg.block_of[k]
        if k + 1 < cfg.blocks[b][1]:
            todo.append(k + 1)      # row by row: a branch target need not start a block
        else:
            todo.extend(cfg.blocks[v][0] for v, kind in cfg.raw_succ[b]
                        if not (kind == "call" and not guard_may_skip(texts[k])
                                and k not in returns and not (calls_return and call_returns(k)))
                        and not (kind == "bsync" and cfg.blocks[v][0] != k + 1))
        todo.extend(proven.get(k, ()))
        if roots[k] == "CALL":
            todo.extend(t for t in (call_target(texts[k], a2i.get),) if t is not None)
    return frozenset(seen)


def _callee_may_return(texts, cfg, roots, a2i, proven, k):
    """Whether the CALL at row ``k`` may return: a call out of this function (an absolute target,
    or one through a register), or one whose callee here has a path to a RET along the edges the
    CFG names and the proven landings. The path may pass a trap the CFG does not prove ends its
    path, and a nested call's next row as if that call returned unless the CFG ends that call (a
    callee that never returns, CFG.md "Traps"), so a RET behind such a trap or such a nested call
    counts. A callee with no such path, one that only ends in an EXIT, never returns, so the rows
    after its call never ran (reachable_rows' ``calls_return``)."""
    t = call_target(texts[k], a2i.get)
    if t is None:
        return True
    seen, todo = set(), [t]
    while todo:
        q = todo.pop()
        if q in seen or not 0 <= q < len(texts):
            continue
        seen.add(q)
        if roots[q] == "RET":
            return True
        b = cfg.block_of[q]
        todo.extend([q + 1] if q + 1 < cfg.blocks[b][1] else
                    [cfg.blocks[v][0] for v, _kind in cfg.raw_succ[b]])
        todo.extend(proven.get(q, ()))
    return False


def may_rows(texts, addrs, lepc=None):
    """The rows a run from row 0 may reach, or None when that cannot be told (the reach rule drops a
    timing record only where none of its rows may run). Every edge the CFG names counts, a
    BSYNC's resume and a CALL's own row after it among them (none after a CALL the CFG ends,
    whose callee never returns), and an unguarded trap ends a path.
    Any LEPC or RET, a register transfer, a jump table with no proven targets or a transfer that
    names no row makes every row one that may run: blunt, never precise. Given ``lepc`` (the
    texts' LEPC spelling), a system call ``proven_syscalls`` proves and its LEPC are rows like any
    other: the routine returns to the row after the CALL, which the CALL's own edge names."""
    from rsi_core.sass_text import guard_may_skip
    metas = metas_for(texts)
    a2i, roots, tgt = _targets(texts, addrs, metas)
    proven = proven_landings(texts, roots, a2i)
    calls = proven_call_rows(texts, addrs, metas, lepc)
    pairs = calls | {k - 1 for k in calls}
    if any(k not in pairs and (
            r in ("LEPC", "RET") or (r.startswith(("BRX", "JMX")) and k not in proven)
            or (r in ("BRA", "JMP") and tgt[k] is None and may_take(texts[k]))
            or (r == "CALL" and call_target(texts[k], a2i.get) is None))
           for k, r in enumerate(roots)):
        return None
    cfg = build_cfg(texts, addrs, metas, landings=proven)
    unk = unknown_transfers(texts, addrs, metas, cfg=cfg, landings=proven)
    if unk.rows or unk.calls or unk.bsync:
        return None
    seen, todo = set(), [0] if texts else []
    while todo:
        k = todo.pop()
        if k in seen:
            continue
        seen.add(k)
        if opcode_tok(texts[k]).startswith("BPT.TRAP") and not guard_may_skip(texts[k]):
            continue
        b = cfg.block_of[k]
        todo.extend([k + 1] if k + 1 < cfg.blocks[b][1] else
                    [cfg.blocks[v][0] for v, _kind in cfg.raw_succ[b]])
        todo.extend(proven.get(k, ()))
        if roots[k] == "CALL" and k not in calls:
            todo.append(call_target(texts[k], a2i.get))
    return frozenset(seen)






#: the roots of a control row beyond analyze_deps.CONTROL_ROOTS (the metas' roots that may transfer
#: control): a trap and the return from one, which end or resume a path; the LEPC and ULEPC rows,
#: which name a call's return row; RPCMOV, which sets or copies the pc a trap returns to; PRET; and
#: BMOV, R2B and B2R, which move the convergence barriers a BSYNC reads
FLOW_EXTRA_ROOTS = frozenset(("BPT", "RTT", "PRET", "LEPC", "ULEPC", "RPCMOV", "BMOV", "R2B",
                              "B2R"))
#: the rarer call, return and jump forms, whose landing this test has no reading of, and RTT, which
#: returns to the pc an RPCMOV or the trap itself left in a register no text names
_OPAQUE_ROOTS = frozenset(("CALLU", "CALLA", "JCAL", "LONGJMP", "RETU", "PRET", "RTT"))
#: a constant-bank operand, c[bank][offset] or the bindless cx[...][...], which no store changes
_CONST_BANK_RE = re.compile(r"(?<![\w.])cx?\[[^\]]*\](?:\[[^\]]*\])?")
#: the texture and surface reads, whose operands name no bracketed address
_TEXTURE_ROOTS = ("TEX", "TLD", "TMML", "TXD", "TXQ", "SULD", "SUATOM", "SURED")
_PRED_RE = re.compile(r"^U?P(?:[0-7]|T)$")
#: Rule (b)'s list of rows known not to feed control flow except through the registers their metas
#: write (and memory, for a store), by opcode class and named root by root, so a root it does not
#: name refuses (a list by scheduling pipe let a special-register read
#: and a resource-state row through, as their pipes also hold plain arithmetic). These roots compute
#: only the registers their metas write: integer and float arithmetic, logic, shifts, moves and
#: conversions, on the vector and the uniform datapath, the register-only matrix multiplies, a NOP,
#: and the loads, from memory and from a constant bank. A row that sets a predicate is never on it
_PLAIN_ROOTS = frozenset((
    # integer arithmetic, logic, shifts, moves and selects
    "IADD", "IADD3", "IADD32I", "IMAD", "IMUL", "IMUL32I", "IMNMX", "IABS", "ISCADD", "ISCADD32I",
    "LEA", "LOP", "LOP3", "LOP32I", "SHF", "SHL", "SHR", "SGXT", "BMSK", "BREV", "FLO", "POPC",
    "PRMT", "SEL", "MOV", "MOV32I", "MOV64IUR", "R2UR", "IDP", "IDP4A", "VABSDIFF",
    "VABSDIFF4", "VIADD", "VIADDMNMX", "VIMNMX", "VIMNMX3", "VHMNMX", "CLMAD",
    # float arithmetic and conversions
    "FADD", "FADD2", "FADD32I", "FFMA", "FFMA2", "FFMA32I", "FMUL", "FMUL2", "FMUL32I", "FHADD",
    "FHFMA", "FMNMX", "FMNMX3", "FSEL", "FSET", "HADD2", "HADD2_32I", "HFMA2", "HFMA2_32I",
    "HMUL2", "HMUL2_32I", "HMNMX2", "HSET2", "QADD4", "QFMA4", "QMUL4", "DADD", "DFMA", "DMUL",
    "MUFU", "F2F", "F2I", "I2F", "I2I", "F2FP", "F2IP", "I2FP", "I2IP", "FRND",
    # the register-only matrix multiplies
    "HMMA", "IMMA", "DMMA",
    # the uniform datapath's arithmetic, logic, moves and conversions
    "UIADD3", "UIMAD", "UIMNMX", "UIABS", "ULEA", "ULOP", "ULOP3", "ULOP32I", "USHF", "USHL",
    "USHR", "USGXT", "UBMSK", "UBREV", "UFLO", "UPOPC", "UPRMT", "USEL", "UMOV", "UMOV32I",
    "UP2UR", "UVIADD", "UVIMNMX", "UFADD", "UFFMA", "UFMUL", "UFHADD", "UFHFMA", "UFMNMX",
    "UFSEL", "UFSET", "UF2F", "UF2FP", "UF2I", "UF2IP", "UI2F", "UI2FP", "UI2I", "UI2IP", "UFRND",
    # a NOP, and the loads, which write only the registers their metas name
    "NOP", "LD", "LDG", "LDL", "LDS", "LDSM", "LDC", "LDCU", "ULDC"))
#: and the stores and atomics, which write memory as well
_STORE_ROOTS = frozenset(("ST", "STG", "STL", "STS", "STSM", "ATOM", "ATOMG", "ATOMS", "RED",
                          "REDG"))
#: why some roots the list leaves out are off it, in words, so the refusal names the reason: they
#: read or change what no register holds
_OFF_LIST_WHY = {
    **{r: "reads a special register" for r in ("S2R", "S2UR", "CS2R", "CS2UR")},
    **{r: "changes resource state" for r in ("UVIRTCOUNT", "USETMAXREG", "USETSHMSZ")},
    **{r: "reads other lanes or the active mask" for r in (
        "VOTE", "VOTEU", "ACTIVEMASK", "ELECT", "CREDUX", "REDUX", "MATCH", "SHFL", "FSWZADD")},
    **{r: "reads or writes attribute memory" for r in ("ALD", "AST", "IPA")},
    "P2R": "packs the predicates into a register"}
#: the name control_flow_change gives memory, a special register or a texture in a chain of rows
_STATE = "memory"
#: and every register, which a callee outside the program may read and write (_outside_call)
_ANY = "any register"
_CALL_ABS_RE = re.compile(r"^(?:@!?U?P(?:[0-7]|T)\s+)?CALL(?:\.[A-Z0-9_]+)*\.ABS\b")
#: a call whose target a register holds
_CALL_REG_RE = re.compile(r"^(?:@!?U?P(?:[0-7]|T)\s+)?CALL(?:\.[A-Z0-9_]+)*\s+U?R\d+\b")
_LIT_TAIL_RE = re.compile(r"^(?P<head>.*,\s*)(?P<lit>-?0x[0-9a-fA-F]+)$")
_SPELLING_WORDS = {"absolute": "an absolute pc", "displacement": "a displacement"}


def _flat(text):
    """A row's text up to its ``;``, its whitespace collapsed (as :func:`function_key` reads it)."""
    return " ".join(str(text).split(";", 1)[0].split())


#: an operand's reuse flag, a control bit the scheduler sets rather than part of the row
_REUSE_RE = re.compile(r"\.reuse\b")
#: a general or uniform register, whose pair's other half :func:`_pair_halves` names
_GPR_RE = re.compile(r"^(U?R)(\d+)$")


def _row_text(text):
    """A row as rule (b)'s test compares it: :func:`_flat`, with no reuse flag."""
    return _REUSE_RE.sub("", _flat(text))


def _pair_halves(regs):
    """``regs`` and the other half of each general or uniform register's aligned pair. A control
    row's operand is read this widely because classifiers disagree: the scheduler's reads a BRX,
    JMX or BRXU register as a pair, the default classifier as one register."""
    out = set(map(str, regs))
    for r in list(out):
        m = _GPR_RE.match(r)
        if m is not None:
            out.add("%s%d" % (m.group(1), int(m.group(2)) ^ 1))
    return out


def flow_row(root):
    """Whether a row whose metas' root is ``root`` is a control row to rule (b)'s test
    (:func:`control_flow_change`): a root of analyze_deps.CONTROL_ROOTS (classify_cached reads a
    row that never transfers as a NOP) or of FLOW_EXTRA_ROOTS, any BRX* or JMX* root, or a root
    nvdisasm has no mnemonic for (fast.UNKNOWN_ROOT_PREFIX, "__"), which may be anything."""
    return root in CONTROL_ROOTS or root in FLOW_EXTRA_ROOTS or indirect(root) or \
        root.startswith("__")


def _flow_key(text, root, addr, a2i, spellings):
    """(``text`` with its row literal set aside, the rows that literal names, -1 for no row): a
    direct branch's, relative call's, BSSY's or collective WARPSYNC's target (rsi_core.sass_text's
    PCREL_RE, or a JMP's trailing literal) is one row; an LEPC's or ULEPC's return row is one per
    spelling in ``spellings``, an absolute pc or a displacement from the row's own ``addr``. Any
    other literal, a symbolic target among them, stays in the text."""
    from rsi_core.sass_text import PCREL_RE
    m = PCREL_RE.match(text)
    if m is not None:
        try:
            pc = int(m.group("target"), 0)
        except ValueError:
            return text, ()
        return m.group("head") + "<row>", (a2i.get(pc, -1),)
    mj = BRANCH_TGT_RE.search(text) if root == "JMP" else None
    if mj is not None:
        return text[:mj.start()] + "<row>", (a2i.get(int(mj.group(1), 16), -1),)
    ml = _LIT_TAIL_RE.match(text) if root in ("LEPC", "ULEPC") else None
    if ml is not None:
        lit = int(ml.group("lit"), 16)
        return ml.group("head") + "<row>", tuple(
            a2i.get(lit if s == "absolute" else addr + lit, -1) for s in spellings)
    return text, ()


def _opaque(texts, roots, addrs, k, shaped):
    """Whether row ``k`` is a transfer this test has no reading of: a rarer call, return or jump
    form, a root with no mnemonic, or an absolute CALL that is neither one of the system calls
    ``shaped`` holds nor right after an ``LEPC R20`` that names its return row (with neither, its
    return address may sit in any register)."""
    root = roots[k]
    if root in _OPAQUE_ROOTS or root.startswith("__"):
        return True
    if root != "CALL" or not _CALL_ABS_RE.match(texts[k]) or k in shaped:
        return False
    return not (k > 0 and addrs[k] - addrs[k - 1] == 16 and _LEPC_R20_RE.match(texts[k - 1]))


def _outside_call(text, root):
    """Whether a row is a call whose callee may be outside the program (an absolute call, or a call
    through a register): the walk sees none of that callee's rows, so rule (b)'s test counts the
    call as reading and writing every register and memory (vprintf's
    return value R4 decided a branch, and an edit to one of its arguments kept the pair)."""
    return root == "CALL" and bool(_CALL_ABS_RE.match(text) or _CALL_REG_RE.match(text))


def _reads_mutable(text, root):
    """Whether a row reads what an edited row may change without writing a register: memory other
    than a constant bank (a bracketed address), a special register, or a texture or surface."""
    body = _CONST_BANK_RE.sub("", text)
    return "[" in body or "SR_" in body or root.startswith(_TEXTURE_ROOTS)


@functools.lru_cache(maxsize=None)
def _catalog(path, arch):
    """{root: scheduling pipe} of the pipes.json at ``path``, read as analyze_deps.load_pipes reads
    it, or {} when the file is unreadable or its ``_meta.arch`` names another arch."""
    try:
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
    except (OSError, ValueError):
        return {}
    meta = raw.get("_meta") if isinstance(raw, dict) else None
    if not isinstance(raw, dict) or (meta.get("arch") if isinstance(meta, dict) else None) \
            not in (None, arch):
        return {}
    return {r: v["scheduling_pipe"] if "scheduling_pipe" in v else v.get("pipe")
            for r, v in raw.items() if isinstance(v, dict)}


def plain_row_pipes(arch):
    """(the pipes.json path, its {root: scheduling pipe}) for ``arch``: the catalog rule (b)'s
    refusal reads to say that a root it does not list is no opcode of the arch (:func:`_off_list`).
    The per-arch catalog, as analyze_deps._default_pipes resolves it, so a scheduler's bundle-local
    copy changes nothing."""
    import sass_rw
    from analyze_deps import _default_pipes
    canon = sass_rw.ARCH_ALIAS.get(str(arch), str(arch))
    path = os.path.abspath(_default_pipes(canon))
    return path, _catalog(path, canon)


def _off_list(root, writes, pipes, arch):
    """Why a row of ``root`` whose metas write ``writes`` is not on rule (b)'s list of rows known
    not to feed control flow, in words, or None when it is: a row that sets a predicate never is,
    with no arch named no row is, and otherwise its root is on the list by name (_PLAIN_ROOTS,
    _STORE_ROOTS) or off it. ``pipes``: the arch's catalog, which names a root that is no opcode of
    the arch."""
    preds = sorted(r for r in writes if _PRED_RE.match(r))
    if preds:
        return "it sets %s" % ", ".join(preds)
    if arch is None:
        return "no arch is named, so the list holds no row"
    if root in _PLAIN_ROOTS or root in _STORE_ROOTS:
        return None
    if root in _OFF_LIST_WHY:
        return "%s %s" % (root, _OFF_LIST_WHY[root])
    if not pipes.get(root):
        return "%s's pipes.json has no pipe for %s" % (arch, root)
    return "%s is not one of the listed opcode classes" % root


def _may_write_state(root, pipes):
    """Whether a row of ``root`` may write memory or other state a row reads with no register:
    every root but those rule (b)'s list holds as computing only registers (a store does write
    memory, and a call's callee may). ``pipes`` is unread, kept for the callers."""
    return root not in _PLAIN_ROOTS


def _row_words(k):
    """An edited row, in words."""
    return "row %d" % k if k >= 0 else "no row"


def _orig_words(q, to_after):
    """An original row and where the edit put it, in words."""
    if q < 0:
        return "no row"
    k = to_after.get(q)
    return "original row %d (%s)" % (q, "row %d after the edit" % k if k is not None
                                     else "gone after the edit")


def control_flow_refusal(why):
    """Rule (b)'s refusal of a pair the reach cannot prove, when :func:`control_flow_change` says
    ``why`` the edit may have changed the control flow (vouch.drop_vouched's record note,
    KernelBox's pristine waiver)."""
    return ("unproven-reach: the edit may change the control flow (%s), so NVIDIA's spacing below "
            "the law is not kept" % why)


def control_flow_change(before, after, origin, before_addrs=None, after_addrs=None, lepc=None,
                        arch=None):
    """None when the edit that made ``after`` from ``before`` leaves the program's control flow as
    it was, else what it changed or may have changed and at which row, in words
    (:func:`control_flow_refusal`). Rule (b) keeps NVIDIA's spacing for a pair the reach cannot
    prove only then (CFG.md "Rows the reach cannot prove"). ``origin``: each ``after`` row's
    ``before`` row, None for a row the edit added. ``before_addrs``, ``after_addrs``: each
    program's pcs, 16 per row by default. ``lepc``: both programs' LEPC spelling, None when
    unknown. ``arch``: the programs' arch; with none, no changed row is on the list below.

    Rows are compared without their ``.reuse`` flags (:func:`_row_text`), which are control bits
    the scheduler sets. An edit that changes no row and moves none keeps the control flow.
    Otherwise it is kept when all of these hold:

    - The control rows (:func:`flow_row`) match one for one through ``origin``, in order, with
      the same text. A literal that names a row is compared as that row, through ``origin``: a
      branch's, call's, BSSY's or collective WARPSYNC's target, and an LEPC's return row in the
      ``lepc`` spelling, or in each spelling when none is declared. A system call in ptxas's
      shape in both programs (proven_syscalls' shape, whatever row its LEPC names) has its LDC.64
      compared as a control row too, and the register it takes its bank-4 slot from is a control
      input below, so its callee is the original's. A control row that matched is no changed row
      below, a branch retargeted past an inserted row among them.
    - Every row the edit kept stays between the same two control rows.
    - No transfer this test has no reading of (:func:`_opaque`) is there.
    - A control row that takes its landing from a register, a constant bank or memory (a RET, an
      indirect branch or jump, a call through a register outside the system-call shape, an
      RPCMOV) sees no row added, removed or moved, because a pc an unchanged row or bank holds as
      a literal would name another row. A mask register is no landing.
    - Every row the edit adds, removes or rewrites, in its old text and its new one, is on the
      list of rows known not to feed control flow except through the registers they write
      (:func:`_off_list`: by opcode class, each root named, so an unlisted one refuses), and writes
      no register that a control input is computed from. The control inputs are every operand
      of a control row, a guard among them, the register a shaped call's LDC.64 takes its slot
      from, the return address an LEPC outside that shape writes, and every operand of a row
      that sets a predicate; a control row's operand is read with its aligned pair's other half
      (:func:`_pair_halves`), and only a control row's. "Computed from" follows every row that
      writes such a register, in either program, back through the registers it reads.
    - When a row in such a chain reads memory, a special register or a texture, every row that
      may write memory joins the chain, and the edit changes no such row.
    - A call whose callee is outside the program (:func:`_outside_call`: an absolute call, or one
      through a register) counts as writing every register, so it is a writer of every control
      input, and as reading every register and memory, since the walk sees none of its callee's
      rows. So beside one, an edit that writes a register or may write memory refuses.
    - The rows of those chains, the control rows, the rows that set a predicate and the rows a
      control row names keep their order, so the same writer reaches each control input.

    The walk follows registers by name and ignores order, so in a kernel with a RET, an indirect
    branch, a register call, a BRA.DIV or a register WARPSYNC most edits that change a row's text
    refuse; an order-aware walk is the follow-up."""
    check_lepc(lepc)
    spellings = (lepc,) if lepc is not None else LEPC_SPELLINGS
    bt, at = [_row_text(t) for t in before], [_row_text(t) for t in after]
    ba = list(before_addrs) if before_addrs is not None else [16 * q for q in range(len(bt))]
    aa = list(after_addrs) if after_addrs is not None else [16 * k for k in range(len(at))]
    if len(ba) != len(bt) or len(aa) != len(at):
        raise ValueError("control_flow_change: %d and %d pcs for %d and %d rows"
                         % (len(ba), len(aa), len(bt), len(at)))
    origin = list(origin)
    if len(origin) != len(at):
        return "the origin map names %d rows for %d edited rows" % (len(origin), len(at))
    to_after = {}
    for k, q in enumerate(origin):
        if q is None:
            continue
        if isinstance(q, bool) or not isinstance(q, int) or not 0 <= q < len(bt):
            return "row %d's origin, %r, is no original row" % (k, q)
        if q in to_after:
            return "original row %d is the origin of rows %d and %d" % (q, to_after[q], k)
        to_after[q] = k
    in_place = len(bt) == len(at) and ba == aa and origin == list(range(len(at)))
    if in_place and bt == at:
        return None
    try:
        bcls = [classify_cached(t, allow_guess=True) for t in bt]
        acls = [classify_cached(t, allow_guess=True) for t in at]
    except Exception as e:  # noqa: BLE001 -- a row no classifier reads may be anything
        return "a row cannot be read (%s)" % type(e).__name__
    broots, aroots = [m[3] for m in bcls], [m[3] for m in acls]
    try:
        bsys = _syscall_joins(bt, ba, None, None, shape_only=True)
        asys = _syscall_joins(at, aa, None, None, shape_only=True)
    except Exception:  # noqa: BLE001 -- no shape: every absolute call is read by its registers
        bsys = asys = (None, None, None)
    if bsys[0] is None or asys[0] is None:
        bsys = asys = ({}, None, {})
    bctl = [q for q, r in enumerate(broots) if flow_row(r) or q in bsys[2].values()]
    actl = [k for k, r in enumerate(aroots) if flow_row(r) or k in asys[2].values()]
    bset, aset = set(bctl), set(actl)
    b_at = {a: q for q, a in enumerate(ba)}
    a_at = {a: k for k, a in enumerate(aa)}

    # the control rows, one for one, each the same text naming the same rows
    landings = set()
    for q in bctl:
        k = to_after.get(q)
        if k is None:
            return "original row %d, %s, is gone" % (q, bt[q])
        changed = "original row %d, %s, is %s at row %d" % (q, bt[q], at[k], k)
        if k not in aset:
            return changed
        kb, nb = _flow_key(bt[q], broots[q], ba[q], b_at, spellings)
        ka, na = _flow_key(at[k], aroots[k], aa[k], a_at, spellings)
        if kb != ka or len(nb) != len(na):
            return changed
        landings.update(t for t in nb if t >= 0)
        if broots[q] in ("LEPC", "ULEPC"):
            if all(tq < 0 for tq in nb):
                return "original row %d, %s, names no row" % (q, bt[q])
            for s, tq, tk in zip(spellings, nb, na):
                if (tq < 0 and tk >= 0) or (tq >= 0 and to_after.get(tq) != tk):
                    return "original row %d, %s, read as %s, returns to %s, not to %s" % (
                        q, bt[q], _SPELLING_WORDS[s], _row_words(tk), _orig_words(tq, to_after))
        elif nb:
            if nb[0] < 0:
                return "original row %d, %s, names no row" % (q, bt[q])
            if to_after.get(nb[0]) != na[0]:
                return "original row %d, %s, lands on %s, not on %s" % (
                    q, bt[q], _row_words(na[0]), _orig_words(nb[0], to_after))
    for k in actl:
        q = origin[k]
        if q is None:
            return "row %d adds %s" % (k, at[k])
        if q not in bset:
            return "row %d adds %s in place of original row %d, %s" % (k, at[k], q, bt[q])
    for q0, q1 in zip(bctl, bctl[1:]):
        if to_after[q1] < to_after[q0]:
            return "original rows %d, %s, and %d, %s, swapped places" % (q0, bt[q0], q1, bt[q1])
    # every kept row between the same two control rows
    for q, k in sorted(to_after.items()):
        sb, sa = bisect.bisect_left(bctl, q), bisect.bisect_left(actl, k)
        if sb != sa:
            c = bctl[min(sb, sa)]
            return "row %d, %s, moved across original row %d, %s" % (k, at[k], c, bt[c])

    sides = (("original row", bt, broots, ba, bctl, bsys, bcls),
             ("row", at, aroots, aa, actl, asys, acls))
    for frame, texts, roots, addrs, ctl, sys_, _cls in sides:
        for k in ctl:
            if _opaque(texts, roots, addrs, k, sys_[0]):
                return ("%s %d, %s, is a transfer this test has no reading of, so only an edit "
                        "that changes no row keeps the control flow" % (frame, k, texts[k]))

    # a control row that takes its landing from a register, a constant bank or memory: a pc held
    # as a literal by a row or a bank the edit left alone names another row once a row moves
    if not in_place:
        for frame, texts, roots, _addrs, ctl, sys_, cls in sides:
            for k in ctl:
                got = sorted(r for r in _pair_halves(cls[k][0]) if not _PRED_RE.match(r))
                if "[" in texts[k]:
                    got.append("a constant bank or memory")
                if k in sys_[0] or not (roots[k] == "RPCMOV" or got and (
                        roots[k] in ("RET", "CALL", "JMP") or indirect(roots[k]))):
                    continue
                return "%s %d, %s, %s, so the edit may add, remove or move no row" % (
                    frame, k, texts[k], "takes its landing from %s" % ", ".join(got)
                    if roots[k] != "RPCMOV" else "sets or copies the pc a trap returns to")

    # the rows the edit adds, removes or rewrites: (side, row, words), each text once. A control
    # row matched its original above, a literal that names the same row through the origin map
    # included (a branch retargeted past an inserted row), so it is no change
    edits = []
    for k, q in enumerate(origin):
        if q is None:
            edits.append((1, k, "row %d, %s," % (k, at[k])))
        elif at[k] != bt[q] and q not in bset:
            edits.append((1, k, "row %d, %s," % (k, at[k])))
            edits.append((0, q, "original row %d, %s, which the edit rewrote," % (q, bt[q])))
    edits += [(0, q, "original row %d, %s, which the edit removes," % (q, bt[q]))
              for q in range(len(bt)) if q not in to_after]
    pipes = plain_row_pipes(arch)[1] if arch is not None else {}
    for side, k, words in edits:
        m = (bcls, acls)[side][k]
        why = _off_list(m[3], {str(r) for r in m[1]}, pipes, arch)
        if why is not None:
            return "%s is not on the list of rows known not to feed control flow (%s)" % (
                words, why)
    try:
        metas = (metas_for(bt), metas_for(at))
    except Exception as e:  # noqa: BLE001 -- a guessed row's writes are unknown
        return "a row's reads and writes are unknown (%s)" % type(e).__name__

    def row(side, k):
        return "%s %d (%s)" % (sides[side][0], k, sides[side][1][k])
    # held: {register, or _STATE: (the row that reads it, the control input it leads to)}
    held, todo = {}, []

    def hold(side, k, sink, pairs=False):
        # pairs: a control row's operand, read as a register pair (_pair_halves). A call whose
        # callee is outside the program reads every register and memory, as far as the walk knows
        # (_ANY holds both)
        reads = metas[side][k][0]
        text, root = sides[side][1][k], sides[side][2][k]
        for r in sorted(_pair_halves(reads) if pairs else set(map(str, reads))) + (
                [_ANY] if _outside_call(text, root) else
                [_STATE] if _reads_mutable(text, root) else []):
            if r not in held:
                held[r] = (row(side, k), sink)
                todo.append(r)
    setters = set()
    for side, (_frame, _texts, roots, _addrs, ctl, sys_, _cls) in enumerate(sides):
        for k in ctl:
            hold(side, k, row(side, k), pairs=True)
            if roots[k] in ("LEPC", "ULEPC") and k not in sys_[0].values():
                # the return address a callee outside the program reads
                for r in map(str, metas[side][k][1]):
                    if r not in held:
                        held[r] = ("the return of the call after %s" % row(side, k),) * 2
                        todo.append(r)
        for k, m in enumerate(metas[side]):
            if any(_PRED_RE.match(str(r)) for r in m[1]):
                setters.add((side, k))
                hold(side, k, row(side, k))
    writers = collections.defaultdict(list)
    state_writers, reg_writers, calls = [], [], []
    for side, (_frame, texts_, roots, *_rest) in enumerate(sides):
        for k, m in enumerate(metas[side]):
            for r in m[1]:
                writers[str(r)].append((side, k))
            if m[1]:
                reg_writers.append((side, k))
            if _may_write_state(roots[k], pipes):
                state_writers.append((side, k))
            if _outside_call(texts_[k], roots[k]):
                # its callee may write any register, the value a later row reads among them
                calls.append((side, k))
    feed = set()
    while todo:
        r = todo.pop()
        for w in (state_writers if r == _STATE else reg_writers + state_writers + calls
                  if r == _ANY else writers.get(r, []) + calls):
            if w not in feed:
                feed.add(w)
                hold(w[0], w[1], held[r][1])

    def reads(r, what):
        # "<the row that reads r> reads <what>[ on the way to <the control input>]"
        reader, sink = held[r]
        return " ".join(["%s reads" % reader] + ([what] if what else []) + (
            [] if reader == sink else ["on the way to", sink]))
    for side, k, words in edits:
        hit = sorted(set(held) & {str(r) for r in metas[side][k][1]})
        if hit:
            return "%s writes %s, which %s" % (words, ", ".join(hit), reads(hit[0], ""))
        if _STATE in held and _may_write_state(sides[side][2][k], pipes):
            return "%s may write memory, and %s" % (
                words, reads(_STATE, "memory, a special register or a texture"))
    # a call whose callee is outside the program may read any register and memory, so beside one
    # an edit that writes either refuses, after every reason that names a reader
    if _ANY in held:
        for side, k, words in edits:
            wrote = sorted(str(r) for r in metas[side][k][1])
            if wrote:
                return "%s writes %s, and %s" % (words, ", ".join(wrote), reads(
                    _ANY, "any register (its callee is outside the program)"))
            if _may_write_state(sides[side][2][k], pipes):
                return "%s may write memory, and %s" % (words, reads(
                    _ANY, "memory (its callee is outside the program)"))

    # the same writer reaches each control input: the chains' rows, the control rows, the rows
    # that set a predicate and the rows a control row names keep their order
    keep = set(bctl) | landings | {k if side == 0 else origin[k] for side, k in feed | setters}
    last = None
    for q in sorted(keep - {None}):
        k = to_after.get(q)
        if k is None:
            return "original row %d, %s, which a control input is computed from, is gone" % (
                q, bt[q])
        if last is not None and k < last[1]:
            return ("original row %d, %s, moved above original row %d, %s, so another row may "
                    "reach a control input" % (q, bt[q], last[0], bt[last[0]]))
        last = (q, k)
    return None


#: ``RET.REL[.NODEC] Rn <base>`` (sass_sched.retaddr reads the same spelling)
_RET_REL_BASE_RE = re.compile(r"^(?:@!?U?P[0-6T]\s+)?RET\.REL(?:\.NODEC)?\s+R\d+\s+"
                              r"(-?0x[0-9a-fA-F]+|-?\d+|`\([^)]+\))\s*;?\s*$")


def ret_rel_base(text):
    """The base of a ``RET.REL Rn <base>`` row: an int, a label symbol, or None."""
    m = _RET_REL_BASE_RE.match((text or "").strip())
    if not m:
        return None
    b = m.group(1)
    return b[2:-1] if b.startswith("`") else int(b, 0)


def _returns_from_first_pc(text, pc, first):
    """Does the ``RET.REL`` at ``pc`` add its register to ``first``, the pc the
    baked return pc is relative to? Absolute, displacement and own-symbol
    spellings pass (see CFG.md)."""
    lit = ret_rel_base(text)
    if isinstance(lit, str):
        return not lit.startswith((".", "$"))
    return lit is not None and first in (lit, pc + lit)


def unknown_transfers(texts, addrs, metas, cfg=None, landings=None, fragment=False):
    """The transfers no walk over the CFG can see, for the strict gate and
    the generator: ``rows``, ``rets``, ``calls``, ``closed``, ``bsync``,
    ``abs_returns`` and ``unproven`` (each defined in CFG.md). ``landings``:
    ``{BRX row: (target rows)}``, None for the context's; only ``closed`` and
    the RET proof read them. Kept for the scope when ``cfg`` is None (a given
    graph is not keyed); every field is immutable, so a hit is the kept answer."""
    if cfg is not None:
        return _unknown_transfers(texts, addrs, metas, cfg, landings, fragment)
    return _bf.kept(lambda: _kept_key("unknown_transfers", texts, addrs, metas, fragment,
                                      landings),
                    lambda: _unknown_transfers(texts, addrs, metas, None, landings, fragment),
                    lambda got: got)


def _unknown_transfers(texts, addrs, metas, cfg, landings, fragment):
    a2i = {a: i for i, a in enumerate(addrs)}
    # a meta may name a control root for a row that never transfers: the
    # text decides
    roots = ["NOP" if dead_transfer(m[3], t) else m[3] for m, t in zip(metas, texts)]
    # the proven landings: explicit, or this function's context entries
    proven = proven_landings(texts, roots, a2i, landings)
    c = cfg if cfg is not None else build_cfg(texts, addrs, metas,
                                              fragment=fragment,
                                              landings=proven)
    ends = [e for _s, e in c.blocks]
    bsync = {k for k, (_t, un) in bsync_resume(texts, addrs, metas,
                                               fragment, proven).items()
             if un}
    label, own = collective_regions(roots, texts, a2i.get)
    rows = set(bsync)
    rows.update(k for k, v in (*label.items(), *own.items()) if v is None)
    for k, r in enumerate(roots):
        if indirect(r) or (r in ("BRA", "JMP")
                           and _direct_target(texts[k], a2i) is None):
            rows.add(k)
    calls, any_abs, abs_returns = set(), False, set()
    callers = collections.defaultdict(list)
    for k, r in enumerate(roots):
        if r == "CALL":
            ct = call_target(texts[k], a2i.get)
            if ct is not None:
                callers[ct].append(k)
            elif ".ABS" in opcode_tok(texts[k]):
                any_abs = True
                nxt = texts[k + 1] if k + 1 < len(texts) else None
                if nxt is not None and not (
                        roots[k + 1] == "BPT" and ".TRAP" in nxt
                        and not guard_of(nxt)):
                    abs_returns.add(k)
            else:
                calls.add(k)
    # the RETs each resolvable callee reaches, and their ReturnProof
    callee_rets, unproven = set(), set()
    callee_blocks = set()       # every block a resolvable callee reaches
    # a proven jump table's landing is another way into a callee, or past a bake (as the pairing reads it).
    # The transfers no row names (``rows``) are not handed over: they make the function loose or leave
    # callee_xfer set below, so none of its RETs is counted as staying, whatever the proof says
    # and the traps the CFG ends end the proof's paths too, as they end the walk below (a callee
    # laid right below another's trap is no part of it)
    proof = ReturnProof(roots, texts, a2i.get, jumps=proven,
                        noreturn=noreturn_traps(texts, addrs, metas, fragment, proven),
                        own_syncs=own_sync_callees(texts, addrs, metas, fragment, proven))
    for f, cs in callers.items():
        todo, seen = [c.block_of[f]], set()
        while todo:
            b = todo.pop()
            if b in seen:
                continue
            seen.add(b)
            callee_blocks.add(b)
            k = ends[b] - 1
            if roots[k] == "RET":
                callee_rets.add(k)
                if not proof.proven(f, k, cs):
                    unproven.add(k)
            todo.extend(v for v, _k in c.raw_succ[b])
    # a callee RET.REL whose base is not the function's first pc returns
    # outside the baked rows (as sass_sched.retaddr requires)
    base0 = addrs[0] if addrs else 0
    unproven.update(k for k in callee_rets
                    if ret_rel_base(texts[k]) is not None
                    and not _returns_from_first_pc(texts[k], addrs[k] if addrs else 16 * k,
                                                   base0))
    # Paths from block 0 that enter no callee: one meeting a RET or a transfer
    # no row names makes every RET ``loose``. A proven jump table goes on to its
    # landings; read as landing anywhere, a switch beside a divide's CALL made
    # the divide's proven RET.REL return anywhere.
    own_ret = met_rows = False
    todo, seen = ([0] if c.blocks else []), set()
    while todo and not own_ret:
        b = todo.pop()
        if b in seen:
            continue
        seen.add(b)
        k = ends[b] - 1
        own_ret = own_ret or roots[k] == "RET"
        if k in proven:
            todo.extend(c.block_of[t] for t in proven[k])
        else:
            met_rows = met_rows or k in rows
        todo.extend(v for v, _k in c.raw_succ[b])
    # so does a jump table landing inside a callee (it enters other than by
    # its CALL)
    into_callee = any(c.block_of[t] in callee_blocks
                      for ts in proven.values() for t in ts)
    loose = own_ret or met_rows or into_callee
    # a transfer inside a callee whose landing the callee walk cannot follow
    # may enter any callee: not closed. ``rets`` keeps the resume-edge reading the
    # drains are built on.
    callee_xfer = any(c.block_of[k] in callee_blocks for k in rows)
    all_rets = {k for k, r in enumerate(roots) if r == "RET"}
    rets = all_rets if (calls or loose) else (all_rets - callee_rets) | unproven
    # the RETs that may leave (``closed``): all when the function returns
    # itself, else all but a callee's proven RET.REL no CALL-less path reaches
    free, anywhere = set(), own_ret or into_callee or callee_xfer
    todo = [0] if c.blocks else []
    while todo and not anywhere:
        b = todo.pop()
        if b in free:
            continue
        free.add(b)
        todo.extend(v for v, _k in c.raw_succ[b])
        for k in range(c.blocks[b][0], ends[b]):
            if k in proven:
                todo.extend(c.block_of[t] for t in proven[k])
            elif k in rows:
                anywhere = True
    own = set() if anywhere else {
        k for k in callee_rets - unproven
        if _returns_from_first_pc(texts[k], addrs[k] if addrs else 16 * k, base0)
        and c.block_of[k] not in free}
    leaves = rets - own
    return Unknown(frozenset(rows), frozenset(rets), frozenset(calls),
                   not leaves and not calls and not any_abs and not callee_xfer,
                   frozenset(bsync),
                   frozenset(abs_returns), frozenset(unproven))


#: the spellings of an LEPC's literal a caller may declare to proven_syscalls: nvdisasm's absolute
#: pc, or the displacement from the LEPC's own pc that our decoder writes and absolute_targets keeps
#: (KernelBox's scheduler texts)
LEPC_SPELLINGS = ("absolute", "displacement")
_SYSCALL_RE = re.compile(r"^CALL\.ABS\.NOINC\s+R(\d+)$")
_LEPC_R20_RE = re.compile(r"^LEPC\s+R20,\s*(0x[0-9a-fA-F]+)$")
#: the load of a 64-bit address from a constant bank 4 slot, where ptxas puts a system call's
#: relocated address
_LDC_SLOT_RE = re.compile(r"^LDC\.64\s+R(\d+),\s*c\[0x4\]\[[^\]]+\]$")


def join_rows(texts, addrs, metas, lepc=None):
    """The program's branch targets and join points: every row that control enters from a row
    other than the one before it. They are each branch's, BSYNC's and collective edge's target, a
    proven jump table's targets, a relative call's call target and every CALL's next row, the
    return address where its callee's return arrives. None when a transfer may enter a row no edge
    names: an unresolved branch or BSYNC, a jump table without proven targets, a RET that may
    return where no CALL returns, a relative call whose call target is no row, or a CALL.ABS* or an
    LEPC that is not one of ptxas's system-call pairs (:func:`proven_syscalls`) in the spelling
    ``lepc`` declares. With no spelling (``lepc`` None) no call is proven, so it gives None for a
    function with a CALL.ABS*, LEPC or ULEPC row and the join points of a function with none; an
    unknown spelling raises (:func:`check_lepc`, CFG.md)."""
    return _syscall_joins(texts, addrs, metas, lepc)[1]


def proven_syscalls(texts, addrs, metas=None, lepc=None):
    """``{CALL row: LEPC row}`` when every CALL.ABS* and every LEPC or ULEPC row of the function is
    one pair of ptxas's system-call shape (a printf's vprintf call), else None. A pair is:

    - row c, an unguarded ``CALL.ABS.NOINC Rn`` with n even;
    - row c-1, 16 bytes before it, an unguarded ``LEPC R20, lit`` whose literal names row c+1 in
      the spelling ``lepc`` declares (``LEPC_SPELLINGS``): lit is row c+1's pc when absolute, and
      row c-1's pc plus lit is when a displacement;
    - and, as the last write to Rn or Rn+1 in the call's own block, one unguarded ``LDC.64 Rn,
      c[0x4][...]``, the load of a bank-4 slot, with no branch target or join point
      (:func:`join_rows`) and no BPT on a row after it through the call. A call target in R20
      fails here, since the LEPC writes R20 last.

    Every lane that enters such a call loaded the call target from a bank-4 slot and ran the LEPC
    just before the call, so its return address is row c+1. Its call target is no row of this
    function, because ptxas calls through a bank-4 slot only for a system call: a function pointer
    goes through c[0x2] with CALL.REL.NOINC, and an -rdc build loads R20 and R21 with MOV and no
    LEPC. With no spelling (``lepc`` None) it proves no call, so it gives None as well, except in a
    function with no CALL.ABS*, LEPC or ULEPC row, which has no call to prove and gives {}
    (CFG.md). An unknown spelling raises (:func:`check_lepc`)."""
    return _syscall_joins(texts, addrs, metas, lepc)[0]


def _syscall_part(text):
    """"LEPC" for an LEPC or ULEPC row, "CALL" for a CALL.ABS* row (the two parts of a system call's
    shape), else None."""
    op = opcode_tok(text)
    if op.split(".", 1)[0] in ("LEPC", "ULEPC"):
        return "LEPC"
    return "CALL" if op.startswith("CALL") and ".ABS" in op else None


def _syscall_joins(texts, addrs, metas, lepc, shape_only=False):
    """(:func:`proven_syscalls`, :func:`join_rows`, ``{CALL row: the LDC.64 row that loads its
    call target}``) from one walk of the call graph; the third is None when the first is.
    ``shape_only``: prove the shape alone, with no spelling and whatever row the LEPC's literal
    names (control_flow_change compares that literal as the row it names, in each spelling)."""
    check_lepc(lepc)
    ctx = [t.split(";", 1)[0].strip() for t in texts]
    pairs, lepcs, regs = {}, set(), {}
    for c, t in enumerate(ctx):
        part = _syscall_part(t)
        if part == "LEPC":
            lepcs.add(c)
            continue
        if part != "CALL":
            continue
        if lepc is None and not shape_only:
            # no spelling proves no call
            return None, None, None
        m = _SYSCALL_RE.match(t)
        if m is None or int(m.group(1)) % 2 or not 0 < c < len(ctx) - 1 or \
                addrs[c] - addrs[c - 1] != 16:
            return None, None, None
        ml = _LEPC_R20_RE.match(ctx[c - 1])
        if ml is None:
            return None, None, None
        lit = int(ml.group(1), 16)
        if not shape_only and (lit if lepc == "absolute" else addrs[c - 1] + lit) != addrs[c + 1]:
            return None, None, None
        pairs[c], regs[c] = c - 1, int(m.group(1))
    if lepcs != set(pairs.values()):
        return None, None, None
    metas = metas_for(ctx) if metas is None else metas
    joins, g = _join_rows(ctx, addrs, metas)
    if not pairs:
        return {}, joins, {}
    if joins is None:
        return None, None, None
    callees = {}
    for c, n in regs.items():
        # the call target's register pair, as the call's own block last writes it
        pair = {"R%d" % n, "R%d" % (n + 1)}
        w = next((q for q in range(c - 1, g.blocks[g.block_of[c]][0] - 1, -1)
                  if pair & set(map(str, metas[q][1]))), None)
        m = None if w is None else _LDC_SLOT_RE.match(ctx[w])
        if m is None or int(m.group(1)) != n or any(
                q in joins or opcode_tok(ctx[q]).startswith("BPT") for q in range(w + 1, c + 1)):
            return None, None, None
        callees[c] = w
    return pairs, joins, callees


def _join_rows(ctx, addrs, metas):
    """(the join points of texts already cut at their ``;``, the CFG they come from), or (None,
    the CFG) when a transfer other than an absolute call may enter a row no edge names. An absolute
    call's call target and return address are :func:`_syscall_joins`' question."""
    roots = ["NOP" if dead_transfer(m[3], t) else m[3] for m, t in zip(metas, ctx)]
    a2i = {a: k for k, a in enumerate(addrs)}
    proven = proven_landings(ctx, roots, a2i)
    g = build_cfg(ctx, addrs, metas, landings=proven)
    unk = unknown_transfers(ctx, addrs, metas, cfg=g, landings=proven)
    if unk.rows - set(proven) or unk.rets or unk.calls:
        return None, g
    out = {g.blocks[v][0] for b, (_s, e) in enumerate(g.blocks)
           for v, _kind in g.raw_succ[b] if g.blocks[v][0] != e}
    out.update(t for k, ts in proven.items() for t in ts if t != k + 1)
    for k, root in enumerate(roots):
        if root == "CALL":
            out.add(k + 1)
            t = call_target(ctx[k], a2i.get)
            if t is not None:
                out.add(t)
    return frozenset(out), g


def build_cfg(texts, addrs, metas, stats=None, fragment=False, landings=None):
    """Build the CFG for one kernel (conventions: CFG.md).

    ``addrs`` are the real byte offsets (branch targets resolve against them);
    ``metas`` classify_cached tuples; ``stats`` an optional Counter;
    ``fragment``: the rows are part of a function, never inferred;
    ``landings``: proven jump-table landings for the BSYNC pairing."""
    st = stats if stats is not None else collections.Counter()
    n = len(texts)
    if n == 0:
        return CFG([], {}, {}, set(), [], set(), [], frozenset(), {},
                   (), st, 0)

    # --- leaders + branch targets (audit_cross_edges.py 173-204) ---
    a2i = {a: i for i, a in enumerate(addrs)}
    # a meta may name a control root for a row that never transfers: the
    # text decides
    roots = ["NOP" if dead_transfer(m[3], t) else m[3] for m, t in zip(metas, texts)]
    leaders = {0}
    tgt = [None] * n
    for i, t in enumerate(texts):
        r = roots[i]
        if ends_block(r) or r == "BSSY":
            if r != "BSSY" and i + 1 < n:
                leaders.add(i + 1)
            for hx in HEXRE.findall(t):
                j = a2i.get(int(hx, 16))
                if j is not None:
                    leaders.add(j)
            if r in ("BRA", "JMP"):
                tgt[i] = _direct_target(t, a2i)
    label, own = collective_regions(roots, texts, a2i.get)
    leaders.update(w for wl in own.values() if wl is not None
                   for w in wl[0::2])
    # BSYNC idx -> (resume target idxs, unresolved); every target is a leader
    resume, trap, _own = _resume(texts, roots, a2i, tgt, fragment=fragment,
                                 landings=landings)
    # a trap ptxas's layout proves never returns ends its path (CFG.md "Traps")
    leaders.update(i + 1 for i in trap if i + 1 < n)
    # a CALL whose callee never returns ends its path too (CFG.md "Traps"); a CALL ends
    # its block already, so it adds no leader
    proof = ReturnProof(roots, texts, a2i.get) if "CALL" in roots else None

    # --- blocks (audit_cross_edges.py 206-211) ---
    starts = sorted(leaders)
    ends = starts[1:] + [n]
    block_of = [0] * n
    for b, (s, e) in enumerate(zip(starts, ends)):
        for i in range(s, e):
            block_of[i] = b

    # --- terminator edges (audit_cross_edges.py 213-254) ---
    edges = []
    for b, (s, e) in enumerate(zip(starts, ends)):
        i = e - 1
        r = roots[i]
        out = []

        def ft(cls="ft"):
            if b + 1 < len(starts):
                out.append((b + 1, cls))

        if i in trap:
            st["term_trap"] += 1       # ends the launch: no successor
        elif not ends_block(r):
            ft()                       # block ended by a leader, no term
        elif r in ("BRA", "JMP"):
            if not may_take(texts[i]):
                pass                   # @!PT BRA / BRA.U !UPT: never taken
            elif tgt[i] is not None:
                out.append((block_of[tgt[i]], "br"))
            elif BRANCH_TGT_RE.search(texts[i]):
                st["bra_unresolved"] += 1    # a literal that names no row
            else:
                st["term_indirect"] += 1  # a register / c[] target
            if may_fall_through(texts[i], r):  # BRA.CONV
                ft("brft")  # not-taken path of a cond branch
        elif indirect(r):
            st["term_indirect"] += 1
            # a guard, a predicate operand, .DIV (taken only when converged) or
            # .CONV keeps the not-taken path, as on a BRA
            if may_fall_through(texts[i], r):
                ft("brft")
        elif r in ("EXIT", "RET", "KILL"):
            if may_fall_through(texts[i], r):
                ft()
        elif r == "BREAK":
            ft()                       # no control transfer (see above)
        elif r == "BSYNC":
            ft("bsync")
            ts, unresolved = resume[i]
            for j in ts:
                out.append((block_of[j], "bsync"))
            if unresolved:
                st["bssy_unresolved"] += 1   # a resume edge dropped
        elif r == "WARPSYNC":
            ft("sync")
            if i in label:             # WARPSYNC.COLLECTIVE Rm, <label>
                if label[i] is not None:
                    out.append((block_of[label[i]], "ft"))
                else:
                    st["bra_unresolved"] += 1
        elif r == "ENDCOLLECTIVE":
            ft()
            if own[i] is not None:     # back to W, on to the label
                out.extend((block_of[j], "ft") for j in own[i])
            else:
                st["term_indirect"] += 1
        elif r == "CALL":
            if proof is not None and proof.call_never_returns(i):
                st["term_noreturn_call"] += 1    # nothing comes back below it
            else:
                ft("call")
        else:  # BSSY never terminates; remaining boundary roots fall thru
            ft()
        edges.append(sorted(set(out)))

    # --- post-processing: rpo, back edges, succ/pred dicts (new) ---
    nb = len(starts)
    for es in edges:  # edge-kind stats over the raw edges,
        for _, cls in es:  # before the 'back' relabel
            st["edge_" + cls] += 1
    raw_succ, rpo, entries, succ, pred, back = rederive(nb, edges)
    loop_headers = {v for _u, v in back}

    return CFG(list(zip(starts, ends)), succ, pred, set(starts), rpo,
               loop_headers, block_of, back, raw_succ, entries, st, n)


def _rpo_multi(nb, edges, roots=None):
    """(rpo, roots) by iterative DFS from ``seeds`` (default [0]), then every
    unvisited block ascending; sorted edges keep it deterministic."""
    seen = [False] * nb
    order = []
    used_roots = []
    seeds = list(roots) if roots else ([0] if nb else [])
    for root in seeds + list(range(nb)):
        if root >= nb or seen[root]:
            continue
        used_roots.append(root)
        seen[root] = True
        post = []
        stack = [(root, 0)]
        while stack:
            b, ei = stack[-1]
            outs = edges[b]
            if ei < len(outs):
                stack[-1] = (b, ei + 1)
                v = outs[ei][0] if isinstance(outs[ei], tuple) else outs[ei]
                if not seen[v]:
                    seen[v] = True
                    stack.append((v, 0))
            else:
                stack.pop()
                post.append(b)
        order.extend(reversed(post))
    return order, used_roots



def dominators(cfg):
    """Immediate dominators {block: idom or None} (Cooper-Harvey-Kennedy over
    RPO with a virtual super-root): entry roots, and blocks joinable from two
    components, get None."""
    return _chk(cfg.rpo, lambda b: [p for p, _k in cfg.pred[b]],
                cfg.entries)


def postdominators(cfg):
    """Immediate postdominators, rooted at the exit blocks. An unresolved
    branch counts as an exit, which certifies nothing (fail closed); blocks
    reaching no exit get None."""
    nb = len(cfg.blocks)
    redges = [sorted({p for p, _k in cfg.pred[b]}) for b in range(nb)]
    exits = [b for b in range(nb) if not cfg.raw_succ[b]]
    order, roots = _rpo_multi(nb, redges, roots=exits)
    return _chk(order, lambda b: [s for s, _k in cfg.succ[b]], roots)


def _chk(order, preds_of, roots):
    pos = {b: i for i, b in enumerate(order)}
    pos[_VIRT] = -1
    idom = {_VIRT: _VIRT}
    rootset = set(roots)
    for r in rootset:
        idom[r] = _VIRT
    # the neighbor lists do not change across passes
    preds = {b: preds_of(b) for b in order}
    passes = 0
    changed = True
    while changed:
        passes += 1
        if passes > 2 * len(order) + 16:  # CHK terminates; fail closed anyway
            raise RuntimeError("dominators: no fixpoint")
        changed = False
        for b in order:
            if b in rootset:
                continue
            new = None
            for p in preds[b]:
                if p not in idom:
                    continue
                new = p if new is None else _intersect(idom, pos, new, p)
            if new is not None and idom.get(b) != new:
                idom[b] = new
                changed = True
    return {b: (None if idom[b] == _VIRT else idom[b])
            for b in order if b in idom}


def _intersect(idom, pos, a, b):
    while a != b:
        while pos[a] > pos[b]:
            a = idom[a]
        while pos[b] > pos[a]:
            b = idom[b]
    return a


def dominates(idoms, a, b):
    """True iff block a (post)dominates b under an idom map; reflexive."""
    x = b
    steps = 0
    while x is not None:
        if x == a:
            return True
        x = idoms.get(x)
        steps += 1
        if steps > len(idoms) + 1:
            raise RuntimeError("idom chain cycle")
    return False



def loop_blocks(cfg, header):
    """Natural-loop body of ``header``: over every back edge t -> header,
    {header, t} plus what reaches t backward without passing the header.
    Raises ValueError for a non-header."""
    if header not in cfg.loop_headers:
        raise ValueError("block %r is not a loop header" % (header,))
    body = {header}
    stack = [u for (u, v) in cfg.back_edges if v == header]
    while stack:
        b = stack.pop()
        if b in body:
            continue
        body.add(b)
        stack.extend(p for p, _k in cfg.pred[b])
    return frozenset(body)



def run_dataflow(cfg, transfer, join, init, direction="forward",
                 max_passes=None):
    """Iterative dataflow; returns (in_map, out_map), the values at block entry
    and exit.

    ``transfer(block, value)`` maps entry to exit (backward: exit to entry).
    ``join(incoming)`` gets a non-empty ordered list of (src_block, edge_kind,
    value), 'back' included, plus (None, 'entry'|'exit', init) at boundary
    roots; a block with no incoming values gets ``init``. Full passes in RPO
    (reversed for backward) until == says nothing changed; a non-monotone
    lattice hits max_passes (default 2*len(blocks)+8) and raises RuntimeError.
    """
    nb = len(cfg.blocks)
    if nb == 0:
        return {}, {}
    if direction == "forward":
        order = list(cfg.rpo)
        edges_in = cfg.pred
        boundary = set(cfg.entries)
        bkind = "entry"
    elif direction == "backward":
        order = list(reversed(cfg.rpo))
        edges_in = {b: sorted({(s, k) for s, k in cfg.succ[b]})
                    for b in range(nb)}
        boundary = {b for b in range(nb) if not cfg.raw_succ[b]}
        if not boundary:  # no exit at all (degenerate):
            boundary = {order[0]}  # seed the first processed block
        bkind = "exit"
    else:
        raise ValueError("direction must be 'forward' or 'backward'")

    side = {}  # joined side: forward = in, backward = out
    res = {}  # transfer side: forward = out, backward = in
    cap = max_passes if max_passes is not None else 2 * nb + 8
    for _ in range(cap):
        changed = False
        for b in order:
            incoming = [(p, k, res[p]) for p, k in edges_in[b] if p in res]
            if b in boundary:
                incoming.append((None, bkind, init))
            v = join(incoming) if incoming else init
            r = transfer(b, v)
            if (side.get(b, _MISSING) != v
                    or res.get(b, _MISSING) != r):
                changed = True
            side[b] = v
            res[b] = r
        if not changed:
            break
    else:
        raise RuntimeError(
            "run_dataflow: no fixpoint after %d passes "
            "(non-monotone transfer/join?)" % cap)
    if direction == "forward":
        return side, res
    return res, side
