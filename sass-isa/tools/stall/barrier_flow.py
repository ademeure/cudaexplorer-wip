"""Control flow for the barrier walks: BSSY / BSYNC pairs, collective regions,
transfers, call targets, the S6 / S10 scans' row paths, predicate writes, and the cfg
blocks."""

import bisect
import collections
import contextlib
import contextvars
import functools
import os
import re
import sys

import sass_rw
from analyze_deps import BRANCH_TGT_RE
from predict_stall import ARCH_ALIAS
from rsi_core.sass_text import may_fall_through, may_skip, never_runs as guard_never_runs
from rsi_core import serve_mode
from barrier_rules import (FOLLOW_CAP, guard_of, opcode_tok, _STRAIGHT, SYNCS_ROOTS, syncs_tok,
                           WALK_BREAKS)

# BSSY/BSYNC/BREAK pairing, shared with sass_sched.cfg
BSSY_RE = re.compile(r"BSSY(?:\.\w+)*\s+B(\d+)\s*,\s*0x([0-9a-fA-F]+)")
BREG_RE = re.compile(r"\bB(\d+)\b")
# BMOV dst, src: `Bn, Rs` loads Bn, `.CLEAR Rd, Bn` reads and clears it
_BMOV_RE = re.compile(r"\bBMOV((?:\.\w+)*)\s+(\w+)\s*,\s*(\w+)")
_BREG_TOK = re.compile(r"B(\d+)")

# One engine call pairs the same texts many times: every verify_barriers call builds the CFG
# twice and pairs three times, so one Llama-1B megakernel fill ran _pairs 57 times on 3
# inputs. Inside ``memo_scope``, which each engine call opens (sass_sched/posture.py), _pairs
# and collective_regions keep their answers, keyed by the content of every argument, the
# active classifier (sass_rw.rw_generation) and the objects this module's names the walks
# read are bound to. Outside a scope nothing is kept, so a rule patched between two calls is
# always read. Limit: inside one engine call, a change in place (a table's entry, a mock's
# return value) or a patch on another module's internals (barrier_rules, say) is not seen, as
# analyze_deps' classify memo does not see one.
#
# A caller may open the scope wider than one engine call: kerneltools opens it around each
# kernel of an apply (sass_sched.share_scope), so the fill, the waiver and the final gates share
# the whole scans and the control analyses kept here (``kept``: barrier_scan.verify_barriers,
# scan_transfers, and sass_sched.cfg's bsync_resume, noreturn_traps and unknown_transfers), the
# floor answers verify_kernel's walks ask (verify_schedule._scope_floors, ``scoped_memo``), the
# stall pass's RAW edge latencies outside hardware mode (kernel_floors._edge_memo, a
# ``scoped_memo`` too) and hazard_surface's whole-kernel verify_kernel records
# (sass_sched.surface._verify_records). A kept key holds every argument and everything those
# read that can change during an apply (``_reads``, the scan's own key): the classifier, the
# landings and traps, the environment, the dependency catalog in force, the predictor policy's
# flags and the timing law's branch bounds, and for an answer that asks the floors, the floor
# chain and its maps' revisions (verify_schedule.floor_key, which keeps nothing while a
# recording of the floor queries is open), or for an edge latency the stall tables by the very
# object (kernel_floors._edge_key: only Tables.__init__ writes their plain maps).
# The solver's code and module tables are taken as fixed for the apply, as its process-wide
# caches (analyze_deps' classify memo, silicon_rules' tables, the walk caches) take them, so a
# test patches them before the apply, never inside one. Keying every binding of the solver's
# modules instead cost 1-2 ms per engine call and missed every repeated scan of a first apply,
# whose lazy imports and first-use caches move those bindings between the fill and the waiver.
# SASS_SCHED_SHARE_CHECK=1 computes every hit again and fails loudly when the kept answer
# differs, which proves a key complete rather than only the outputs equal.
MEMO = contextvars.ContextVar("barrier_flow_memo", default=None)
_MEMO_MAX = 64                     # entries per scope; past it the oldest goes
_WALK_NAMES = ()                   # the names the walks read here (_walk_names, at import)
_GET = type({}.get)


class _Unkeyed(Exception):
    """An argument whose content cannot be read without changing the call."""


class KeptAnswerDiffers(BaseException):
    """SASS_SCHED_SHARE_CHECK=1 found a kept answer that a fresh call does not give: the key
    misses something the call reads. A BaseException, so no fail-closed ``except Exception``
    on the way up turns it into a quiet refusal."""


class _Snap:
    """A key part equal only to the very same objects, which it holds, so their ids stay
    theirs."""
    __slots__ = ("objs", "h")

    def __init__(self, objs):
        self.objs = tuple(objs)
        self.h = hash(tuple(map(id, self.objs)))

    def __eq__(self, other):
        return (type(other) is _Snap and len(other.objs) == len(self.objs)
                and all(a is b for a, b in zip(self.objs, other.objs)))

    def __hash__(self):
        return self.h


def _reads():
    """What a kept analysis reads beyond its arguments that can change during an apply, read
    on every call: the environment (the native walks' knobs and libraries,
    SASS_WAR_ELISION_CANDIDATES, ...), the dependency catalog in force (``load_pipes`` rebinds
    these on its owner), and the flags of the predictor policy in force."""
    import analyze_deps
    import predict_stall
    deps = analyze_deps._resource_state()
    policy = predict_stall._call_state()
    flags = (tuple((k, v) for k, v in vars(policy).items()
                   if k not in ("REASON_LOG", "LAST_REPAIR_RESIDUAL"))
             if not isinstance(policy, type(sys)) else None)
    try:
        raw = getattr(os.environ, '_data', None)
        env = (('bytes', tuple(raw.items()))
               if type(os.environ) is os._Environ and type(raw) is dict
               else ('text', tuple(os.environ.items())))
    except (KeyError, RuntimeError):
        # another thread set or removed a variable mid-read (KernelScope's nvcc flags): an
        # environment read in pieces names nothing, so keep nothing
        raise _Unkeyed from None
    return (env,
            _Snap(getattr(deps, n, None) for n in ("_PIPES", "_PIPES_ARCH", "_PIPES_MEASURED",
                                                   "_PIPES_SOURCE")),
            flags)


def call_reads():
    """What an engine call reads that can change between the calls of a share scope, for a key kept
    past one call (sass_sched.kept_answer_key, floor_memo): _reads(), the register classifier's tables
    (sass_rw.rw_generation), the silicon rules (held, so their id stays theirs), the timing law's
    digest, NVIDIA's contract positions and the contract's switches (hardware_timing.inputs_id's
    parts) and the WAW law's switches. Raises _Unkeyed as _reads() does."""
    import hardware_timing
    import sass_rw
    import silicon_rules
    import stall_laws
    return (_reads(), sass_rw.rw_generation(), _Snap((silicon_rules.data(),)),
            stall_laws._timing_resolve().law().get("_sha"), hardware_timing.contract_inputs(),
            stall_laws.WAW_LAW_ON, repr(stall_laws.WAW_LAW_OWN_FORMS))


@contextlib.contextmanager
def memo_scope():
    """Keep the ``kept`` answers until the outermost scope ends."""
    if MEMO.get() is not None:
        yield
        return
    tok = MEMO.set({})
    try:
        yield
    finally:
        MEMO.reset(tok)


def _rows_key(row_of):
    """The content of ``row_of`` when it is a plain dict's own ``get``; None for any other
    callable, whose answers nothing here can key."""
    d = getattr(row_of, "__self__", None)
    if type(d) is dict and type(row_of) is _GET and row_of == d.get:
        return tuple(d.items())
    return None


def _seq(x):
    """``x``'s type and items when it is a container that reads the same twice; else _Unkeyed
    (a generator read here would reach the walk empty)."""
    if type(x) in (tuple, list, set, frozenset, range):
        return type(x), tuple(x)
    from analyze_deps import FrozenMetas
    if type(x) is FrozenMetas:
        return FrozenMetas, x
    raise _Unkeyed


def _walk_names():
    """The names the walks read in this module, transitively through its own functions and
    classes, read from the objects the module defined (run once, at import: a wrapper bound
    later must not hide what the walk behind it reads)."""
    g = globals()
    # the memo's own names stay out: they decide nothing a walk answers (``_rows_key`` does:
    # ``trap_helpers`` reads the pcs it gives)
    own = {"MEMO", "_MEMO_MAX", "_WALK_NAMES", "_GET", "_Unkeyed", "_memo", "_seq",
           "_walk_rules", "_walk_names"}
    seen, todo = set(), ["_pair_walk", "_collective_regions"]
    while todo:
        name = todo.pop()
        obj = g.get(name, _Unkeyed)
        if name in seen or name in own or obj is _Unkeyed:
            continue
        seen.add(name)
        if getattr(obj, "__module__", None) != __name__:
            continue
        fns = ([v for v in vars(obj).values() if hasattr(v, "__code__")]
               if isinstance(obj, type) else [obj])
        codes = [f.__code__ for f in fns if hasattr(f, "__code__")]
        while codes:
            code = codes.pop()
            todo.extend(code.co_names)
            codes.extend(c for c in code.co_consts if hasattr(c, "co_names"))
    return tuple(sorted(seen))


def _walk_rules():
    """What each of ``_WALK_NAMES`` is bound to now, a class with its methods: a patch on one,
    here or through verify_barriers (module_parts), keys apart."""
    g = globals()
    out = []
    for name in _WALK_NAMES:
        obj = g.get(name)
        out.append(obj)
        if isinstance(obj, type):
            out.extend(v for _k, v in sorted(vars(obj).items()) if callable(v))
    return tuple(out)


def _memo(key_of, compute, copy, *, validate=True):
    """``compute()`` once per ``key_of()`` inside a scope; each caller gets ``copy`` of the
    kept answer, so no caller's edit reaches another. An argument _Unkeyed or a key that
    cannot hash keeps nothing."""
    memo = MEMO.get()
    key = got = None
    if memo is not None:
        try:
            key = key_of()
            if key is not None:
                key = (sass_rw.rw_generation(), _walk_rules()) + key
                got = memo.get(key)
        except (_Unkeyed, TypeError):
            key = None
    if key is None:
        return compute()
    if got is None:
        got = compute()
        if len(memo) >= _MEMO_MAX:
            memo.pop(next(iter(memo)))
        memo[key] = got
    elif validate and os.environ.get("SASS_SCHED_SHARE_CHECK") == "1" and compute() != got:
        raise KeptAnswerDiffers("a kept %r answer differs from a fresh call's: its memo key "
                                "misses something the call reads" % (key[2],))
    return copy(got)


def kept(key_of, compute, copy):
    """``_memo`` for the whole-kernel analyses: ``key_of()`` returns a tuple led by the
    analysis' name, holding its arguments and whatever else it reads that ``_reads`` does
    not name, or None to keep nothing."""
    def key():
        k = key_of()
        return None if k is None else k + _reads()
    return _memo(key, compute, copy)


def scoped_memo(key_of):
    """A mutable memo container whose caller validates the answers it stores.

    Validation mode rechecks those answers, not the container against an empty dict.
    The container has the same resource key and lifetime as a kept analysis.
    """
    def key():
        value = key_of()
        return None if value is None else value + _reads()
    return _memo(key, dict, lambda value: value, validate=False)


def _barrier_defs(root, text, row_of):
    """The convergence barriers row ``text`` (re)arms: ``[(breg, resume row or None)]``.
    A BMOV or .CLEAR leaves a target nothing here can name; ``breg`` None is every
    register (an unparsed BSSY or BMOV, fail closed)."""
    t = text or ""
    if root == "BSSY":
        m = BSSY_RE.search(t)
        if m:
            return [(m.group(1), row_of(int(m.group(2), 16)))]
        mb = BREG_RE.search(t)
        return [(mb.group(1) if mb else None, None)]
    m = _BMOV_RE.search(t)
    if m is None:
        return [(b, None) for b in BREG_RE.findall(t)] or [(None, None)]
    mods, dst, src = m.groups()
    out = []
    md, ms = _BREG_TOK.fullmatch(dst), _BREG_TOK.fullmatch(src)
    if md:
        out.append((md.group(1), None))
    if ms and ".CLEAR" in mods:
        out.append((ms.group(1), None))
    return out


def _falls_through(root, text):
    """False for an unconditional BRA / JMP / indirect branch, EXIT, RET or KILL.  A
    guard, a predicate operand or .DIV / .CONV makes a branch conditional."""
    if root in ("BRA", "JMP", "EXIT", "RET", "KILL") or \
            root.startswith(("BRX", "JMX")):
        return may_fall_through(text, root)
    return True


def trap_rows(roots, texts):
    """The unguarded BPT.TRAP rows.  PTX ``trap`` and ``brkpt`` both assemble to one, so the
    row alone says nothing about whether control continues (sass_sched/CFG.md "Traps")."""
    return [k for k, (r, t) in enumerate(zip(roots, texts))
            if r == "BPT" and ".TRAP" in (t or "") and not may_fall_through(t or "", r)]


def is_collective(root, text):
    """WARPSYNC.COLLECTIVE Rm, L: opens a collective region, whose control no
    document states."""
    return root == "WARPSYNC" and ".COLLECTIVE" in text


def collective_regions(roots, texts, row_of):
    """The collective regions' control: ``(label, own)`` (``_collective_regions``), kept
    for the engine call (``memo_scope``)."""
    def key():
        rows = _rows_key(row_of)
        return None if rows is None else ("regions", _seq(roots), _seq(texts), rows)
    return _memo(key, lambda: _collective_regions(roots, texts, row_of),
                 lambda got: (dict(got[0]), dict(got[1])))


def _collective_regions(roots, texts, row_of):
    """The collective regions' control: ``(label, own)``.  ``label``: {WARPSYNC.COLLECTIVE
    row: its label row or None}, where it branches when the warp has not converged.
    ``own``: {ENDCOLLECTIVE row: (W1, L1, ...) or None}: it may go back to the W or on
    to the L of every region holding it whose W reaches it, as a BSYNC resumes at every
    BSSY that reaches it."""
    label, own = {}, {}
    n = len(roots)
    for k, r in enumerate(roots):
        if r == "WARPSYNC" and texts[k] and ".COLLECTIVE" in texts[k]:
            label[k] = branch_target(texts[k], row_of)
        elif r == "ENDCOLLECTIVE":
            own[k] = None
    if not own:
        return label, own
    # successors over-approximating every walk's: an unnamed target may reach any row
    succ, anyw = [], [False] * n
    for k in range(n):
        r, t = roots[k], texts[k] or ""
        nxt = [k + 1] if k + 1 < n and _falls_through(r, t) else []
        if r.startswith(("BRX", "JMX")) or r in ("BSYNC", "RET", "ENDCOLLECTIVE"):
            anyw[k] = True
        elif r in ("BRA", "JMP", "CALL") or k in label:
            j = (label[k] if k in label else call_target(t, row_of) if r == "CALL"
                 else branch_target(t, row_of))
            if j is None:
                anyw[k] = True
            else:
                nxt.append(j)
        succ.append(nxt)

    def reach(w):
        seen, stack = set(), [w]
        while stack:
            q = stack.pop()
            if q in seen:
                continue
            seen.add(q)
            if anyw[q]:
                return None             # every row
            stack.extend(succ[q])
        return seen

    reached = {w: reach(w) for w in label}
    for e in own:
        by = [w for w, rs in reached.items() if rs is None or e in rs]
        if any(label[w] is None for w in by):
            continue
        held = sorted(w for w in by if w < e < label[w])
        if held:
            own[e] = tuple(x for w in held for x in (w, label[w]))
    return label, own


def transfer_candidate(root, text):
    """A row whose control the S6 / S10 scans read from ``scan_transfers``."""
    return (root in ("BSYNC", "ENDCOLLECTIVE") or is_collective(root, text)
            or (root.startswith(("BRX", "JMX")) and root not in WALK_BREAKS))


def scan_transfers(texts, metas, addrs=None):
    """The control of the rows ``WALK_BREAKS`` does not name, read as ``sass_sched.cfg``
    draws it so the scans, the cfg walk and the generator share one model.
    Returns ``{row: sorted successor rows, or None}``; None is a landing no walk can
    see, where the scans refuse a pending token or floor. Kept for the scope (``kept``)."""
    from sass_sched import cfg as _cfg   # lazy: cfg.py imports us

    def key():
        return ("transfers", _seq(texts), _seq(metas), None if addrs is None else _seq(addrs),
                _cfg.context_key())
    return kept(key, lambda: _scan_transfers(texts, metas, addrs),
                lambda got: {k: (None if v is None else list(v)) for k, v in got.items()})


def _scan_transfers(texts, metas, addrs=None):
    n = len(texts)
    roots = [m[3] for m in metas]
    rows = [k for k in range(n) if transfer_candidate(roots[k], texts[k])]
    if not rows:
        return {}
    grid = list(addrs) if addrs else [16 * k for k in range(n)]
    a2i = {a: k for k, a in enumerate(grid)}
    from sass_sched.cfg import bsync_resume   # lazy: cfg.py imports us
    resume = (bsync_resume(texts, grid, metas)
              if any(roots[k] == "BSYNC" for k in rows) else {})
    label, own = collective_regions(roots, texts, a2i.get)
    out = {}
    for k in rows:
        r = roots[k]
        ft = (k + 1,) if k + 1 < n else ()
        if r == "BSYNC":
            ts, unresolved = resume.get(k, ((), True))
            nxt = None if unresolved else ft + tuple(ts)
        elif k in label:
            nxt = None if label[k] is None else ft + (label[k],)
        elif r == "ENDCOLLECTIVE":
            nxt = None if own.get(k) is None else ft + tuple(own[k])
        else:
            nxt = None                  # indirect: a register target
        if nxt is None:
            out[k] = None
        elif set(nxt) != set(ft) or not ft:
            out[k] = sorted(set(nxt))
    return out


class RowPaths:
    """The rows' control as the S6 / S10 scans read it, for one kernel.

    ``succ(i)``: the rows control can reach next, None when a target is unresolved (fail
    closed).  ``brk(i)``: row i may not continue straight on.  ``follow``: every path
    from a row.  A resolvable CALL enters its callee and falls through with the pre-call
    state, and a RET inside the callee ends its path; BSYNC, collective WARPSYNC /
    ENDCOLLECTIVE and JMXU transfer as ``scan_transfers`` reads them, built only when a
    walk asks at a candidate row.  A branch target is a hex literal against the real
    ``addrs``, else the 16-byte grid."""

    def __init__(self, texts, metas, addrs=None):
        n = self.n = len(texts)
        self.texts, self.metas, self.addrs = texts, metas, addrs
        self.row_of = ({a: i for i, a in enumerate(addrs)}.get if addrs
                       else (lambda a: a // 16 if 0 <= a // 16 < n else None))
        self.grid = list(addrs) if addrs else [16 * k for k in range(n)]
        self.xcand = [transfer_candidate(m[3], t) for m, t in zip(metas, texts)]

    @functools.cached_property
    def transfers(self):
        return scan_transfers(self.texts, self.metas, self.addrs)

    @functools.cached_property
    def unproven(self):
        # the callee RETs no ReturnProof carries may land anywhere
        from sass_sched.cfg import unknown_transfers   # lazy: cfg.py imports us
        return unknown_transfers(self.texts, self.grid, self.metas).unproven

    def xfer(self, i):
        return self.transfers.get(i, _STRAIGHT) if self.xcand[i] else _STRAIGHT

    @functools.cached_property
    def noreturn(self):
        # the traps build_cfg ends a path at (CFG.md "Traps"); lazy: cfg.py imports us
        from sass_sched.cfg import noreturn_traps
        return noreturn_traps(self.texts, self.grid, self.metas)

    def brk(self, i):
        return (self.metas[i][3] in WALK_BREAKS or self.xfer(i) is not _STRAIGHT
                or (self.metas[i][3] == "BPT" and i in self.noreturn))

    def succ(self, i):
        rt = self.metas[i][3]
        n = self.n
        if rt == "BPT" and i in self.noreturn:
            return []
        if rt not in WALK_BREAKS:
            x = self.xfer(i)
            if x is _STRAIGHT:
                return [i + 1] if i + 1 < n else []
            return None if x is None else list(x)
        ti = self.texts[i]
        ft = [i + 1] if i + 1 < n else []
        cond = may_fall_through(ti, rt)
        if rt in ("EXIT", "KILL"):
            return ft if cond else []
        if rt.startswith(("BRX", "JMX")) or rt == "RET":
            return None                 # BRX/BRXU/JMX (JMXU: xfer above)
        if rt == "CALL":
            # on the last row its callee's RET returns past the function: unproven
            j = call_target(ti, self.row_of)
            return None if j is None else [j] + ft
        if rt == "BREAK":
            return ft if ft else None
        # BRA / JMP: the trailing literal only (`JMP c[0x0][0x20]` names no row)
        j = branch_target(ti, self.row_of)
        return None if j is None else [j] + (ft if cond else [])

    def follow(self, i0, st0, step, skip=None):
        """Every path from row i0's successors, state st0; ``step(j, st)`` ->
        (st', stop).  None when every path resolves, else the refusal note's suffix: the
        row where the walk gave up, "" when it is i0 itself (test ``is not None``).
        FOLLOW_CAP bounds the landings, not the straight rows: counting every row refused
        a token waited 4,096 rows into a collective region."""
        texts, metas, n, succ, brk = self.texts, self.metas, self.n, self.succ, self.brk

        def nexts(i, inc):
            # Nested calls need no depth: every RET inside a callee ends its path.
            if metas[i][3] == "RET" and inc:
                if i in self.unproven:
                    return None         # it may return anywhere
                # a guarded or predicate-operand RET falls through
                return [(i + 1, inc)] if may_fall_through(texts[i], "RET") and i + 1 < n else []
            sc = succ(i)
            if sc is None:
                return None
            if metas[i][3] == "CALL":
                return [(sc[0], True)] + [(k, inc) for k in sc[1:]]
            return [(k, inc) for k in sc]

        sc = nexts(i0, False)
        if sc is None:
            return ""               # the start row itself: the note names it
        seen = set()
        heads = 0
        stack = [(j, inc, st0, True) for j, inc in sc if j != skip]
        while stack:
            j, inc, st, head = stack.pop()
            if (j, inc, st) in seen:
                continue
            heads += head
            if heads > FOLLOW_CAP or len(seen) > FOLLOW_CAP * (n + 64):
                return " (the walk's cap reached at %s %d)" % (metas[j][3], j)
            seen.add((j, inc, st))
            st, stop = step(j, st)
            if stop:
                continue
            sc = nexts(j, inc)
            if sc is None:
                return " (unresolved at %s %d)" % (metas[j][3], j)
            h = brk(j)          # a transfer's successors are landings
            stack.extend((k, kinc, st, h) for k, kinc in sc)
        return None


#: an access of the local stack at a constant offset from its pointer R1, as ptxas spills a return address
#: under register pressure (`STL [R1+0x8c], R0` above a CALL, `LDL.LU R0, [R1+0x8c]` before its RET)
_LOCAL_RE = re.compile(r"^(?P<op>STL|LDL)(?P<mods>(?:\.\w+)*)\s+(?:\[(?P<sa>[^\]]*)\]\s*,\s*(?P<sr>RZ|R\d+)"
                       r"|(?P<lr>R\d+)\s*,\s*\[(?P<la>[^\]]*)\])\s*;?\s*$")
_R1_ADDR_RE = re.compile(r"^R1(?:\+(0x[0-9a-fA-F]+|\d+))?$")


def local_access(text):
    """``(kind, offset, width, register)`` of a local-memory row: kind "st" or "ld", its byte offset
    from R1 (None when the address is anything else), the bytes it moves and the register it stores or
    loads; None for any other row.  The guard is the caller's to read.  A generic access (`ST.E`,
    `LD.E`) is none: the proofs read a stack slot that ptxas spills a return address to as touched by
    the local accesses alone, as ptxas itself does when it spills the address there, since no code it
    compiles holds a pointer to its own spill slot."""
    body = re.sub(r"^@\S+\s+", "", (text or "").split(";", 1)[0].strip())
    m = _LOCAL_RE.match(body)
    if m is None:
        # a local access spelled some other way (`.reuse` on its data, a comment) touches any offset
        lm = re.match(r"^(STL|LDL)\b", body)
        return None if lm is None else ("st" if lm.group(1) == "STL" else "ld", None, 16, None)
    width = 4                          # (a literal: the pairing memo keys every global it reads)
    for mod in m.group("mods").split(".")[1:]:
        width = {"64": 8, "128": 16, "U8": 1, "S8": 1, "U16": 2, "S16": 2}.get(mod, width)
    st = m.group("op") == "STL"
    a = _R1_ADDR_RE.match((m.group("sa") if st else m.group("la")).replace(" ", ""))
    off = (int(a.group(1), 0) if a.group(1) else 0) if a else None
    return ("st" if st else "ld", off, width, m.group("sr") if st else m.group("lr"))


def slot_name(off):
    """The carrier name of the 32-bit stack slot at R1 + ``off``."""
    return "L%#x" % off


def slot_overlaps(slot, off, width):
    """Does an access of ``width`` bytes at R1 + ``off`` (None: anywhere) touch ``slot``?"""
    s = int(slot[1:], 16)
    return off is None or (off < s + 4 and s < off + width)


def _without_slots(state, off=None, width=None, every=False):
    """``state`` less the stack slots an access at R1 + ``off`` touches (``every``: all of them)."""
    return {x: v for x, v in state.items()
            if not (x.startswith("L") and (every or slot_overlaps(x, off, width)))}


class ReturnProof:
    """Does a callee's RET return below the CALLs of that callee?  The walks assume so,
    which holds only when every CALL sets the RET's register to its successor's address
    and every path from the callee's entry carries it to the RET, entering only through
    a CALL.  ``proven(f, i, callers)``: callee entry row, RET row, CALL rows.  The callee
    is the rows its entry reaches (``_region``), which ptxas need not lay out as one range:
    its cold blocks (a TRYWAIT retry, the out-of-line form of a vote it cannot prove
    converged) may sit after the RET and branch back.  The address may ride a stack slot:
    under register pressure each call site spills it (`STL [R1+off], Rn`) and the callee
    loads it back before the RET.  A slot is ptxas's own spill, which no user pointer
    names, so only local accesses through R1 are read as touching it.  ``jumps`` (row ->
    the rows it may land on: jump tables, taken branches) and ``anywhere`` (the rows that may
    land on any row) are the pairing walk's, so a landing that no branch text names counts as
    another way into the callee, and a jump table in the callee lands on its rows in ``jumps``
    alone.  ``noreturn`` (the traps the caller's walk ends) end a path in the proof and in
    what a CALL writes, as in that walk, but not in ``may_return``.  A CALL whose callee never
    returns (``call_never_returns``) ends its path, in the proof and in what a CALL writes."""

    def __init__(self, roots, texts, row_of, jumps=None, anywhere=(), noreturn=(), own_syncs=None):
        self.roots, self.texts, self.row_of = roots, [t or "" for t in texts], row_of
        self.jumps = {k: tuple(ts) for k, ts in (jumps or {}).items()}
        self.anywhere = frozenset(anywhere)
        self.noreturn = frozenset(noreturn)
        # the callee entries whose BSYNCs may be read as resuming at their own labels though their
        # registers are named outside them (_syncs_its_own), which the pairing checks; None: none
        self.own_syncs = None if own_syncs is None else frozenset(own_syncs)
        self.used_own = {}                  # entry -> its rows, for each callee read so
        self._ready = False
        self._memo, self._cw, self._regions, self._never = {}, {}, {}, {}
        self._own_bregs, self._entered, self._syncs = {}, {}, {}

    def _prepare(self):
        from analyze_deps import classify_cached
        roots, texts, row_of = self.roots, self.texts, self.row_of
        n = len(roots)
        self.writes = []
        for t in texts:
            try:
                self.writes.append(set(classify_cached(t, allow_guess=True)[1] or ()))
            except Exception:                   # a row no rule reads:
                self.writes.append(None)        # it may write anything
        tgt_of = {}
        for k, r in enumerate(roots):
            t = texts[k]
            if r in ("BRA", "JMP") or is_collective(r, t):  # (== collective_regions)
                j = branch_target(t, row_of)
            elif r == "CALL":
                j = call_target(t, row_of)
            elif r == "BSSY":
                # a negative literal names no row
                m = BSSY_RE.search(t)
                j = row_of(int(m.group(2), 16)) if m else None
            else:
                j = None
            if j is not None:
                tgt_of[k] = j
        self.tgt_of = tgt_of
        self.calls_into = collections.Counter(g for k, g in tgt_of.items() if roots[k] == "CALL")
        self.cond = [may_fall_through(t, r) for t, r in zip(texts, roots)]
        self.coll = [is_collective(r, t) for r, t in zip(roots, texts)]
        # (row, target) of each BSSY and each collective row, for a callee's own edges
        self.bssy_tgts = [(p, g) for p, g in tgt_of.items() if roots[p] == "BSSY"]
        self.coll_rows = [p for p in range(n) if self.coll[p]]
        self.coll_tgts = [(p, g) for p, g in tgt_of.items() if self.coll[p]]
        # the B-registers each barrier row names (None: it names none, so it may be any)
        self.bregs = {k: frozenset(BREG_RE.findall(texts[k])) or None for k in range(n)
                      if roots[k] in ("BSSY", "BSYNC", "BREAK", "BMOV")}
        # a CALL through a register may enter any row (as the pairing walk reads it)
        self.anywhere = self.anywhere | {k for k, r in enumerate(roots) if r == "CALL"
                                         and k not in tgt_of and ".ABS" not in opcode_tok(texts[k])}
        # a jump table's landing starts a run too: the bake above a CALL must be on every path to it
        self.starts = set(tgt_of.values()) | {0} | {g for gs in self.jumps.values() for g in gs}
        self.starts.update(k + 1 for k in range(n - 1)
                           if not _falls_through(roots[k], texts[k]))
        self._ready = True

    def _bake(self, c):
        """``(register, row)`` of the `MOV Rn, <the row after c>` in the straight run above
        the CALL at row ``c`` that nothing writes Rn after, or None."""
        texts, n = self.texts, len(self.roots)
        if c + 1 >= n or c in self.starts:
            return None
        later, q = set(), c - 1
        while q >= 0 and q not in self.tgt_of and self.roots[q] != "CALL" \
                and _falls_through(self.roots[q], texts[q]):
            m = _MOVLIT_RE.match(texts[q])
            if m and self.row_of(int(m.group(2), 16)) == c + 1 \
                    and m.group(1) not in later:
                return m.group(1), q
            w = self.writes[q]
            if w is None:
                return None
            later |= w
            if q in self.starts:
                return None
            q -= 1
        return None

    def _carriers(self, c):
        """What holds the return address when the CALL at row ``c`` calls: its bake's
        register, and each stack slot it is spilled to and nothing overwrites after."""
        got = self._bake(c)
        if got is None:
            return set()
        reg, row = got
        held = {reg: "RA"}
        for q in range(row + 1, c):
            t, w = self.texts[q], self.writes[q]
            if w is None:
                return set()
            acc = local_access(t)
            if acc is not None and acc[0] == "st":
                _k, off, width, r = acc
                held = _without_slots(held, off, width)
                if not guard_of(t) and off is not None and width == 4 and r in held:
                    held[slot_name(off)] = "RA"
            if "R1" in w:
                held = _without_slots(held, every=True)
        return set(held)

    def _succ(self, q, f, i):
        """Successor rows of q inside the callee rows [f, i], or None when a path leaves."""
        roots = self.roots
        r = roots[q]
        if r in ("RET", "EXIT") and not self.cond[q]:
            return []
        if r in ("RET", "EXIT"):            # a guarded one falls through
            out = [q + 1]
        elif r in ("BREAK", "BSYNC"):
            out = [q + 1] + [g for p, g in self.tgt_of.items()
                             if roots[p] == "BSSY" and f <= g <= i]
        elif r == "ENDCOLLECTIVE":
            out = [q + 1] + [p for p in range(f, i + 1) if self.coll[p]] + \
                [g for p, g in self.tgt_of.items() if self.coll[p] and f <= g <= i]
        elif r.startswith(("BRX", "JMX")) and self.jumps.get(q):
            # a jump table whose landings the caller proved (the compiler's own list, ``jumps``)
            # lands on them alone, as the pairing walk and sass_sched.retaddr read it
            out = list(self.jumps[q]) + ([q + 1] if self.cond[q] else [])
        elif r.startswith(("BRX", "JMX")) or (
                r in ("BRA", "JMP") and q not in self.tgt_of):
            return None
        elif q in self.tgt_of and r not in ("BSSY", "CALL"):
            # a BSSY only arms; a CALL returns below itself
            ft = self.cond[q] or self.coll[q]      # (may_fall_through)
            out = [self.tgt_of[q]] + ([q + 1] if ft else [])
        else:
            out = [q + 1]
        return out if all(f <= x <= i for x in out) else None

    def _region_succ(self, q, region, ended=False):
        """Successor rows of q in a callee whose rows found so far are ``region``, or None
        when a path leaves for a row no walk names.  A BSYNC or BREAK resumes at the targets
        of the region's BSSYs, and an ENDCOLLECTIVE goes back to the region's collective
        rows or on to their labels (as _succ does within a range).  With ``ended`` a trap
        in ``noreturn`` ends its path."""
        r = self.roots[q]
        if ended and q in self.noreturn:
            return []
        if r in ("BREAK", "BSYNC"):
            return [q + 1] + [g for p, g in self.bssy_tgts if p in region]
        if r == "ENDCOLLECTIVE":
            return [q + 1] + [p for p in self.coll_rows if p in region] + \
                [g for p, g in self.coll_tgts if p in region]
        return self._succ(q, 0, len(self.roots) - 1)

    def _region(self, f, ended=False):
        """The rows a path from the callee entry ``f`` reaches until it returns, or None when
        a path leaves for a row no walk names.  A CALL in it returns below itself.  With
        ``ended`` a trap in ``noreturn`` ends its path."""
        key = (f, ended and bool(self.noreturn))
        if key in self._regions:
            return self._regions[key]
        n = len(self.roots)
        region, work = set(), [f]
        while work:
            while work:
                q = work.pop()
                if q in region:
                    continue
                nx = self._region_succ(q, region, ended) if 0 <= q < n else None
                if nx is None:
                    self._regions[key] = None
                    return None
                region.add(q)
                work.extend(nx)
            # a BSSY found later adds a resume target to a BSYNC found earlier
            work = [x for q in region for x in self._region_succ(q, region, ended)
                    if x not in region]
        self._regions[key] = frozenset(region)
        return self._regions[key]

    def region(self, f):
        """The rows of the callee entered at row ``f`` (``_region``), or None when a path leaves
        for a row no walk names."""
        if not self._ready:
            self._prepare()
        return self._region(f)

    def may_return(self, f):
        """Whether the callee entered at row ``f`` may return: its region holds a RET or another
        row that may leave it (``_LEAVING_ROOTS``).  A CALL of any form counts as leaving,
        because the region steps past it to the row below and never walks its callee, which may
        return through this callee's return address or sync its caller's barrier.
        A BSYNC, BREAK or ENDCOLLECTIVE counts as leaving, because the region
        follows it only to labels armed inside the callee, and it may resume at one its caller
        armed.  None when its region is unknown, and when its region
        holds a collective or a BSSY whose label names no row: the region reads such a row as
        falling through, though its label may lead anywhere.
        None too when it holds a jump table, which may land on a row of the caller.
        The rows are read as they lie: a trap in ``noreturn`` falls through here, since the
        Rust twin's ``may_never_return`` must name every CALL this one does."""
        region = self.region(f)
        if region is None:
            return None
        # a BRA or JMP whose target names no row leaves the region unknown already, and a
        # jump table may land on a row of the caller, below its CALL
        if any((self.coll[q] or self.roots[q] == "BSSY") and q not in self.tgt_of
               or self.roots[q].startswith(("BRX", "JMX")) for q in region):
            return None
        return any(self.roots[q].startswith(_LEAVING_ROOTS) for q in region)

    def call_never_returns(self, c):
        """Is row ``c`` a CALL whose callee never returns, so that nothing comes back below
        it?  The CALL must run on every path that reaches it (no guard but @PT, no
        predicate operand) and name its target, another CALL must enter the same callee, and
        the callee's region must hold no row that may leave it (``may_return``)."""
        if c not in self._never:
            if not self._ready:
                self._prepare()
            t, g = self.texts[c], self.tgt_of.get(c)
            self._never[c] = (self.roots[c] == "CALL" and g is not None and not may_skip(t)
                              and guard_of(t).replace(" ", "") in ("", "@PT")
                              and self.calls_into[g] >= 2 and self.may_return(g) is False)
        return self._never[c]

    def _call_writes(self, c):
        """The registers a CALL at row ``c`` may write before it returns, or None when
        that cannot be named.  Each callee it enters is walked by its own region's edges
        (``_region_succ``), as the proof walks a callee: a BSYNC or BREAK resumes at its
        callee's BSSY labels, not at every label of the function (a division helper's own
        BSSY / BSYNC pair in an attention kernel sent the walk across all 6,480 rows,
        so every register read as written).  That reading holds only for
        a callee that keeps its barriers to itself (``_keeps_its_barriers``), or whose every
        BSYNC resumes at a label of its own though its registers are named outside it
        (``_syncs_its_own``), and that nothing but CALLs of its entry enter
        (``_entered_by_calls``), as the proof asks of the callee it proves: a path that leaves it
        comes back to its RET only through another CALL.
        Otherwise every BSYNC resumes at every label of the function, as before.  A trap in
        ``noreturn`` ends its path."""
        if not self._ready:
            self._prepare()
        g = self.tgt_of.get(c)
        if g is None:
            return None
        if g not in self._cw:
            got = self._walk_writes(g, by_region=True)
            self._cw[g] = got if got is not None else self._walk_writes(g, by_region=False)
        return self._cw[g]

    def _keeps_its_barriers(self, region):
        """Does a BSYNC in the callee rows ``region`` resume only at their own labels, and
        does no BSYNC outside resume at one?  So it is when the B-registers its barrier rows
        name appear in no barrier row outside it, since a BSYNC resumes at the last arming of
        its register by any thread of the warp, and when it holds no collective row,
        whose ENDCOLLECTIVE may close a collective its caller opened (a caller's re-arm of
        the register, and its collective's label, each took the walk out of the callee and
        back)."""
        if region not in self._own_bregs:
            inside, known = set(), True
            for k in region:
                b = self.bregs.get(k, frozenset())
                if b is None:
                    known = False
                    break
                inside |= b
            self._own_bregs[region] = (
                known and not any(self.coll[k] or self.roots[k] == "ENDCOLLECTIVE" for k in region)
                and not any(k not in region and (b is None or b & inside)
                            for k, b in self.bregs.items()))
        return self._own_bregs[region]

    def _syncs_its_own(self, f, region):
        """Does each BSYNC in the callee rows ``region`` (entry ``f``) resume only at labels those
        rows arm, though barrier rows outside them name its register too?  Asked only of a callee
        the caller lets it ask (``own_syncs``), because half of the answer is the pairing's
        (``_pair_walk``).  Under its model (a BSYNC resumes at the last arming of its register
        by any thread of the warp) the rows close their barriers when, for each register they name:

        1. every path from the entry runs a BSSY of it in the rows before each BSYNC of it, so each
           BSYNC holds an arming the rows made.  A thread that skips the region returns unarmed and
           may re-arm the register in the caller while the others wait, but silicon resumes those
           waiters below their own BSYNC, not at the caller's label: a silicon probe re-armed the
           register from the other threads of the warp, right below a CALL too, on an RTX PRO 6000,
           a B200 and an H100, one run each, and every waiter went on below its own BSYNC.  So a
           RET needs no arming here;
        2. no path from a BSSY of it in the rows reaches a RET or a BSSY of it (itself again
           included) before a BSYNC of it: a thread that left unsynced might re-arm it elsewhere
           while the others wait, and one that re-armed it on the way might pass another BSYNC
           of it, return and re-arm it in the caller while the others still wait;
        3. every BSSY and BSYNC of it in the rows runs on every path that reaches it (no guard and
           no predicate operand, ``may_skip``), every BSSY's label is read, and no BREAK or BMOV
           names it: the threads that skip a BSSY keep an arming made elsewhere and those that skip
           a BSYNC go on unsynced, a BREAK lets a thread leave the barrier, and a BMOV loads a
           label nothing here names.

        So a BSYNC in the rows resumes below itself or at the label of a BSSY of its own register
        in the rows whose arming reaches it, never at every label of that register: a BSYNC that
        closes one region would otherwise resume at the label of a later region of its register,
        past another register's BSSY, and reach that register's BSYNC unarmed (the callees of an
        attention kernel).  These edges follow each thread's own arming, not the warp's as the
        pairing's model reads it, and rules 1 and 2 both walk them, so both lean on the silicon
        probe: it saw every released waiter go on below its own BSYNC, even when its own label was
        moved, so a label edge is only a margin.  Under the pairing's model a sibling that diverged
        before the region was armed could re-arm the register and send a BSYNC to its label; the
        probe never saw that happen.  The pairing still reads the warp's (``_own_syncs_broken``).
        The rows hold no collective row and no barrier row that names no register.

        The pairing checks what the rows cannot show (``_own_syncs_broken``): that no BSYNC
        outside them resumes at one of their labels, that theirs resume at no other, and that no
        row which may land anywhere carries their arming.  Then the callee leaves no arming a
        caller's BSYNC could resume at, and a nested callee that re-arms the register shows there
        too.  ``used_own`` names each callee answered yes, for that check.  So a helper with its
        own BSSY B2 / BSYNC B2 pair beside its caller's B2 regions (the fp64 division helper in an
        attention kernel) has its writes read from its own rows."""
        if self.own_syncs is None or f not in self.own_syncs:
            return False
        key = (f, region)
        if key not in self._syncs:
            self._syncs[key] = self._closed_barriers(f, region)
        if self._syncs[key]:
            self.used_own[f] = region
        return self._syncs[key]

    def _closed_barriers(self, f, region):
        """Rules 1 to 3 of ``_syncs_its_own``."""
        roots, bregs, texts = self.roots, self.bregs, self.texts
        if any(self.coll[k] or roots[k] == "ENDCOLLECTIVE" or (k in bregs and bregs[k] is None)
               for k in region):
            return False
        # 3. BSSYs and BSYNCs that run on every path, every BSSY's label read, no BREAK, no BMOV
        if any(k in bregs and (roots[k] in ("BREAK", "BMOV") or may_skip(texts[k])
                               or (roots[k] == "BSSY" and k not in self.tgt_of))
               for k in region):
            return False
        reach = {f: {}}     # row -> {register: the rows' BSSYs whose arming of it may reach the row}

        def succ(q):
            """Row q's successors in the rows: a BSYNC resumes below itself or at the label of a
            BSSY of its own register whose arming reaches it."""
            if roots[q] == "BSYNC":
                got = reach.get(q, {})
                return [q + 1] + sorted({self.tgt_of[k] for b in bregs[q] for k in got.get(b, ())})
            return self._region_succ(q, region, True)

        # the arming each row may see, a may-dataflow from the entry: a BSSY replaces its registers'
        # arming, and the edges a BSYNC gains as its arming grows are walked until nothing changes
        work = [f]
        while work:
            q = work.pop()
            out = dict(reach[q])
            if roots[q] == "BSSY":
                out.update((b, frozenset((q,))) for b in bregs[q])
            nx = succ(q)
            if nx is None:
                return False
            for x in nx:
                old = reach.get(x)
                new = out if old is None else {b: old.get(b, frozenset()) | out.get(b, frozenset())
                                               for b in old.keys() | out.keys()}
                if new != old:
                    reach[x] = new
                    work.append(x)

        # 1. a must-dataflow of "armed by the rows' own BSSY" from the entry
        state, work = {f: frozenset()}, [f]
        while work:
            q = work.pop()
            cur = state[q]
            if roots[q] == "BSYNC" and not bregs[q] <= cur:
                return False
            out = cur | bregs[q] if roots[q] == "BSSY" else cur
            nx = succ(q)
            if nx is None:
                return False
            for x in nx:
                if x not in state:
                    state[x] = out
                    work.append(x)
                elif not state[x] <= out:
                    state[x] = state[x] & out
                    work.append(x)
        # 2. no thread leaves a region of the rows' own unsynced
        for p in region:
            if roots[p] != "BSSY":
                continue
            first = succ(p)
            if first is None:
                return False
            for b in bregs[p]:
                # a path back to this BSSY itself before a BSYNC re-arms the register too
                seen, stack = set(), list(first)
                while stack:
                    q = stack.pop()
                    if q in seen:
                        continue
                    seen.add(q)
                    r = roots[q]
                    if r == "BSYNC" and b in bregs[q]:
                        continue                    # this path synced
                    if r.startswith(("RET", "PRET", "RTT", "LONGJMP", "__")) \
                            or (r == "BSSY" and b in bregs[q]):
                        return False
                    nx = succ(q)
                    if nx is None:
                        return False
                    stack.extend(nx)
        return True

    def _walk_writes(self, g, by_region):
        """The registers the rows a path from the callee entry ``g`` runs before it returns
        may write, with the callees it calls, or None when they cannot be named.
        ``by_region``: each callee by its own region's edges, or None when one is not read so
        (``_call_writes``); else every row by the function's.  A worklist: a 1,050-deep chain
        overflowed recursion."""
        roots, n = self.roots, len(self.roots)
        regions = {}
        # (row, the entry of the callee it runs in, None when the function's edges are read)
        seen, work, out = set(), [(g, g if by_region else None)], set()
        while work:
            q, f = work.pop()
            if (q, f) in seen:
                continue
            if not 0 <= q < n or self.writes[q] is None:
                return None
            if f is not None and f not in regions:
                region = self._region(f, ended=True)
                if region is None or not self._entered_by_calls(f, region) or not (
                        self._keeps_its_barriers(region) or self._syncs_its_own(f, region)):
                    return None
                regions[f] = region
            seen.add((q, f))
            out |= self.writes[q]
            if self.call_never_returns(q) or q in self.noreturn:
                continue                    # nothing it writes comes back
            if roots[q] == "CALL":
                t = self.tgt_of.get(q)
                if t is None:
                    return None
                work += [(t, t if by_region else None), (q + 1, f)]   # its callee, then its return
                continue
            nx = self._region_succ(q, regions[f], True) if f is not None else self._succ(q, 0, n - 1)
            if nx is None:
                return None
            work.extend((x, f) for x in nx)
        return frozenset(out)

    def _entered_by_calls(self, f, region):
        """True when control enters the callee's rows ``region`` only through a CALL of its
        entry ``f``: no branch from outside lands in it, no CALL outside it returns into it,
        and no row outside it falls into it."""
        if (f, region) not in self._entered:
            self._entered[f, region] = self._enters_only_by_calls(f, region)
        return self._entered[f, region]

    def _enters_only_by_calls(self, f, region):
        for q, g in self.tgt_of.items():
            if g in region and q not in region \
                    and not (self.roots[q] == "CALL" and g == f):
                return False
        # a jump table's landing from outside it enters it too (``jumps`` holds no CALL row: the
        # pairing walk copies it before it adds them), and so may a row that lands anywhere, inside it
        # too (a CALL through a register may call the callee itself)
        if any(q not in region and any(g in region for g in gs) for q, gs in self.jumps.items()):
            return False
        if self.anywhere:
            return False
        if 0 in region:
            return False
        calls_out = {k + 1 for k in range(len(self.roots) - 1)
                     if self.roots[k] == "CALL" and k not in region}
        landed = set(self.tgt_of.values()) | {0} | calls_out
        landed.update(g for gs in self.jumps.values() for g in gs)
        for s in region:
            if s in calls_out:
                return False
            # Walking back from the row above, an unconditional terminator ends the chain;
            # a landing row or row 0 falls into the region.
            q = s - 1
            while q >= 0 and q not in region:
                r, t = self.roots[q], self.texts[q]
                term = r in ("EXIT", "BRA", "JMP", "RET") \
                    or (r == "BPT" and ".TRAP" in t)       # cond: may_fall_through
                if term and not self.cond[q]:
                    break
                if q in landed:
                    return False
                q -= 1
            if q < 0:
                return False
        return True

    def proven(self, f, i, callers):
        key = (f, i, tuple(sorted(callers)))
        if key in self._memo:
            return self._memo[key]
        if not self._ready:
            self._prepare()
        self._memo[key] = ok = self._proven(f, i, callers)
        return ok

    def _proven(self, f, i, callers):
        """A must-dataflow of the return address over the callee rows [f, i]: a register
        holds "RA" (what every CALL loaded) or a literal the callee MOVs itself (ptxas
        does, for a one-call-site callee).  A copy passes the value on, any other write
        drops it.  The RET's register must hold "RA" or the row below every CALL."""
        m = _RET_RE.search(self.texts[i])
        region = self._region(f, ended=True) if m and callers else None
        if region is None or i not in region or not self._entered_by_calls(f, region):
            return False
        ret_reg = m.group(1)
        # what every CALL leaves holding the address: one register, or a slot each spills it to
        common = set.intersection(*(self._carriers(c) for c in callers))
        start = dict.fromkeys(common, "RA")
        state, work = {f: start}, [f]
        while work:
            q = work.pop()
            if self.call_never_returns(q):
                continue        # no path goes on below a CALL whose callee never returns
            cur, w = dict(state[q]), self.writes[q]
            t = self.texts[q]
            if guard_never_runs(t):             # `@!PT`: it writes nothing and stores nothing
                w, t = set(), "NOP"
            if w is None:
                return False
            ml, cp = _MOVLIT_RE.match(t), _COPY_RE.match(t)
            if self.roots[q] == "CALL":
                cw = self._call_writes(q)
                if cw is None:
                    cur = {}
                else:
                    w = w | cw
            out = {r: v for r, v in cur.items() if r not in w}
            if ml and not guard_of(t):
                out[ml.group(1)] = int(ml.group(2), 16)
            elif cp and not guard_of(t):
                dst, src = cp.group(1) or cp.group(3), cp.group(2) or cp.group(4)
                if src in cur:
                    out[dst] = cur[src]
            acc = local_access(t)
            if acc is not None:
                kind, off, width, r = acc
                slot = slot_name(off) if off is not None and width == 4 else None
                if kind == "st":
                    out = _without_slots(out, off, width)
                    if slot and not guard_of(t) and r in cur:
                        out[slot] = cur[r]
                elif slot and not guard_of(t) and slot in cur:
                    out[r] = cur[slot]
            if "R1" in w or self.roots[q] == "CALL":
                out = _without_slots(out, every=True)    # the frame moves, or a nested callee spills
            if q == i and not self.cond[i]:
                continue        # the address is needed here, and no path goes past an unguarded RET
            # past a guarded RET, the lanes that skip it may come back to it: the walk goes on
            nx = self._region_succ(q, region, True)
            if nx is None:
                return False
            for x in nx:
                if x not in state:
                    state[x] = out
                    work.append(x)
                else:
                    merged = {r: v for r, v in state[x].items() if out.get(r) == v}
                    if merged != state[x]:
                        state[x] = merged
                        work.append(x)
        v = state.get(i, {}).get(ret_reg)
        if v == "RA":
            return True
        return v is not None and all(self.row_of(v) == c + 1 for c in callers)


_COPY_RE = re.compile(r"^\s*(?:MOV(?:\.\w+)*\s+(R\d+)\s*,\s*(R\d+)"
                      r"|IMAD\.MOV(?:\.\w+)*\s+(R\d+)\s*,\s*RZ\s*,\s*RZ\s*,\s*(R\d+))"
                      r"\s*;?\s*$")
_RET_RE = re.compile(r"\bRET(?:\.\w+)*\s+(R\d+)\b")
#: the roots that may leave a callee for its caller or for a row no text names: a RET of any form,
#: PRET, RTT, LONGJMP, a CALL of any form, whose callee the region never walks ("CALL" also
#: starts CALLU and CALLA, which with JCAL are the rarer call forms among sass_sched.cfg's
#: _OPAQUE_ROOTS), a root with no mnemonic, and a BSYNC, BREAK or ENDCOLLECTIVE, which may resume
#: at a label the caller armed.  A callee whose region holds none of them never returns
#: (ReturnProof.may_return)
_LEAVING_ROOTS = ("RET", "PRET", "RTT", "LONGJMP", "CALL", "JCAL", "__",
                  "BSYNC", "BREAK", "ENDCOLLECTIVE")
_MOVLIT_RE = re.compile(
    r"^\s*(?:@PT\s+)?MOV(?:\.\w+)*\s+(R\d+)\s*,\s*0x([0-9a-fA-F]+)\s*;?\s*$")
#: the zero of a return pc's high half, as ptxas writes it in a helper that only traps
_ZERO_RE = re.compile(
    r"^\s*IMAD\.MOV\.U32\s+R(\d+)\s*,\s*RZ\s*,\s*RZ\s*,\s*0x0\s*;?\s*$")


def _bits(m):
    """The set bits of ``m``, lowest first."""
    while m:
        low = m & -m
        yield low.bit_length() - 1
        m ^= low


def bsync_pairs(roots, texts, row_of, jumps, anywhere, fragment=False, noreturn=None):
    """``bsync_pairs_traps``' pairing alone."""
    return bsync_pairs_traps(roots, texts, row_of, jumps, anywhere, fragment, noreturn)[0]









PROBE_WALK_BUDGETS = 64


def bsync_pairs_traps(roots, texts, row_of, jumps, anywhere, fragment=False, noreturn=None):
    """``(pairing, noreturn, own)``: ``_pairs`` with the unguarded BPT.TRAP rows whose
    fall-through ptxas's own layout proves is never taken ending their path (``noreturn``).
    ``own``: the callee entries whose own BSSY / BSYNC regions this pairing confirmed
    (``_pair_walk``), for a ReturnProof of the same rows to read so (``own_syncs``).  Given
    ``noreturn``, the pairing with those trap rows ending their path, proven elsewhere (an
    instrumented copy's traps, proven on its original).

    A BSYNC ptxas emits is reached armed on every path it expects to run.  So when a trap's
    fall-through is the only way the pairing would reach some BSYNC with its register never
    armed (``_pairs``' ``probe``), the trap is a ``trap`` laid out as never returning, with
    other code after it (llama1b-mk item 23), not a ``brkpt`` a debugger may continue from.
    Every other trap falls through.  Asked only when the plain pairing leaves a BSYNC
    unresolved, and only of a whole function that, its traps ended, is closed (a helper that
    only traps, whose RET no path then reaches, leaves it so: ``trap_helpers``): in a
    fragment, a register armed above the rows would read as never armed.

    The pairing does not read predicates, so the BSYNC that proves it must run on every
    path that reaches it (unguarded), and be reached and pair cleanly with the traps ended;
    and the code after the trap must be reached by another path too, as ptxas's other code
    after a never-returning trap is and a brkpt's continuation is not.  Limit: a brkpt
    whose continuation is also a join of other paths, and reaches such a BSYNC only on a
    path its predicates rule out, still proves; outside a debugger every trap ends the
    launch."""
    if noreturn is not None:
        noreturn = frozenset(noreturn)
        res, _proven, own = _pairs(roots, texts, row_of, jumps, anywhere, fragment,
                                   noreturn=noreturn)
        return res, noreturn, own
    res, _proven, own = _pairs(roots, texts, row_of, jumps, anywhere, fragment)
    traps = trap_rows(roots, texts)
    if not traps or fragment or not any(un for _t, un in res.values()):
        return res, frozenset(), own
    every = frozenset(traps)
    ended, proven, own_ended = _pairs(roots, texts, row_of, jumps, anywhere, fragment,
                                      noreturn=every, probe=traps)
    if not proven:
        return res, frozenset(), own
    if proven != every:
        ended, _proven, own_ended = _pairs(roots, texts, row_of, jumps, anywhere, fragment,
                                           noreturn=proven)
    return ended, proven, own_ended


def _pairs(roots, texts, row_of, jumps, anywhere, fragment=False, noreturn=frozenset(),
           probe=()):
    """``_pair_walk``, kept for the engine call (``memo_scope``). The key keeps each
    argument's iteration order, so a hit replays the very walk it stands for."""
    def key():
        rows = _rows_key(row_of)
        if rows is None or type(jumps) is not dict:
            return None
        return ("pairs", _seq(roots), _seq(texts), rows,
                tuple((k, _seq(ts)) for k, ts in jumps.items()), _seq(anywhere), fragment,
                _seq(noreturn), _seq(probe))
    return _memo(key, lambda: _pair_walk(roots, texts, row_of, jumps, anywhere, fragment,
                                         noreturn, probe),
                 lambda got: (dict(got[0]), got[1], got[2]))


def _pair_walk(roots, texts, row_of, jumps, anywhere, fragment=False, noreturn=frozenset(),
               probe=()):
    """``_pair_walk_once``, again until each callee its ReturnProof read by the callee's own
    BSSY / BSYNC regions (``ReturnProof._syncs_its_own``) holds up in the pairing that reading
    gave (``_own_syncs_broken``).  A callee that breaks is read over the function in the next
    walk, so each walk trusts fewer, and the last trusts only callees its own pairing confirms.
    In a fragment, whose code above and below the walk cannot see, none is trusted.

    Returns ``(pairing, proven, own)``, ``own`` the callee entries read by their own rows."""
    txt = [t or "" for t in texts]
    # read once each: the walk may run again
    jumps = {k: tuple(ts) for k, ts in jumps.items()}
    anywhere, probe = set(anywhere), tuple(probe)
    trust = frozenset() if fragment else frozenset(
        g for r, t in zip(roots, txt) if r == "CALL"
        for g in (call_target(t, row_of),) if g is not None)
    while True:
        res, proven, used, lost = _pair_walk_once(roots, texts, row_of, jumps, anywhere,
                                                  fragment, noreturn, probe, trust)
        broken = {f for f, region in used.items()
                  if _own_syncs_broken(roots, txt, row_of, region, res, lost)}
        if not broken:
            return res, proven, frozenset(used)
        trust -= broken


def _own_syncs_broken(roots, texts, row_of, region, pairing, lost):
    """Does the pairing break the reading of a callee's rows ``region`` by their own BSSY /
    BSYNC regions (``ReturnProof._syncs_its_own``)?  It does when a BSYNC outside the rows that
    may name a register of theirs resumes at one of their labels or where no arming names, when
    one of theirs resumes at another label, or when a row that may land anywhere carries one of
    their armings (``lost``, the labels of what lands): code the walk cannot see, a caller's
    BSYNC among it, may resume there."""
    regs, labels = set(), set()
    for k in region:
        if roots[k] in ("BSSY", "BSYNC"):
            regs.update(BREG_RE.findall(texts[k]))
        m = BSSY_RE.search(texts[k]) if roots[k] == "BSSY" else None
        if m:
            labels.add(row_of(int(m.group(2), 16)))
    if labels & lost:
        return True
    for s, (targets, un) in pairing.items():
        named = set(BREG_RE.findall(texts[s]))
        if named and not named & regs:
            continue
        if s in region:
            if un or not labels.issuperset(targets):
                return True
        elif un or labels.intersection(targets):
            return True
    return False


def _pair_walk_once(roots, texts, row_of, jumps, anywhere, fragment, noreturn, probe,
                    own_syncs):
    """Pair each BSYNC with every BSSY of its register whose arming reaches it: reaching
    definitions of the B-registers.  A branch that skips a BSSY leaves an earlier
    one's target armed.

    Returns ``({BSYNC row: (targets, unresolved)}, proven, used, lost)``, unresolved True when
    anything else reaches (no BSSY, a BMOV, an unparsed row).  The rows in ``noreturn`` end their
    path.  ``proven``: the rows of ``probe`` (each in ``noreturn``) whose fall-through
    would carry a never-armed register to a BSYNC of it, asked only of a closed function
    (bsync_pairs_traps); empty otherwise.  ``own_syncs``: the callees its ReturnProof may read
    by their own BSSY / BSYNC regions; ``used``, ``{entry: rows}`` of those it read so; ``lost``,
    the labels of the armings a row that may land anywhere carries.  Callers fail closed their
    own way.  A
    CALL enters its callee with the caller's barriers; a register-target CALL may run
    any code; a CALL.ABS callee keeps the caller's barriers, as NVIDIA's code relies on.
    A CALL whose callee never returns (ReturnProof.call_never_returns) ends its path.
    A guarded BSSY kills no earlier definition.  The linear pairing stays among the
    targets, so the result only adds edges.

    The B-registers are warp state: a re-arm by a thread subset leaving the region
    joins the pairing (``warp_rearm``).  An unreached block arms nothing in a closed
    function (tma_ring G1); in an open one or a ``fragment`` it starts unarmed.
    (== sass_sched.cfg, verify_schedule.jump_edges)"""
    n = len(roots)
    txt = [t or "" for t in texts]
    sreg = {}                          # BSYNC row -> register (None: none)
    for k in range(n):
        if roots[k] == "BSYNC":
            m = BREG_RE.search(txt[k])
            sreg[k] = m.group(1) if m else None
    if not sreg:
        return {}, frozenset(), {}, frozenset()
    regs = sorted({b for b in sreg.values() if b is not None})
    regmask = dict.fromkeys(regs, 0)
    tgt_of = []                        # per definition bit: target or None
    drow = []                          # per definition bit: its row or None

    def bit(b, t, row=None):
        v = 1 << len(tgt_of)
        tgt_of.append(t)
        drow.append(row)
        regmask[b] |= v
        return v

    entry = 0
    for b in regs:                     # no BSSY armed yet
        entry |= bit(b, None)
    gen, killed, linear, last, calls = {}, {}, {}, {}, {}
    callland = set()                   # unresolved CALLs that may enter any row
    rets = [k for k in range(n) if roots[k] == "RET"]
    extra = {k: list(ts) for k, ts in jumps.items()}
    landings = {t for ts in extra.values() for t in ts}   # (jumps may be read once)
    land = set(anywhere)
    stop = set()
    label, own = collective_regions(roots, txt, row_of)
    for k, lab in label.items():
        if lab is None:
            land.add(k)
        else:
            extra.setdefault(k, []).append(lab)
    for k, wl in own.items():
        if wl is None:
            land.add(k)
        else:
            extra.setdefault(k, []).extend(wl)
    # the traps this walk ends end the proof's paths too, but a helper that only traps
    # (trap_helpers) is asked of its rows as they lie, its own trap falling into its RET.  A probe
    # asks which traps end, so its proof reads every trap as it lies: ending them there would
    # make the proof, and so the probe, assume what the probe sets out to show
    ends = frozenset() if probe else noreturn
    proof = ReturnProof(roots, txt, row_of, jumps=extra, anywhere=land, noreturn=ends,
                        own_syncs=own_syncs)
    helper_proof = ReturnProof(roots, txt, row_of, jumps=extra, anywhere=land,
                               own_syncs=own_syncs) if ends else proof
    for k in range(n):
        r, t = roots[k], txt[k]
        if not _falls_through(r, t) or k in noreturn:
            stop.add(k)
        if r == "BSYNC":
            if last.get(sreg[k]) is not None:
                linear[k] = last[sreg[k]]
            continue
        if r == "CALL":
            c = call_target(t, row_of)
            if c is not None:
                extra.setdefault(k, []).append(c)
                calls[k] = c
            elif ".ABS" not in opcode_tok(t):
                # a register-target callee may arm any register with an unnamed
                # target.  An .ABS callee keeps the caller's barriers: ptxas saves
                # none around trainF's 15,094 CALL.ABS.
                gen[k] = entry
                callland.add(k)
            continue
        if r != "BSSY" and r != "BMOV":
            continue
        g, ks = 0, set()
        for b, tg in _barrier_defs(r, t, row_of):
            if r == "BSSY" and b is not None:
                last[b] = tg
            for bb in (regs if b is None else (b,)):
                if bb in regmask:
                    g |= bit(bb, tg, k)
                    ks.add(bb)
        if g:
            gen[k] = g
            if not guard_of(t):
                killed[k] = ks
    kill = {k: sum(regmask[b] for b in ks) for k, ks in killed.items()}
    # a CALL whose callee never returns ends its path: nothing comes back below it
    ends = {k for k in calls if proof.call_never_returns(k)}
    stop |= ends
    # every jump landing starts a block and every effect ends one
    leaders = {0}
    for k in (*gen, *sreg, *extra, *land, *callland, *stop, *rets):
        if k + 1 < n:
            leaders.add(k + 1)
    for ts in extra.values():
        leaders.update(ts)
    leaders.update(t for t in tgt_of if t is not None)
    starts = sorted(x for x in leaders if 0 <= x < n)
    nb = len(starts)
    blk = {s: i for i, s in enumerate(starts)}
    lastrow = [(starts[i + 1] if i + 1 < nb else n) - 1 for i in range(nb)]
    ended = {k: i for i, k in enumerate(lastrow)}
    xsucc = {i: [blk[t] for t in extra[k]]
             for i, k in enumerate(lastrow) if k in extra}

    rearm = {}                         # BSYNC row -> warp re-arm bits

    def reach(k, cur):
        b = sreg[k]
        if b is None:
            return set(), True
        tgts = [tgt_of[x] for x in _bits((cur | rearm.get(k, 0)) & regmask[b])]
        return {t for t in tgts if t is not None}, None in tgts

    inb = [0] * nb
    seen = [False] * nb                # reached by some path
    anyw, landed = 0, False            # what an anywhere-landing carries
    work = collections.deque()
    queued = [False] * nb
    rsucc = {}                         # RET block -> {return block: bits}
    ret_of = {}                        # callee entry -> the RETs its ReturnProof ties to its CALLs
    inrows = set()                     # rows some resolvable callee reaches

    def rows_from(k0, into_calls):
        """The rows a path from row ``k0`` reaches, entering callees only with
        ``into_calls``; None when it may land anywhere."""
        rows, stack = set(), [k0]
        while stack:
            k = stack.pop()
            if k in rows:
                continue
            rows.add(k)
            if k in land:
                return None
            if k in sreg:
                ts, un = reach(k, inb[ended[k]] | anyw)
                if un:
                    return None
                stack.extend(ts)
            if k not in stop and k + 1 < n:
                stack.append(k + 1)
            if into_calls or k not in calls:
                stack.extend(extra.get(k, ()))
        return rows

    callers = collections.defaultdict(list)
    for c, f in calls.items():
        callers[f].append(c)

    def baked_straight_above(c):
        """Does the row straight above CALL ``c`` bake its return, with no jump landing on
        ``c``?  Then no path reaches the CALL past its bake."""
        m = _MOVLIT_RE.match(txt[c - 1]) if c else None
        return m is not None and row_of(int(m.group(2), 16)) == c + 1 and c not in landings

    def trap_helpers():
        """``{callee: its RET row}`` for the helpers that only trap, whose RET no path
        reaches once traps end; ``{}`` unless every callee the function names is one.
        ptxas calls two such helpers around every tcgen05.dealloc.

        A helper is exactly three rows: a trap in ``noreturn``, the zero of the return pc's
        high half, and an unguarded RET.REL to pc 0, the function's first.  An unconditional
        transfer lies above it, each CALL of it lies straight below its bake, and no jump
        lands on the helper or on a CALL of it.  Every BSSY's label must be one the
        ReturnProof reads, and the RET's base a number: a symbol may name any function.

        No path reaches the RET here, but whether or not the trap resumes, the helper arms
        no B-register, so a return below its CALL carries what the CALL's own fall-through
        does."""
        if not noreturn or any(r == "BSSY" and not BSSY_RE.search(t)
                               for r, t in zip(roots, txt)):
            return {}
        # every callee the function names: a CALL.ABS, a register-target CALL or any other
        # call root names one that is no helper here, so the rule gives nothing
        if any(r in ("CALL", "CALLU", "CALLA", "JCAL") and k not in calls
               for k, r in enumerate(roots)):
            return {}
        from sass_sched.cfg import ret_rel_base   # lazy: cfg.py imports us
        pcs = {r: a for a, r in _rows_key(row_of) or ()}
        if pcs.get(0) != 0:                # the bakes are absolute pcs, the base relative
            return {}
        helpers = {}
        for f, its_calls in callers.items():
            k = f + 2
            if not (f in noreturn and f > 0 and not _falls_through(roots[f - 1], txt[f - 1])
                    and k < n and k in stop and k in pcs
                    and landings.isdisjoint(range(f, k + 1))):
                return {}
            zero, ret = _ZERO_RE.match(txt[f + 1]), _RET_RE.search(txt[k])
            base = ret_rel_base(txt[k])
            if not (zero and ret and int(zero.group(1)) == int(ret.group(1)[1:]) + 1
                    and isinstance(base, int) and base in (0, -pcs[k])
                    and all(baked_straight_above(c) for c in its_calls)):
                return {}
            helpers[f] = k
        return helpers

    helpers = trap_helpers()

    def ret_edges():
        """``(edges, inside)``: each RET a callee reaches returns below each CALL of it
        with the callee's definitions (``trap_helpers``: one no path reaches), except below a
        CALL whose callee never returns (``ends``); ``inside``: the RETs tied to a resolvable
        callee."""
        out_e, memo, inside = [], {}, set()
        for c, f in sorted(calls.items()):
            if f not in memo:
                rows = rows_from(f, True)
                if rows is None:
                    rows = range(n)
                inrows.update(rows)
                bits = 0
                for k in rows:
                    bits |= gen.get(k, 0)
                # a RET no ReturnProof ties to the callee's CALLs may go anywhere
                memo[f] = ([k for k in rets if k in rows and proof.proven(f, k, callers[f])
                            or k == helpers.get(f) and helper_proof.proven(f, k, callers[f])],
                           bits)
            rr, bits = memo[f]
            inside.update(rr)
            ret_of[f] = frozenset(rr)
            if bits and c + 1 < n and c not in ends:
                out_e.extend((ended[k], blk[c + 1], bits) for k in rr)
        return out_e, inside

    def toplevel():
        """The RETs a path from row 0 reaches without entering a callee; each may land
        anywhere."""
        rows = rows_from(0, False)
        return set(rets) if rows is None else {k for k in rets if k in rows}

    def push(i):
        if not queued[i]:
            queued[i] = True
            work.append(i)

    def enter(s, v):
        """Block s is reached with the definitions ``v``."""
        if inb[s] | v != inb[s] or not seen[s]:
            inb[s], seen[s] = inb[s] | v, True
            push(s)

    defbits = {b: regmask[b] & ~entry for b in regs}   # each register's BSSY/BMOV bits

    def direct(i, cur):
        """Block ``i``'s successors but its return edges, entered with ``cur``, and
        whether its BSYNC may resume where no arming names."""
        k = lastrow[i]
        s = [] if (k in stop or i + 1 == nb) else [i + 1]
        s.extend(xsucc.get(i, ()))
        un = False
        if k in sreg:
            ts, un = reach(k, cur)
            s.extend(blk[t] for t in ts)
        return s, un

    def bsucc(i, rets_too):
        """Successor blocks of block ``i``, or None when it may land anywhere.  A RET
        goes back below the CALLs only with ``rets_too``: otherwise it would join a callee
        entered from one CALL to every other CALL of it."""
        if lastrow[i] in land or lastrow[i] in callland:
            return None
        s, un = direct(i, inb[i] | anyw)
        if un:
            return None
        return s + list(rsucc.get(i, ())) if rets_too else s

    def leaver_succ(i, ctx, rets_too):
        """``bsucc`` as ``(block, ctx)`` pairs for the leaver walk of ``warp_rearm``.  ``ctx`` is
        the entry of the callee the walk entered by a CALL, or None.  A RET that the callee's
        ReturnProof ties to its CALLs returns below the CALL that entered it, since it reads the
        address that CALL loaded, and that CALL's own fall-through is already among the CALL's
        successors.  So the walk takes no return edge there: it would join the callee entered from
        one CALL to every other CALL of it (an attention kernel's synchronisation helper,
        entered inside a B2 region, came back below a CALL in another function and met that
        function's own BSSY B2).  The walk keeps ``ctx`` only while it stays in the callee's rows
        as its ReturnProof reads them: a path that leaves them, by a BSYNC that resumes at a label
        outside, may come back to the RET with another return address, which the proof does not
        see."""
        s = bsucc(i, False)
        if s is None:
            return None
        k = lastrow[i]
        f = calls.get(k)
        into = blk[f] if f is not None else None   # a CALL's target starts a block

        def kept(x):
            return ctx if ctx is not None and in_callee(ctx, x) else None
        out = [(x, f if x == into else kept(x)) for x in s]
        if into is not None and into == i + 1 and k not in stop:
            out.append((into, kept(into)))     # the callee lies straight below its CALL
        if rets_too and not (ctx is not None and k in ret_of.get(ctx, ())):
            out.extend((x, None) for x in rsucc.get(i, ()))
        return out

    own_rows = {}                      # callee entry -> its rows, as its ReturnProof reads them

    def in_callee(f, x):
        """Does block ``x`` start in the rows of the callee entered at row ``f``, the rows over
        which its ReturnProof showed that its RETs read the entering CALL's address?"""
        if f not in own_rows:
            own_rows[f] = proof._region(f, ended=True) or frozenset()
        return starts[x] in own_rows[f]

    brk = collections.defaultdict(set)  # block -> registers a BREAK names
    for x in range(n):
        if roots[x] == "BREAK":
            for bb in BREG_RE.findall(txt[x]) or regs:
                brk[bisect.bisect_right(starts, x) - 1].add(bb)

    def armed(b, cur):
        m = cur & regmask.get(b, 0)
        return m if m and not m & ~defbits.get(b, 0) and all(
            tgt_of[x] is not None for x in _bits(m)) else 0

    def warp_rearm():
        """A BSYNC resumes at the target of the last
        arming of its register by any thread of the warp.  Every BSSY or BMOV a path from a
        pairing definition reaches without passing k joins k's pairing.  A path that enters a
        callee by a CALL comes back below that CALL alone (``leaver_succ``).  Threads that
        diverged before the region was armed are not modeled: ptxas gives regions that may
        be live at once distinct registers.  Pushes the BSYNCs whose pairing grew."""
        preds, memo = [], {}

        def holdable(k, kb, b2):
            """May a BSYNC of b2 armed as at k hold k's leavers?  Only when every arming
            of b2 reaching k is unguarded and no BREAK of b2 lies between."""
            if (k, b2) in memo:
                return memo[k, b2]
            a = armed(b2, inb[kb] | anyw)
            rows = [drow[x] for x in _bits(a)]
            ok = bool(rows) and not any(guard_of(txt[r]) for r in rows)
            # Limit: a BREAK reaching k only through a may-land-anywhere row is
            # not counted; counting it refuses every hold.
            km = regmask.get(b2, 0)

            def spread(st, nxt):
                """The blocks ``nxt`` leads to from ``st`` without passing a re-arm of b2,
                or None when one may land anywhere."""
                out = set()
                while st:
                    i = st.pop()
                    if i not in out and not kill.get(lastrow[i], 0) & km:
                        out.add(i)
                        ss = nxt(i)
                        if ss is None:
                            return None
                        st.extend(ss)
                return out

            if ok:
                rt = any(r in inrows for r in rows)
                first = [bsucc(ended[r], rt) for r in rows]
                fwd = None if None in first else spread(
                    [s for ss in first for s in ss], lambda i: bsucc(i, rt))
                if not preds:
                    pm = collections.defaultdict(list)
                    for i in range(nb):
                        for s in (bsucc(i, True) or ()) if seen[i] else ():
                            pm[s].append(i)
                    preds.append(pm)
                bwd = spread([kb], lambda i: preds[0].get(i, ()))
                on = bwd if fwd is None else fwd & bwd
                ok = not any(b2 in brk.get(i, ()) for i in on)
            memo[k, b2] = ok
            return ok

        for k, b in sreg.items():
            kb = ended[k]
            if b is None or not seen[kb]:
                continue
            mine = (inb[kb] | anyw | rearm.get(k, 0)) & regmask[b]
            anyarm = regmask[b] if callland else defbits[b]
            if not anyarm & ~mine:
                continue
            start = [ended[drow[x]] for x in _bits(mine & defbits[b])]
            rets_too = any(lastrow[x] in inrows for x in start)
            nostop = set()
            while True:
                # a BSYNC k2 armed by the same BSSYs as k holds a leaver until k's
                # waiters are released, when they are surely in its mask and the
                # leaver neither BREAKs nor re-arms b2 first
                front, vis, found, broke = [(i, None) for i in start], set(), 0, set(brk[kb])
                held, met = set(), set()
                while front:
                    i, ctx = front.pop()
                    broke |= brk.get(i, set())
                    k2 = lastrow[i]
                    b2 = sreg.get(k2)
                    if (i not in start and b2 is not None
                            and b2 not in nostop):
                        a2 = armed(b2, inb[i] | anyw)
                        if (a2 and a2 == armed(b2, inb[kb] | anyw)
                                and holdable(k, kb, b2)):
                            held.add(b2)
                            continue
                    ss = leaver_succ(i, ctx, rets_too)
                    if ss is None:
                        found = anyarm if k2 in callland else defbits[b]
                        break
                    for s, sctx in ss:
                        if s != kb and (s, sctx) not in vis:
                            vis.add((s, sctx))
                            g = gen.get(lastrow[s], 0)
                            found |= g & defbits[b]
                            if g:
                                met.update(bb for bb in regs if g & regmask[bb])
                            front.append((s, sctx))
                if not held & (broke | met):
                    break
                nostop |= held & (broke | met)
            if found & ~mine:
                rearm[k] = rearm.get(k, 0) | found
                push(kb)

    root = 0
    dead = []                          # unreached roots of a whole function
    dead_cover = set()                 # ... and the blocks they run into
    inb[0], seen[0] = entry, True
    push(0)
    while True:
        while work:
            i = work.popleft()
            queued[i] = False
            cur = inb[i] | anyw
            k = lastrow[i]
            out = (cur & ~kill.get(k, 0)) | gen.get(k, 0)
            succ, un = direct(i, cur)
            lands, carry = k in land or un, out
            if k in callland:          # its callee enters with the caller's
                lands, carry = True, cur   # arming, before the CALL's own
            if lands and (carry & ~anyw or not landed):
                anyw, landed = anyw | carry, True
                for j in range(nb):
                    seen[j] = True
                    push(j)
            for s in succ:
                enter(s, out)
            for s, bits in rsucc.get(i, {}).items():
                enter(s, out & bits)
        # an unreached block: in a fragment it starts unarmed; in a whole function it
        # waits until the function proves open, and arms nothing if it stays closed
        while root < nb and (seen[root] or root in dead_cover):
            root += 1
        if root < nb:
            if fragment or land or callland or landed:
                enter(root, entry)
            else:
                dead.append(root)
                st = [root]
                while st:
                    i = st.pop()
                    if i in dead_cover or seen[i]:
                        continue
                    dead_cover.add(i)
                    k = lastrow[i]
                    if k not in stop and i + 1 < nb:
                        st.append(i + 1)
                    st.extend(xsucc.get(i, ()))
            continue
        # the return edges follow the callees' reach, which the resume edges extend:
        # add them until nothing grows
        redges, inside = ret_edges()
        inside -= toplevel()
        for i, s, bits in redges:
            old = rsucc.setdefault(i, {}).get(s, 0)
            if bits & ~old:
                rsucc[i][s] = old | bits
                push(i)
        for k in rets:
            if k not in inside and k not in land:
                land.add(k)
                push(ended[k])
        if not work and dead and (land or callland or landed):
            for r in dead:
                inb[r] |= entry
                seen[r] = True
                push(r)
            dead.clear()
            dead_cover.clear()
        if not work:
            warp_rearm()
        if not work:
            break
    res = {}
    for k in sreg:
        ts, un = reach(k, inb[ended[k]] | anyw)
        if k in linear:
            ts.add(linear[k])
        res[k] = (tuple(sorted(ts)), un or not ts)
    used = {**helper_proof.used_own, **proof.used_own}
    lost = frozenset(tgt_of[x] for x in _bits(anyw) if tgt_of[x] is not None)
    if not probe or land or callland or landed:
        return res, frozenset(), used, lost








    visits = 8 * nb + 4096
    walk_left = [PROBE_WALK_BUDGETS * visits]

    def unarmed_from(t):
        """Does the state at trap ``t`` (a block's last row here), followed past it, carry a
        never-armed register to an unguarded BSYNC of it that this run reaches and pairs
        cleanly?  None past ``visits`` block visits, or past the walk's ceiling.  A run of
        traps ``t`` falls straight into is passed over: whichever of them never returns,
        ``t``'s own fall-through leads only into it."""
        j = past_run[t]
        if j >= n or not seen[blk[j]]:
            # a never-returning trap has other code after it, entered by its own branches;
            # a brkpt's continuation is reached only through it
            return False
        add = {blk[j]: inb[ended[t]] & ~inb[blk[j]]}
        work = [blk[j]]
        left = visits
        while work:
            left -= 1
            walk_left[0] -= 1
            if left < 0 or walk_left[0] < 0:
                return None
            i = work.pop()
            cur = inb[i] | add[i]
            k = lastrow[i]
            b = sreg.get(k)
            if (b is not None and add[i] & entry & regmask[b] & ~rearm.get(k, 0)
                    and seen[i] and not res[k][1] and not may_skip(txt[k])):
                return True
            if k in land or k in callland:
                continue
            out = (cur & ~kill.get(k, 0)) | gen.get(k, 0)
            succ, _un = direct(i, cur)
            nxt = [(s, out) for s in succ]
            nxt += [(s, out & bits) for s, bits in rsucc.get(i, {}).items()]
            for s, v in nxt:
                new = v & ~(inb[s] | add.get(s, 0))
                if new:
                    add[s] = add.get(s, 0) | new
                    work.append(s)
        return False

    # the first row after each trap's run of probed traps, found once for the walk: scanned from
    # each trap of a run, the run would cost the square of its length, outside the ceiling
    past_run = {}
    for t in sorted(frozenset(probe), reverse=True):
        past_run[t] = past_run.get(t + 1, t + 1)
    proven = set()
    for t in probe:
        if walk_left[0] <= 0:
            break                      # past the walk's ceiling: the traps left stay unproven
        if unarmed_from(t):            # None, past its own visits or the ceiling, proves nothing
            proven.add(t)
    return res, frozenset(proven), used, lost


def branch_target(text, row_of):
    """Row a direct BRA / JMP goes to: its trailing literal, else None (`JMP
    c[0x0][0x20]` jumps to the value stored there).  (== sass_sched.cfg)"""
    m = BRANCH_TGT_RE.search(text or "")
    return row_of(int(m.group(1), 16)) if m else None


def call_target(text, row_of):
    """Callee leader row of a relative CALL whose trailing literal names a row, else
    None (`CALL.REL R8 0x50` adds the literal to R8).  barriers.py's call_tgt agrees."""
    tok = opcode_tok(text)
    if ".REL" not in tok or ".ABS" in tok:
        return None
    if re.search(r"\bU?R(?:Z|\d+)\b", text.split(tok, 1)[-1]):
        return None
    return branch_target(text, row_of)


def uniform_reg(x):
    return x.startswith(("UR", "UP"))


# ptxas never lets an EXIT issue while a scoreboarded write to a uniform register
# may be pending (0 pending at EXIT over trainF pools on Blackwell, against thousands of
# vector writes), likely because the warp's uniform file is released at EXIT.
# Undocumented, so gated to the arches the corpus shows; before Blackwell ptxas leaves
# S2UR / R2UR writes pending at guarded EXITs.
UNIFORM_EXIT_ARCHES = frozenset(("sm_100a", "sm_103a",
                                 "sm_120a"))


def uniform_exit_arch(arch):
    return ARCH_ALIAS.get(arch, arch) in UNIFORM_EXIT_ARCHES


#: what a row whose writes are unsure may write (twin of
#: timing/mine_contract_positions._ALL_PRED, which imports us)
ALL_PRED = frozenset(["P%d" % k for k in range(7)]
                     + ["UP%d" % k for k in range(7)])
_RW_UNSURE = {}
_RW_UNSURE_GEN = [-1]


def _rw_unsure_sync():
    """Drop _RW_UNSURE when the loaded R/W tables changed: once per call, not per row
    (~8% of a warm verify)."""
    g = sass_rw.rw_generation()
    if g != _RW_UNSURE_GEN[0]:
        _RW_UNSURE.clear()
        _RW_UNSURE_GEN[0] = g


def _rw_unsure(text):
    hit = _RW_UNSURE.get(text)
    if hit is None:
        # a request that keeps nothing keeps its rows in its batch's own memo only
        kept = serve_mode.memo(("barrier_flow", "rw_unsure", _RW_UNSURE_GEN[0]), _RW_UNSURE)
        if kept is not None and kept is not _RW_UNSURE:
            hit = kept.get(text)
        if hit is None:
            rw = sass_rw.classify(text, allow_guess=True)
            hit = bool(rw.unknown) or rw.tier == "guess"
            if kept is None:
                return hit
            if len(kept) > 1_000_000:
                kept.clear()
            kept[text] = hit
    return hit


def pred_writes(text, writes):
    """The predicates row ``text`` may write: its refined ``writes``, ALL_PRED when
    sass_rw is unsure of the row, nothing for @!PT.  A guarded writer counts."""
    _rw_unsure_sync()
    return _pred_writes(text, writes)


def _pred_writes(text, writes):
    if guard_never_runs(text):
        return frozenset()
    if _rw_unsure(text):
        return ALL_PRED
    return frozenset(x for x in writes if x in ALL_PRED)







UR_STORE_ROOTS = frozenset(("USTGR", "UREDGR", "UMEMSETS"))
# The surface ops' UR handle and REDAS's address are held too.  On sm_90a NVIDIA
# rewrites the handle 11-24 cycles after a SUST unwaited, so there the hold is stricter.
UR_HELD_MEM_ROOTS = frozenset(("SULD", "SUST", "SURED", "SUATOM", "REDAS"))


@functools.cache
def _ur_war_roots():
    from sass_sched.barrier_rules import TOKEN_R   # lazy: sass_sched imports us
    return frozenset(TOKEN_R) | UR_STORE_ROOTS | UR_HELD_MEM_ROOTS


def ur_war_sources(root, text, reads):
    """UR sources of ``text`` whose later overwriter must wait this row's read barrier;
    () for other rows."""
    if root not in _ur_war_roots() and not (
            root in SYNCS_ROOTS and syncs_tok(text).startswith("SYNCS.EXCH")):
        return ()
    return tuple(x for x in reads if x.startswith("UR") and x != "URZ")


def _cfg_build(texts, metas, addrs):
    """Block graph from sass_sched.cfg, the one contract implementation.  Lazy:
    sass_sched.cfg imports this module."""
    from sass_sched.cfg import build_cfg as _shared
    c = _shared(texts, addrs, metas)
    starts = [st for st, _en in c.blocks]
    ends = [en for _st, en in c.blocks]
    return (starts, ends, list(c.block_of),
            [c.raw_succ[b] for b in range(len(starts))], list(c.entries))


def _split_blocks(starts, ends, edges, entries, rows, n):
    """The block graph split at ``rows`` (a jump table's case heads): the pieces chain by
    'ft', the last keeps the out-edges, and every old start stays a start."""
    new_starts = sorted(set(starts) | {r for r in rows if 0 <= r < n})
    if len(new_starts) == len(starts):
        return starts, ends, _block_of(new_starts, n), edges, entries
    idx = {st: i for i, st in enumerate(new_starts)}
    new_ends = new_starts[1:] + [n]
    new_edges = [[] for _ in new_starts]
    for ob, (s0, e0) in enumerate(zip(starts, ends)):
        first = idx[s0]
        last = first
        while last + 1 < len(new_starts) and new_starts[last + 1] < e0:
            last += 1
        for p in range(first, last):
            new_edges[p] = [(p + 1, "ft")]
        new_edges[last] = [(idx[starts[v]], cls) for v, cls in edges[ob]]
    return (new_starts, new_ends, _block_of(new_starts, n), new_edges,
            [idx[starts[e]] for e in entries])


def _block_of(starts, n):
    out = [0] * n
    for b, st in enumerate(starts):
        en = starts[b + 1] if b + 1 < len(starts) else n
        for k in range(st, en):
            out[k] = b
    return out


def _landing_scopes(texts, metas, roots, starts, ends, block_of, edges, a2i, unk):
    """``{jump table row: (rows, units read)}``: every row control may run once a proven
    jump table lands, and the register units they read.  None where the closure meets an
    unnamed landing, callee or an unproven RET: the whole-function reading stands."""
    from sass_sched.cfg import proven_landings
    proven = proven_landings(texts, roots, a2i, None)
    if not proven:
        return {}
    row_of = a2i.get
    callers = collections.defaultdict(list)
    for j, r in enumerate(roots):
        if r == "CALL":
            ct = call_target(texts[j], row_of)
            if ct is not None:
                callers[ct].append(j)
    sites_of_ret = collections.defaultdict(set)
    for f, cs in callers.items():
        seen, todo = set(), [block_of[f]]
        while todo:
            b = todo.pop()
            if b in seen:
                continue
            seen.add(b)
            k = ends[b] - 1
            if roots[k] == "RET":
                sites_of_ret[k].update(c + 1 for c in cs if c + 1 < len(texts))
            todo.extend(v for v, _cls in edges[b])
    out = {}
    for k, ts in proven.items():
        seen, rows, ok = set(), set(), True
        todo = [block_of[t] for t in ts] + [v for v, _cls in edges[block_of[k]]]
        while todo and ok:
            b = todo.pop()
            if b in seen:
                continue
            seen.add(b)
            for j in range(starts[b], ends[b]):
                rows.add(j)
                if j in proven:
                    todo.extend(block_of[t] for t in proven[j])
                elif j in unk.rows:
                    ok = False
                if roots[j] == "CALL":
                    ct = call_target(texts[j], row_of)
                    if ct is None:
                        ok = False
                    else:
                        todo.append(block_of[ct])
                elif roots[j] == "RET":
                    if j in unk.unproven or not sites_of_ret.get(j):
                        ok = False
                    else:
                        todo.extend(block_of[r] for r in sites_of_ret[j])
            todo.extend(v for v, _cls in edges[b])
        if ok:
            reads = set()
            for j in rows:
                reads.update(metas[j][0])
            out[k] = (frozenset(rows), frozenset(reads))
    return out


_WALK_NAMES = _walk_names()
