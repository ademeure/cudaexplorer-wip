"""The worker's memo of the floor chain's answers, PairFloorLookups.raw() and dep(), kept across fills,
patches and the children a fill forks: docs/perf/EDIT_LOOP.md, "The floor memo", says what it keys on,
what it keeps nothing for, and how it was measured. It is on only inside sass_sched.share_scope(identity=...),
and it outlives the block: a test that patches the floor chain's code between two blocks under one identity
calls clear() first."""
import contextlib
import contextvars
import functools
import hashlib
import itertools
import operator
import os

import query_reads
from rsi_core import identity as rsi_identity
from rsi_core import serve_mode

#: the answers kept per process (the worker's own memo, or a batch's or a child's layer)
MEMO_MAX = 1 << 16
#: the prefixes a process keeps handles for; each holds a chain alive
HANDLES_MAX = 8

_MEMO: dict = {}            # (prefix handle, reference digest, flags, name, args) -> answer
_HANDLES: dict = {}         # prefix -> handle (pid, n)
_COUNT = itertools.count(1)
_SCOPE: "contextvars.ContextVar[_Scope | None]" = contextvars.ContextVar("floor_memo_scope",
                                                                          default=None)
_MISS = object()


class _Unkeyed(Exception):
    """A part the memo cannot key by value: the query is answered and nothing is kept."""


def _put(kept, key, value, cap):
    """``kept[key] = value``, the oldest entries dropped first so that ``kept`` holds at most ``cap``."""
    with contextlib.suppress(StopIteration, RuntimeError, KeyError):
        while len(kept) >= cap:
            kept.pop(next(iter(kept)))
        kept[key] = value


class _Own(dict):
    """A forked child's own answers, over the memo it inherited, which it reads through to."""

    __slots__ = ("base",)

    def __init__(self, base):
        super().__init__()
        self.base = base

    def get(self, key, default=None):
        got = dict.get(self, key, _MISS)
        return self.base.get(key, default) if got is _MISS else got


class _Scope:
    """One ``scope`` block: its identity callable and the last engine call's answer, each chain's
    prefix handle and each object's digest, which a forked child inherits; and the store of the
    process using it. ``closed`` once the block ends, so a context copied inside it (a thread's) keeps
    nothing after that."""

    __slots__ = ("identity", "asked", "check", "born", "pid", "store", "heads", "digests", "laws",
                 "closed")

    def __init__(self, identity):
        self.identity, self.asked, self.closed = identity, None, False
        self.check = os.environ.get("SASS_SCHED_SHARE_CHECK") == "1"
        self.born, self.pid, self.store = os.getpid(), None, None
        self.heads, self.digests, self.laws = {}, {}, {}

    def here(self):
        """The memo a query may use now: the worker's own; in a request that keeps nothing, the batch
        open now (None when none is); in a forked child, its own layer over what it inherited (_Own,
        for ``taken``), for the child's life. The worker's own memo is handed out again only while the
        request keeps something, so a request that keeps nothing begun inside the block gets its batch."""
        pid = os.getpid()
        if self.pid == pid and (type(self.store) is _Own
                                or (self.store is _MEMO and not serve_mode.keep_nothing())):
            return self.store
        base = serve_mode.memo(("floor_memo",), _MEMO)
        self.pid, self.store = pid, base if pid == self.born or base is None else _Own(base)
        return self.store

    def named(self, cs):
        """The identity in the engine call whose policy state is ``cs``, asked once per call, None
        included (None: the call keeps nothing)."""
        if self.asked is None or self.asked[0] is not cs:
            self.asked = (cs, self.identity())
        return self.asked[1]

    def head(self, chain, cs):
        """``chain``'s prefix handle in the engine call whose policy state is ``cs``, or None. The part
        a block holds fixed is made again after a write to one of the chain's maps, or, checked once
        per engine call, a map of it replaced or another identity; the rest once per engine call."""
        hit = self.heads.get(id(chain))
        if hit is not None and (hit[0] is not chain or hit[3].dirty):
            hit = None
        if hit is not None and hit[1] is cs:
            return hit[2]
        ident = self.named(cs)
        if ident is None:
            return None
        if hit is not None and (hit[4][0] != ident or not hit[3].current()):
            hit = None
        fixed, observer = (hit[4], hit[3]) if hit is not None else _fixed(chain, ident)
        live = None if fixed is None else _live(chain)
        if live is None:
            self.heads.pop(id(chain), None)
            return None
        handle = _handle((fixed, live))
        _put(self.heads, id(chain), (chain, cs, handle, observer, fixed), 8)
        return handle

    def digest(self, obj, content, cs=None):
        """A sha256 of ``content(obj)``'s repr, kept for ``obj`` (held, so its id stays its own), and
        made again in each engine call when ``cs`` names it: a reference overlay, which a caller may
        write between calls (0.17 ms for the 728-row sm_103a kernel's 279 entries)."""
        hit = self.digests.get(id(obj))
        if hit is None or hit[0] is not obj or hit[1] is not cs:
            hit = (obj, cs, hashlib.sha256(repr(content(obj)).encode()).hexdigest())
            _put(self.digests, id(obj), hit, 16)
        return hit[2]

    def law(self, arch, cs):
        """What the timing law's answers on ``arch`` read from files the block's identity does not
        hold fixed, read once in the engine call whose policy state is ``cs``: the WAW law's inputs
        (stall_laws._waw_law_inputs: the law's bytes, the arch's pipe catalog, the identical-arch
        files and the own-forms table in force) and what the law's descriptions read
        (resolve.describe_inputs). verify_schedule.floor_key keys share_scope's kept floors on the
        same two, so a file changed between two engine calls of a block is seen at the next one.
        Inside an engine call the WAW law reads them once (stall_laws.pinned_law_inputs), so the
        memo keys on what the call computes from. Raises _Unkeyed when one cannot be read."""
        hit = self.laws.get(arch)
        if hit is None or hit[0] is not cs:
            import stall_laws
            try:
                R = stall_laws._timing_resolve()
                part = (stall_laws._waw_law_inputs(R, arch), R.describe_inputs(arch))
                hash(part)
            except Exception:  # noqa: BLE001 - an unreadable part keeps nothing
                raise _Unkeyed from None
            hit = (cs, part)
            _put(self.laws, arch, hit, 8)
        return hit[1]


def _overlay(ref):
    """What a reference overlay holds, in an order of its own."""
    if type(ref) is not dict:
        raise _Unkeyed
    return sorted((cls, sorted(map(repr, table.items()))) for cls, table in ref.items())


def _law_content(law):
    """What a timing law object's answers are made from: its arch, the law's inputs, the files its
    read descriptions read, the floor tables it is bound to and its profile."""
    return law.arch, law.inputs, law.forms, law.floor_paths, repr(law.profile)


@contextlib.contextmanager
def scope(identity):
    """Keep the floor chain's answers inside the block under ``identity()``, a callable giving the
    verifier identity, or None while it cannot be named. The outermost open block wins, so a block
    inside it keys on the outer block's identity. sass_sched.share_scope opens one only for a
    caller that names an identity (kerneltools, once per kernel), so a share_scope block that names
    none, such as KernelScope's around a whole patch, leaves each kernel's block inside it its own."""
    outer = _SCOPE.get()
    if outer is not None and not outer.closed:
        yield
        return
    sc = _Scope(identity)
    token = _SCOPE.set(sc)
    try:
        yield
    finally:
        sc.closed = True
        _SCOPE.reset(token)


def _handle(prefix):
    """The plain handle of ``prefix``, made once by the process that first needs it; a child forked
    after that shares it."""
    got = _HANDLES.get(prefix)
    if got is None:
        got = (os.getpid(), next(_COUNT))
        _put(_HANDLES, prefix, got, HANDLES_MAX)
    return got


def _fixed(chain, ident):
    """``(part, observer)``: the part of ``chain``'s prefix a block holds fixed (the identity, the
    chain, its maps' revisions but the reference overlay's, the knobs), and the observer of those
    maps; ``(None, None)`` when the chain holds a map it cannot track."""
    import barrier_flow
    import floor_bounds
    import stall_knobs
    try:
        state, observer = floor_bounds.watched(chain, skip=("reference",))
        if state is None:
            return None, None
        knobs = tuple(sorted((k, repr(v)) for k, v in vars(stall_knobs).items()
                             if k.isupper() and not callable(v)))
        part = (ident, barrier_flow._Snap((chain,)), state, knobs)
        hash(part)
        return part, observer
    except Exception:  # noqa: BLE001 - an unreadable part keeps nothing
        return None, None


#: the chain's attributes left out of _slots: the reference overlay, which goes into the key by a
#: digest of its content (_Scope.digest), and two that the chain's own queries write (the provenance of
#: the last answer, and the WAR role index made from the role falls, which _slots holds)
_SLOTS_SKIPPED = frozenset(("reference", "_last_src", "_war_role_index"))


def _slots(chain):
    """The chain's attribute values by identity, but the _SLOTS_SKIPPED, as query_reads.owner_key
    snaps a chain's slots for the floors share_scope keeps on main: a slot replaced between two engine
    calls of a block (pipe_pooled, say) is seen at the next one.
    Attributes outside __slots__ are held too."""
    import barrier_flow
    names = set(getattr(chain, "__dict__", ()))
    for cls in type(chain).__mro__:
        slots = getattr(cls, "__slots__", ())
        names.update((slots,) if isinstance(slots, str) else slots)
    names = sorted(names - _SLOTS_SKIPPED - {"__dict__", "__weakref__"})
    return tuple(names), barrier_flow._Snap([getattr(chain, n, None) for n in names])


def _live(chain):
    """The part of ``chain``'s prefix an engine call may change (barrier_flow.call_reads, and the
    chain's _slots), or None when a part cannot be read."""
    import barrier_flow
    try:
        part = barrier_flow.call_reads(), _slots(chain)
        hash(part)
        return part
    except Exception:  # noqa: BLE001 - an unreadable part keeps nothing
        return None


@functools.cache
def _types():
    import analyze_deps
    import hardware_timing
    import predict_stall
    import unsafe_rows
    flags = operator.attrgetter(*(f for f in predict_stall._CALL_FLAGS
                                  if f not in ("REASONS", "REASON_LOG", "LAST_REPAIR_RESIDUAL")))
    return analyze_deps.Units, unsafe_rows.Pos, hardware_timing.HardwareTiming, predict_stall, flags


def _plain(x, sc):
    """``x`` as a key part by value: plain data, an operand role (analyze_deps.Units) with every unit,
    a read position (unsafe_rows.Pos) with its texts and law, and the timing law object
    (hardware_timing.HardwareTiming) by a digest of what its answers are made from. Anything else is
    _Unkeyed."""
    t = type(x)
    if t is str or t is int or t is bool or x is None or t is float:
        return x
    if t is tuple:
        return tuple([_plain(y, sc) for y in x])
    units, pos, law, _, _ = _types()
    if t is units:
        return ("Units", str.__str__(x),
                tuple(sorted((n, _plain(v, sc)) for n, v in vars(x).items())))
    if t is pos and set(vars(x)) <= {"texts", "law"}:
        return ("Pos", tuple([_plain(y, sc) for y in x]), _plain(x.texts, sc), _plain(x.law, sc))
    if t is law:
        return ("HardwareTiming", sc.digest(x, _law_content))
    raise _Unkeyed


def answer(chain, name, arch, args, compute):
    """``compute()``, the chain's ``name`` answer on ``arch`` for ``args`` (``arch`` among them), or
    the answer kept for the very same query under the same law files (_Scope.law). While an
    rsi_core.identity reading is open it always computes, because a kept answer cannot note the files
    its computation read (the WAW law's, say), and a reading must see them on every use (the junction
    window's and program's caches key on what they read)."""
    sc = _SCOPE.get()
    if sc is None or sc.closed or query_reads._ACTIVE.get() or query_reads.checking() \
            or rsi_identity.reading_open():
        return compute()
    _, _, _, predict_stall, flags = _types()
    cs = predict_stall._call_state()
    if cs.REASONS:
        return compute()
    store = sc.here()
    if store is None:
        return compute()
    try:
        head = sc.head(chain, cs)
        if head is None:
            return compute()
        ref = getattr(chain, "reference", None)
        key = (head, sc.law(arch, cs), None if ref is None else sc.digest(ref, _overlay, cs),
               flags(cs), name, _plain(args, sc))
        got = store.get(key, _MISS)
    except (_Unkeyed, TypeError):
        return compute()
    if got is _MISS:
        got = compute()             # a raise keeps nothing
        _put(store, key, got, MEMO_MAX)
    elif sc.check:
        fresh = compute()
        if type(fresh) is not type(got) or fresh != got:
            import barrier_flow
            raise barrier_flow.KeptAnswerDiffers(
                "a kept %s floor differs from a fresh one: floor_memo's key misses something the "
                "chain reads" % name)
    return got


def taken():
    """In a forked child inside a scope: the answers it kept itself (its layer of the parent's
    memo), as plain ``(key, answer)`` pairs for the parent's ``merge``; () anywhere else."""
    sc = _SCOPE.get()
    if sc is None or sc.closed or sc.pid != os.getpid() or type(sc.store) is not _Own:
        return ()
    return tuple(dict.items(sc.store))


def merge(pairs):
    """Keep the ``taken`` pairs of a child forked inside this scope: only those under a prefix this
    process made itself, with the identity the block reads now. Returns how many it kept."""
    sc = _SCOPE.get()
    store = None if sc is None or sc.closed or not pairs else sc.here()
    ident = None if store is None else sc.identity()
    if ident is None:
        return 0
    mine = {h for p, h in _HANDLES.copy().items() if h[0] == os.getpid() and p[0][0] == ident}
    kept = 0
    for key, value in pairs:
        try:
            if key[0] not in mine:
                continue
            hash(key)
        except (TypeError, IndexError):
            continue
        _put(store, key, value, MEMO_MAX)
        kept += 1
    return kept


def clear():
    """Forget every answer and handle this process keeps."""
    _MEMO.clear()
    _HANDLES.clear()
