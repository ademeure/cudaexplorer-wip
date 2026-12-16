#!/usr/bin/env python3
"""Register-dependency classification shared by the stall scheduler and its verifier.

Instruction classes and register roles through sass_rw (classify_cached, roles_cached),
control-word decoding (decode_ctrl), the per-arch pipe table (load_pipes, pipe_of) and the
metadata refinements (refine_metas).
"""

import collections
import hashlib
import json
import os
import pickle
import re
import sys
import threading

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rsi_ctrl import ctrl as _ctrl
import sass_rw
from rsi_core.sass_text import never_transfers  # noqa: E402
from rsi_core import paths as rsi_paths, serve_mode  # noqa: E402

#: The roots that may transfer control. A row of one that never transfers
#: (`BRA.U !UPT`) is a NOP to classify_cached, so every consumer agrees.
CONTROL_ROOTS = frozenset({"BRA", "BRX", "BRXU", "JMP", "JMX", "JMXU", "EXIT",
                           "RET", "RETU", "CALL", "CALLU", "CALLA", "LONGJMP",
                           "JCAL", "KILL", "BREAK", "BSYNC", "BSSY", "WARPSYNC",
                           "ENDCOLLECTIVE"})


def dead_transfer(root, text):
    """True for a control row that can never transfer (never_transfers)."""
    return (root in CONTROL_ROOTS or root.startswith(("BRX", "JMX"))) and \
        never_transfers(text or "", root)

_PIPES = {}
# From the same catalog: its arch and the roots it marks measured there
# (verify_barriers.war_floor trusts only those labels).
_PIPES_ARCH = None
_PIPES_MEASURED = frozenset()


def load_pipes(path):
    with open(path, "rb") as f:
        source = f.read()
    raw = json.loads(source)
    _resource_state()._PIPES_SOURCE = (
        os.path.abspath(path), len(source), hashlib.sha256(source).hexdigest())
    # a pipe_control entry keeps its old label in `scheduling_pipe`, which the
    # WAR floors read, so the relabel moves no schedule
    _resource_state()._PIPES = {root: (v["scheduling_pipe"] if "scheduling_pipe" in v else v.get("pipe", "?"))
              for root, v in raw.items() if isinstance(v, dict)}
    meta = raw.get("_meta") if isinstance(raw, dict) else None
    _resource_state()._PIPES_ARCH = meta.get("arch") if isinstance(meta, dict) else None
    _resource_state()._PIPES_MEASURED = frozenset(k for k, v in raw.items() if isinstance(v, dict)
                                and v.get("pipe_evidence") == "measured")


def pipe_of(root):
    p = _resource_state()._PIPES.get(root)
    if p:
        return p
    if root.startswith("U"):
        return "pipe_uniform"
    return "?"

SALIENT_MODS = {"WIDE", "HI", "X", "64", "128", "F64", "S64", "U64", "F16",
                "BF16", "F32", "E8M0", "E4M3", "E5M2", "S8", "U8", "MMA",
                # sm_120a nvdisasm spells the E8M0 scale format "E8"; without
                # it both E8M0 directions collapse onto F2FP.BF16
                "E8"}

CTRL_FLOW = {"BRA", "BRX", "BRXU", "JMP", "JMX", "EXIT", "RET", "CALL",
             "KILL", "BREAK", "WARPSYNC", "NANOSLEEP", "YIELD", "BAR"}

# The branch target is the trailing non-negative literal, in either case, past
# a trailing ";": an unmatched backward branch made the loop walk skip the
# loop. `JMP c[0x0][0x20]` and `BRX R2 -0x20` name no row.
BRANCH_TGT_RE = re.compile(r"(?<![-\w])0x([0-9a-f]+)\s*;?\s*$", re.I)

MAX_D = 32


def kind_of(r):
    """Dependency-kind key of a register name, the floor-key component every
    miner, repair pass and verifier must agree on (hot loops inline a copy)."""
    if r.startswith("UP"):
        return "UP"
    if r.startswith("UR"):
        return "UR"
    if r[0] == "P":
        return "P"
    return "R"


def block_leaders(texts, metas, addrs):
    """Leader slots of the clean-window convention (after every CTRL_FLOW row,
    plus resolved targets): the one set every window walker keys on."""
    a2i = {a: i for i, a in enumerate(addrs)}
    n = len(texts)
    leaders = set()
    for i in range(n):
        if metas[i][3] in CTRL_FLOW:
            if i + 1 < n:
                leaders.add(i + 1)
            m = BRANCH_TGT_RE.search(texts[i])
            if m:
                tgt = a2i.get(int(m.group(1), 16))
                if tgt is not None:
                    leaders.add(tgt)
    return leaders


def sig_key(opc, root, mods):
    keep = [m for m in mods if m in SALIENT_MODS]
    return root + ("." + ".".join(keep) if keep else "")


cls_cache = {}
# texts whose classify answer is the guess, kept beside cls_cache
_guess_texts = set()

# A runtime handed in may not hold sass_rw's stock functions (a patched or other copy).
# Compare their code as well as their bindings before reading its tier memo in a batch.
_TIER_READERS = ('_resource_state', 'rw_generation', 'tier_of', 'guessed_rw',
                 'refuse_guessed_rw')


def _tier_source_recipe():
    import ast
    import types
    try:
        path = sass_rw.__file__
        with open(path, 'rb') as source:
            raw = source.read()
        codes = {c.co_name: c for c in compile(raw, path, 'exec').co_consts
                 if type(c) is types.CodeType}
        definitions = {n.name: n for n in ast.parse(raw).body
                       if isinstance(n, ast.FunctionDef)}
        out = {}
        for name in _TIER_READERS:
            args = definitions[name].args
            defaults = tuple(ast.literal_eval(v) for v in args.defaults) or None
            keywords = {arg.arg: ast.literal_eval(value)
                        for arg, value in zip(args.kwonlyargs, args.kw_defaults)
                        if value is not None} or None
            out[name] = codes[name], defaults, keywords
        return out
    except (AttributeError, OSError, KeyError, TypeError, ValueError, SyntaxError):
        return {}


_TIER_CODES = _tier_source_recipe()


def _stock_tier_readers(runtime):
    import types
    if not _TIER_CODES:
        return False
    functions = {name: getattr(runtime, name, None) for name in _TIER_READERS}
    if any(type(fn) is not types.FunctionType or
           (fn.__code__, fn.__defaults__, fn.__kwdefaults__) != _TIER_CODES[name]
           for name, fn in functions.items()):
        return False
    namespace = functions['tier_of'].__globals__
    return all(fn.__globals__ is namespace and namespace.get(name) is fn
               for name, fn in functions.items())


def _known_tiers(runtime, texts):
    """True when the stock tier memo proves every row has a declared R/W rule."""
    if (type(texts) not in (list, tuple) or any(type(t) is not str for t in texts)
            or not _stock_tier_readers(runtime)):
        return False
    generation, state = runtime.rw_generation(), runtime._resource_state()
    memo = state._TIER_MEMO
    if (type(memo) is not dict or type(state._TIER_GEN) is not list
            or state._TIER_GEN != [generation] or len(memo) > 1_500_000):
        return False
    for text in texts:
        tier = memo.get(text)
        if tier is None:
            tier = runtime.tier_of(text)
        if type(tier) is not str or tier == 'guess':
            return False
    return (runtime.rw_generation() == generation
            and runtime._resource_state() is state and state._TIER_MEMO is memo
            and state._TIER_GEN == [generation] and _stock_tier_readers(runtime))


class RegSet(tuple):
    """Sorted register tuple with set semantics: frozenset order follows
    randomized string hashes and leaked nondeterminism."""
    __slots__ = ()

    def __new__(cls, iterable=()):
        return super().__new__(cls, sorted(set(iterable)))

    def __and__(self, other):
        o = other if isinstance(other, (set, frozenset)) else set(other)
        return RegSet(x for x in self if x in o)

    __rand__ = __and__

    def __sub__(self, other):
        o = other if isinstance(other, (set, frozenset)) else set(other)
        return RegSet(x for x in self if x not in o)

    def __rsub__(self, other):  # set - RegSet
        return set(other).difference(self)

    def __or__(self, other):
        return RegSet(tuple(self) + tuple(other))

    __ror__ = __or__


class BankReads(RegSet):
    """An R2P/UR2UP's reads: textual reads plus its whole bank. ``war``
    is the textual reads alone: the bank is read at issue, so no later writer
    can land before it."""

    def __new__(cls, iterable=(), war=()):
        self = super().__new__(cls, iterable)
        self.war = RegSet(war)
        return self


def war_reads(reads):
    """The reads that order a later writer (WAR): ``reads`` minus a bank read."""
    return reads.war if type(reads) is BankReads else reads


_cache_gen = -1


def clear_text_memos():
    """Release one classifier's text keys and the answers tied to them."""
    state = _resource_state()
    state.cls_cache.clear()
    state._refine_cache.clear()
    state._unknown_cache.clear()
    state._roles_cache.clear()
    state._guess_texts.clear()


def _check_gen():
    """Drop the text-keyed memos when sass_rw.rw_generation() changes: a stale
    meta is a missed dependency edge."""
    g = sass_rw.rw_generation()
    state = _resource_state()
    if g != state._cache_gen:
        clear_text_memos()
        state._cache_gen = g


class Units(str):
    """A read's operand role when the text reads it at several
    positions: the string is the first, ``units`` every distinct one (``FADD R6,
    R4, R4``: "D0h0", units ("D0h0", "D1h0")). Position-aware floors must
    hold at every unit."""

    units = ()


# Operand position memo: per text, ({written reg: "d<i>h<off>"}, {read reg:
# "<ctx><slot>h<off>"}) from sass_rw.operand_roles over classify_cached's sets,
# the PairFloors.raw(pos=...) components. A multi-position read is a
# Units; implicit units sit in the operand that reads them. Invalidated with
# cls_cache.
_roles_cache = {}


def roles_of(text, reads, writes):
    """roles_cached for ``text`` under given R/W sets, uncached (the miner)."""
    every = {}
    d, s = sass_rw.operand_roles(
        text, sass_rw.RW(set(reads), set(writes)), all_srcs=every)
    srcs = {}
    for k, v in s.items():
        us = tuple(dict.fromkeys("%s%dh%d" % x for x in every.get(k, ())))
        role = us[0] if us else "%s%dh%d" % v
        if len(us) > 1:
            role = Units(role)
            role.units = us
        srcs[k] = role
    return ({k: "d%dh%d" % v for k, v in d.items()}, srcs)


def _memo(attr):
    """The text memo ``attr`` of the active classifier owner that this call may fill: the owner's
    own, or in a request that keeps nothing its batch's own (rsi_core.serve_mode.memo, reading
    through to the owner's), keyed by the owner and the R/W generation _check_gen holds it to.
    None when the request keeps nothing and no batch is open. Callers read the owner's memo first,
    so a hit costs what it did before; this is asked on a miss only."""
    st = _resource_state()
    return serve_mode.memo(("analyze_deps", attr, id(st), st._cache_gen), getattr(st, attr))


def roles_cached(text):
    _check_gen()
    st = _resource_state()
    r = st._roles_cache.get(text)
    if r is None:
        kept = _memo("_roles_cache")
        if kept is not None and kept is not st._roles_cache:
            r = kept.get(text)
        if r is None:
            m = classify_cached(text)
            r = roles_of(text, m[0], m[1])
            if kept is not None:
                kept[text] = r
    return r


def _cached_rows(texts, attr, read, *, check_guesses=False):
    """Read one owner's row cache after one generation check, with ordinary miss handling."""
    _check_gen()
    state = _resource_state()
    table = getattr(state, attr)
    kept = _memo(attr)
    own = kept is not None and kept is not table
    guesses = state._guess_texts
    kept_guesses = _memo('_guess_texts') if check_guesses and own else ()
    out = []
    for text in texts:
        value = table.get(text)
        if value is None and own:
            value = kept.get(text)
        if value is None or (check_guesses and (text in guesses or text in kept_guesses)):
            value = read(text)
        out.append(value)
    return out


def roles_rows_cached(texts, *, reader=None):
    reader = roles_cached if reader is None else reader
    if reader is not roles_cached:
        return [reader(text) for text in texts]
    return _cached_rows(texts, '_roles_cache', reader)


def classify_rows_cached(texts):
    return _cached_rows(texts, 'cls_cache', classify_cached, check_guesses=True)


# WAR/WAW operand roles, record-only keys of mine_floors_strict's role tables,
# spelled the same by the walkers, the verifier and the miner. WAR: the
# reader's roles of the overwritten register joined by "+" ("D0h0+D1h0";
# "?-1h0" implicit). WAW: "<first writer's unit>><overwriter's unit>"
# ("d0h1>d0h0"; "d-1h0" implicit): each writeback's unit times its side.
ROLE_DEF = ("war: reader read role(s) of the register '+'-joined, '?-1h0' "
            "implicit; waw: '<producer dest unit>><overwriter dest unit>', "
            "'d-1h0' implicit (analyze_deps.war_role / waw_role)")


def war_role(roles_reader, r):
    """The WAR role of register ``r`` from the reader's roles tuple."""
    v = roles_reader[1].get(r)
    if v is None:
        return "?-1h0"
    us = getattr(v, "units", ())
    return "+".join(us) if us else str(v)


def waw_role(roles_prod, roles_over, r):
    """The WAW role of ``r`` from the two writers' roles tuples."""
    return "%s>%s" % (roles_prod[0].get(r, "d-1h0"),
                      roles_over[0].get(r, "d-1h0"))


def units_cached(text):
    """{read reg: every distinct position} from roles_cached."""
    return {k: (v.units or (str(v),)) if isinstance(v, Units) else (v,)
            for k, v in roles_cached(text)[1].items()}


def classify_cached(text, allow_guess=None):
    """Classify with a cache. A guessed row raises GuessedRWError unless
    ``allow_guess``, on a cache hit too. A request that keeps nothing
    (rsi_core.serve_mode) fills only its batch's own memo, never the owner's: the texts
    are its instructions."""
    _check_gen()
    st = _resource_state()
    r = st.cls_cache.get(text)
    guessed = r is not None and text in st._guess_texts
    kept = None
    if r is None:
        kept = _memo("cls_cache")
        if kept is not None and kept is not st.cls_cache:
            r = kept.get(text)
            guessed = r is not None and text in _memo("_guess_texts")
    if r is None:
        _guard, opc, root, mods, _ops = sass_rw.parse_inst(text)
        rw = sass_rw.classify(text, allow_guess=True)
        if dead_transfer(root, text):
            # never transfers: a NOP to every consumer; its operand reads stay
            r = (RegSet(rw.reads), RegSet(()), "NOP", "NOP", False)
        else:
            r = (
                RegSet(rw.reads),
                RegSet(rw.writes),
                sig_key(opc, root, mods),
                root,
                rw.barrier,
            )
        guessed = rw.tier == "guess"
        if kept is not None:
            kept[text] = r
            _memo("_unknown_cache")[text] = rw.unknown
            guesses = _memo("_guess_texts")
            if guessed:
                guesses.add(text)
            else:
                guesses.discard(text)
    if guessed and not (
            allow_guess if allow_guess is not None
            else sass_rw.guess_allowed()):
        raise sass_rw.GuessedRWError([(0, sass_rw.parse_inst(text)[1], text)])
    return r


# sass_rw's guessed_rw and refuse_guessed_rw fill sass_rw.tier_of's memo with every row they see.
# A request that keeps nothing reads the tier here instead, memoized in its batch only, because a
# bypass inside sass_rw.py would change its bytes, which rowrw_trusted.json binds by sha256.
def guessed_rw(texts):
    """sass_rw.guessed_rw, without its memo for a request that keeps nothing."""
    if not serve_mode.keep_nothing():
        return sass_rw.guessed_rw(texts)
    tiers = serve_mode.memo(("analyze_deps", "tier", sass_rw.rw_generation()), None)
    out = []
    for i, t in enumerate(texts):
        tier = None if tiers is None else tiers.get(t)
        if tier is None:
            tier = sass_rw.classify(t, allow_guess=True).tier
            if tiers is not None:
                tiers[t] = tier
        if tier == "guess":
            out.append((i, sass_rw.parse_inst(t)[1], t))
    return out


def refuse_guessed_rw(texts, arch=""):
    """sass_rw.refuse_guessed_rw, without its memo for a request that keeps nothing."""
    if not serve_mode.keep_nothing():
        if _known_tiers(sass_rw, texts):
            return []
        return sass_rw.refuse_guessed_rw(texts, arch=arch)
    sites = guessed_rw(texts)
    if not sites:
        return []
    if not sass_rw.guess_allowed():
        raise sass_rw.GuessedRWError(sites, "", arch)
    # the research opt-in (never set in production) warns through sass_rw, once per kernel
    return sass_rw.refuse_guessed_rw(texts, arch=arch)


# Predicate-bank dependency model: the mask-exact reads/writes of
# P2R/R2P/UP2UR/UR2UP. classify_cached sees only Rd/Rs for these, so
# refine_metas adds the bank at the entry of predict_kernel and
# generate_barriers; regflow wraps bank_move_rw with a kill flag.

BANK_MOVE_ROOTS = frozenset({"P2R", "R2P", "UP2UR", "UR2UP"})
_BM_IMM_RE = re.compile(r"0x[0-9a-fA-F]+")
_BM_R_RE = re.compile(r"RZ|R\d+")
_BM_RB_RE = re.compile(r"(?:RZ|R\d+)(?:\.B[123])?")
_BM_UR_RE = re.compile(r"URZ|UR\d+")
_BM_URB_RE = re.compile(r"(?:URZ|UR\d+)(?:\.B[123])?")


def _bm_mask(tok, bound_literal=False):
    """Attested literal mask -> int (<= 0x7F), else None (fail closed)."""
    if not _BM_IMM_RE.fullmatch(tok):
        return None
    m = int(tok, 16)
    return m if m <= 0x7F else (0x7F if bound_literal else None)


def bank_move_rw(text):
    """(reads, writes) of an attested bank move, else None: the mask is a
    literal in every corpus row, so the footprint is text-exact
    (P2R_SEMANTICS.md). R2P/UR2UP read their whole bank. The shared
    source for regflow liveness and refine_metas."""
    bm = _bank_move(text)
    return None if bm is None else (bm[0] | bm[1], bm[2])


def possible_bank_reads(text):
    """A RAW read bound for an otherwise attested bank move, or None if its shape is unknown.

    A wider literal mask may read every physical predicate in its named bank. It gives
    no write information. The precise dependency model still rejects such a mask.
    """
    bm = _bank_move(text, bound_literal=True)
    return None if bm is None else bm[0] | bm[1]


def _bank_move(text, *, bound_literal=False):
    """(textual reads, whole-bank reads, writes) of an attested bank move, else
    None; bank_move_rw is the union view."""
    guard, _opc, root, mods, ops = sass_rw.parse_inst(text)
    if bound_literal and root not in BANK_MOVE_ROOTS:
        return None
    reads = set(guard)
    if root in ("P2R", "UP2UR"):
        # P2R[.Bk] Rd, PR, Rs, 0xM  /  UP2UR URd, UPR, URs, 0xM
        if root == "P2R":
            pfx, snt, tok_re = "P", "PR", _BM_R_RE
            # at most one byte select
            if mods and (len(mods) != 1
                         or mods[0] not in ("B1", "B2", "B3")):
                return None
        else:
            pfx, snt, tok_re = "UP", "UPR", _BM_UR_RE
            if mods:
                return None
        if (len(ops) != 4 or ops[1] != snt
                or not tok_re.fullmatch(ops[0])
                or not tok_re.fullmatch(ops[2])):
            return None
        mask = _bm_mask(ops[3], bound_literal)
        if mask is None:
            return None
        writes = set(sass_rw.regs_in(ops[0]))
        reads.update(sass_rw.regs_in(ops[2]))
        reads.update(f"{pfx}{i}" for i in range(7) if mask & (1 << i))
        return reads, set(), writes
    # R2P PR, Rs[.Bk], 0xM / UR2UP UPR, URs, 0xM (the byte selector is an
    # operand suffix)
    if root == "R2P":
        pfx, snt, tok_re = "P", "PR", _BM_RB_RE
    else:
        pfx, snt, tok_re = "UP", "UPR", _BM_URB_RE
    if (mods or len(ops) != 3 or ops[0] != snt
            or not tok_re.fullmatch(ops[1])):
        return None
    mask = _bm_mask(ops[2], bound_literal)
    if mask is None:
        return None
    reads.update(sass_rw.regs_in(ops[1]))





    bank = {f"{pfx}{i}" for i in range(7)} - reads
    writes = {f"{pfx}{i}" for i in range(7) if mask & (1 << i)}
    return reads, bank, writes


# both predicate banks — the maximally-conservative fail-close footprint
_ALL_PRED = tuple(f"P{i}" for i in range(7)) + tuple(f"UP{i}" for i in range(7))
_MISS = object()
_refine_cache = {}
# rw.unknown per text, filled by classify_cached so refine_metas needs no
# second classify (2x the classify load). A miss falls back to one classify.
_unknown_cache = {}

# SASS_SCHED_REFINE=0 makes refine_metas a passthrough, for A/B proofs only:
# it reopens the predicate-bank dependency hole.
_REFINE_ENABLED = os.environ.get("SASS_SCHED_REFINE", "1") != "0"
if not _REFINE_ENABLED:
    # loud on purpose: the old R2P/SEL pacing backstops are retired, so this
    # escape under-reports with no fallback
    sys.stderr.write(
        "WARNING [analyze_deps]: SASS_SCHED_REFINE=0 — the dependency-"
        "refinement overlay is DISABLED.  Predicate-bank edges (P2R/R2P/"
        "UP2UR/UR2UP) and unknown-shape pair widening are dropped from "
        "BOTH dependency consumers (predict_kernel and generate_barriers),"
        " and the retired stall compensations no longer cover the hole: "
        "schedules/barriers produced in this mode can UNDER-SYNC on "
        "silicon.  A/B and floor-audit use ONLY — never production.\n")


def _pair_extend(regs):
    """Widen each R/UR to its +1 pair neighbour (raise-only cover for a width-1
    unknown shape like bare `LEPC Rd`); predicates pass through."""
    out = set(regs)
    for r in regs:
        if r.startswith("UR") and r[2:].isdigit():
            out.add(f"UR{int(r[2:]) + 1}")
        elif r and r[0] == "R" and r[1:].isdigit():
            out.add(f"R{int(r[1:]) + 1}")
    return out


def _refine_decision(text):
    """The refined meta 5-tuple for `text`, or None when classify's is
    complete. Pure and raise-only: it only adds reads, writes and drains."""
    reads0, writes0, sig, root, bar0 = classify_cached(text, allow_guess=True)  # censused
    if root in BANK_MOVE_ROOTS:
        bm = _bank_move(text)
        if bm is not None:
            reads, bank, writes = bm
            rs = BankReads(reads | bank, war=reads) if bank \
                else RegSet(reads)
            return (rs, RegSet(writes), sig, root, bar0)
        # an unattested bank-move shape: over-read and over-write both banks,
        # and fence
        return (RegSet(list(reads0) + list(_ALL_PRED)),
                RegSet(list(writes0) + list(_ALL_PRED)), sig, root, True)
    st = _resource_state()
    unknown = st._unknown_cache.get(text)
    if unknown is None:
        kept = _memo("_unknown_cache")
        if kept is not None and kept is not st._unknown_cache:
            unknown = kept.get(text)
        if unknown is None:
            # a sidecar or warm-cache meta: one exact classify, memoized
            unknown = sass_rw.classify(text, allow_guess=True).unknown
            if kept is not None:
                kept[text] = unknown
    if unknown:
        # width-1 unknown shape: widen to the pair neighbours, no fence (the
        # corpus unknowns are register-less control ops)
        reads = _pair_extend(reads0)
        writes = _pair_extend(writes0)
        if reads == set(reads0) and writes == set(writes0):
            return None
        return (RegSet(reads), RegSet(writes), sig, root, bar0)
    return None


def refine_metas(texts, metas):
    """Dependency-refinement overlay at the entry of
    predict_kernel and generate_barriers, closing the predicate-bank
    under-report without touching the floor miner. Deterministic and
    idempotent; returns a new list, unrefined metas unchanged."""
    if not _REFINE_ENABLED:
        return metas
    _check_gen()
    if len(_resource_state()._refine_cache) > 1_500_000:
        # text-keyed memo, capped for multi-pool mining runs
        _resource_state()._refine_cache.clear()
        _resource_state()._unknown_cache.clear()
    st = _resource_state()
    kept = _memo("_refine_cache")
    own = kept is not None and kept is not st._refine_cache
    out = []
    for t, m in zip(texts, metas):
        d = st._refine_cache.get(t, _MISS)
        if d is _MISS and own:
            d = kept.get(t, _MISS)
        if d is _MISS:
            d = _refine_decision(t)
            if kept is not None:
                kept[t] = d
        out.append(m if d is None else d)
    return out


# (shift in the high word, mask) per field, from rsi_core.ctrl: stall, yield,
# wrtdb, readb, watdb, reuse
CTRL_DEC = tuple((_ctrl.CTRL_FIELDS[f][0] - _ctrl.HI_SHIFT, (1 << _ctrl.CTRL_FIELDS[f][1]) - 1)
                  for f in ("stall", "yield", "wbar", "rbar", "wait", "reuse"))


def decode_ctrl(hi):
    """(stall, yield, wrtdb, readb, watdb, reuse) raw fields of a high word."""
    return tuple((hi >> s) & m for s, m in CTRL_DEC)


_DECODE_SCALAR = decode_ctrl
_DECODE_CODE = decode_ctrl.__code__
_DECODE_LAYOUT = CTRL_DEC
_DECODE_MASK = 0
for _decode_shift, _decode_field in CTRL_DEC:
    _DECODE_MASK |= _decode_field << _decode_shift
_DECODE_BATCHES = collections.OrderedDict()
_DECODE_LOCK = threading.Lock()


def decode_ctrls(his):
    """Decode a batch while sharing immutable tuples for identical control bits."""
    if type(his) not in (list, tuple):
        return tuple(decode_ctrl(h) for h in his)
    words = tuple(his)

    def stock():
        return (CTRL_DEC is _DECODE_LAYOUT and decode_ctrl is _DECODE_SCALAR
                and decode_ctrl.__code__ is _DECODE_CODE
                and not decode_ctrl.__defaults__ and not decode_ctrl.__kwdefaults__)
    if not stock() or any(type(h) is not int for h in words):
        # Arbitrary shifts and iterator effects retain the per-word scalar path.
        return tuple(decode_ctrl(h) for h in his)
    memo = serve_mode.memo('analyze_deps.decode_ctrls', _DECODE_BATCHES)
    if memo is None:
        return tuple(decode_ctrl(h) for h in words)
    out = []
    with _DECODE_LOCK:
        for hi in words:
            key = hi & _DECODE_MASK
            value = memo.get(key)
            if value is None:
                value = tuple((hi >> s) & m for s, m in _DECODE_LAYOUT)
                if len(memo) >= 4096:
                    memo.pop(next(iter(memo)))
                memo[key] = value
            out.append(value)
    return tuple(out) if stock() else tuple(decode_ctrl(h) for h in his)


class FrozenMetas(tuple):
    """Canonical immutable rows whose repeated keys share one hash."""
    def __new__(cls, rows):
        rows = tuple(rows)
        if not all(type(m) is tuple and len(m) == 5
                   and type(m[0]) is RegSet and type(m[1]) is RegSet
                   and (m[2] is None or type(m[2]) is str)
                   and (m[3] is None or type(m[3]) is str)
                   and type(m[4]) is bool for m in rows):
            return rows
        value = super().__new__(cls, rows)
        value._hash = tuple.__hash__(value)
        return value

    def __hash__(self):
        return self._hash


def metas_key(metas):
    """Immutable dependency rows without rebuilding their register sets.

    Hand-built rows may hold mutable sets. A bank read also carries its
    narrower WAR reads beside its tuple, so those need an explicit snapshot.
    """
    if type(metas) is FrozenMetas:
        return metas
    if all(type(m[0]) is RegSet and type(m[1]) is RegSet for m in metas):
        return tuple(metas)
    return tuple((frozenset(m[0]), frozenset(m[1]), *m[2:],
                  frozenset(war_reads(m[0]))) for m in metas)


def effective_issue_gap(stall, yld):
    """Hardware issue distance of a control word: at least one cycle, plus one
    when the yield bit is clear and the encoded stall is 0 or 1."""
    return max(stall, 2 if yld == 0 else 1)


# sm_80/86/87/89 hidden UR descriptor: global-memory ops read a 64-bit UR pair
# nvdisasm never renders, but -plr marks the reads and the encoding carries the
# base (loads IC bits [32:38), stores/atomics/reductions [64:70); ~30k sites, 0
# mismatches). Missing it under-lived URs (75,620 oracle-gate unders on 300
# sm_89 cubins, 0 after); extra reads are the sound direction. LDGSTS reads it in
# the store field (nvcc 13.4 sm_80/sm_89 cp.async: -plr marks the
# ULDC.64'd pair read on every LDGSTS, none on LDGDEPBAR). The one table:
# regflow's hidden_desc_urs and rowrw's _HIDDEN_DESC_ROOTS read these, and
# KernelBox names the pair in the scheduler's texts from it.
_HIDDEN_DESC_BASES = ("sm_80", "sm_86", "sm_87", "sm_89")
_DESC_LO32_ROOTS = ("LDG", "LD")
_DESC_HI0_ROOTS = ("STG", "ST", "ATOM", "ATOMG", "RED", "REDG", "LDGSTS")
# compare-and-swap (ATOMG.E.CAS[.64] 0x3a9, ATOM.E.CAS[.64] 0x38b at lo [0:12)) holds
# the swap register at hi [0:8) where the others hold the descriptor, and reads none
# (nvcc 13.4 sm_80/sm_89: -plr shows UR4/UR5 live through every CAS row, read by every
# other ATOM, ATOMG and RED)
_DESC_NO_FIELD_OPCODES = frozenset({0x38B, 0x3A9})















_DESC_FIELDLESS_FORMS = {
    "sm_80": frozenset({(0x381, 0), (0x385, 0), (0x386, 0), (0x38A, 0), (0x38B, 0), (0x3A8, 0), (0x3A9, 0),
                        (0x980, 0), (0x98E, 0)}),
    "sm_89": frozenset({(0x381, 0), (0x385, 0), (0x386, 0), (0x38A, 0), (0x38B, 0), (0x3A8, 0), (0x3A9, 0),
                        (0x980, 0), (0x98E, 0)}),
}


def _desc_field_lsb(root):
    return 32 if root in _DESC_LO32_ROOTS else 64 if root in _DESC_HI0_ROOTS else None


def _operand_tree(operands):
    """Every operand and sub-operand, however deep."""
    for o in operands:
        yield o
        yield from _operand_tree(o.get("sub_operands") or [])


def fieldless_desc_forms(schema):
    """The (lo [0:12), bit 91) forms of the descriptor roots in ``schema`` (a schema.json's dict) whose
    every variant that can match them has no UR operand overlapping the root's field: the table
    _DESC_FIELDLESS_FORMS holds. A variant with no bit-91 part matches
    both values of it, so one that names a UR there keeps the field for both."""
    forms = collections.defaultdict(list)       # (opcode, bit 91 or None) -> has a UR at the field
    for v in schema["variants"].values():
        lsb = _desc_field_lsb(v.get("base_name"))
        if lsb is None:
            continue
        parts = {(p["start"], p["len"]): p["value"] for p in v["opcode_parts"]}
        has_ur = any(x["kind"].startswith("UR") and any(s < lsb + 6 and lsb < s + n for s, n in x.get("bits") or [])
                     for x in _operand_tree(v["operands"]))
        forms[(parts[(0, 12)], parts.get((91, 1)))].append(has_ur)
    out = set()
    for (op, b91), urs in forms.items():
        if b91 is None:
            continue
        if not any(urs) and not any(forms.get((op, None), [])):
            out.add((op, b91))
    return frozenset(out)


def hidden_desc_reads(arch, root, lo, hi):
    """('URn', 'URn+1') implicitly read on the hidden-descriptor arches, or ()."""
    if not arch or arch.rstrip("a") not in _HIDDEN_DESC_BASES:
        return ()
    if (lo & 0xFFF) in _DESC_NO_FIELD_OPCODES:
        return ()
    if (lo & 0xFFF, (hi >> 27) & 1) in _DESC_FIELDLESS_FORMS.get(arch.rstrip("a"), ()):
        return ()
    if root in _DESC_LO32_ROOTS:
        ur = (lo >> 32) & 0x3F
    elif root in _DESC_HI0_ROOTS:
        ur = hi & 0x3F
    else:
        return ()
    # measured on a patched sm_89 LDG: 61 reads UR61+UR62, 62 reads UR62 only
    # (its partner is URZ), 63 (URZ) reads none
    if ur >= 63:
        return ()
    if ur == 62:
        return ("UR62",)
    return ("UR%d" % ur, "UR%d" % (ur + 1))


class Stats:
    FIELDS = ("raw", "waw", "war", "issue", "stall_hist", "sb_wait", "sb_miss",
              "pipe_gap", "stall_root", "self_gap", "leader_stall", "errors")

    def __init__(self):
        for f in self.FIELDS:
            setattr(self, f, collections.Counter())
        self.n_inst = 0
        self.n_kernels = 0

    def merge(self, o):
        for f in self.FIELDS:
            getattr(self, f).update(getattr(o, f))
        self.n_inst += o.n_inst
        self.n_kernels += o.n_kernels


def _default_pipes(arch=None):
    'Resolve pipes.json (REARCHITECTURE.md E1).'
    here = os.path.dirname(os.path.abspath(__file__))
    cands = []
    if arch:
        # canonical arch (sm_100 -> sm_100a) so an alias finds its own catalog
        canon = sass_rw.ARCH_ALIAS.get(str(arch), str(arch))
        cands.append(os.path.join(here, "..", "..", "schemas", canon,
                                  "pipes.json"))
    cands += [
        os.path.join(rsi_paths.sched_data_dir(), "pipes.json"),
        os.path.join(here, "pipes.json"),
        os.path.join(here, "..", "..", "viewer", "pipes.json"),
    ]
    for c in cands:
        if os.path.exists(c):
            return c
    return cands[-1]


DEFAULT_PIPES = _default_pipes()


from contextlib import contextmanager
from contextvars import ContextVar
from types import SimpleNamespace

DEP_RESOURCE = ContextVar("analyze_deps_resource", default=None)


def _resource_state():
    owner = DEP_RESOURCE.get()
    return owner if owner is not None else sys.modules[__name__]


class DependencyResources:
    """Pipe catalog and text memos belonging to one classifier owner."""

    def __init__(self, pipes):
        self._state = SimpleNamespace(
            _PIPES={}, _PIPES_ARCH=None, _PIPES_MEASURED=frozenset(),
            _PIPES_SOURCE=None,
            _cache_gen=-1, cls_cache={}, _guess_texts=set(),
            _roles_cache={}, _refine_cache={}, _unknown_cache={})
        with self.activate():
            load_pipes(pipes)
            self.identity = self._state._PIPES_SOURCE

    @contextmanager
    def activate(self):
        token = DEP_RESOURCE.set(self._state)
        try:
            yield self
        finally:
            DEP_RESOURCE.reset(token)
