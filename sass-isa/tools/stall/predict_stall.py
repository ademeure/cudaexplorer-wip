#!/usr/bin/env python3
"""Predict the 4-bit stall field of every instruction, given the rest of the control word.

A greedy per-kernel timing walk: each issue waits for its pipe interval and for every
dependency the input's waits do not cover.

This module owns the per-call policy (call_policy), repair_schedule (stallwalk_native
ports it from here) and the floor tables' construction (the scheduler's fast-load key
hashes this file and its PARTS).  predict_kernel is in kernel_predict, the table lookups in
floor_queries, repair's helpers in repair_parts, the laws in stall_laws and the knobs in
stall_knobs.
"""

import bisect
import functools
import json
import os
import sys
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import artifact_io
import floor_shards
import input_identity
import silicon_rules
import unsafe_rows as _unsafe_rows
import verify_schedule as _vsl
from rsi_core import paths as rsi_paths
# Imported from here by code this module does not own: DEFAULT_PIPES (verify_barriers),
# CTRLISH and MIO (the frozen factory's alloc producer)
from analyze_deps import (  # noqa: F401
    DEFAULT_PIPES, kind_of as _kind, roles_cached, Units as _Units, war_reads)
from contract_guard import route_rows
from law_windows import xu_order_rows
from mine_floors_strict import full_sig, guard_only_reg, guard_reg_of, low_reg
from stall_knobs import (
    ARCH_ALIAS, FLOOR_MINSUP, LIFT_DOM, LIFT_MARGIN, LIFT_POLICY, NO_PF, NO_REPAIR,
    PF_TRACE, PF_TRACE_LOG, RISKY, WINQ, KNOB_ERRORS, check as _check_knobs)
from stall_reasons import ReasonLog
from stall_laws import (  # noqa: F401
    CTRLISH, MIO, PAIR_CLASS_CAPS, sb_law_pdest, sb_raw_law, sb_waw_law, war_kind)
from stall_floors import (
    async_read_rows, _dep_floor, earlier_horizon, earlier_reader_rows, earlier_war_cap,
    earlier_war_floor, _raw_floor)
from stall_laws import raise_to
from stall_paths import path_edges
from stall_rows import guard_may_skip, issue_floor_key, _native_mode, write_count
from floor_queries import (
    ExactFloorLookups, PairFloorLookups, root_minima, TableLookups)
import floor_queries
import repair_parts       # the walk's checkpoint helpers, read at call time (tests patch them)
from repair_parts import (
    absorb, fill_stages, record_absorbs, _repair_contract, _repair_loop_carried)
from sched_constraints import Infeasibility

#: The modules split out of this one (stall_laws holds PAIR_CLASS_CAPS): the Tables
#: fast-load key hashes them with this file (sass_sched.api), so an edit to one misses.
PARTS = ("stall_knobs", "stall_reasons", "stall_laws", "floor_queries", "repair_parts",
         "kernel_floors", "kernel_laws", "kernel_predict")

# The per-call policy defaults: call_policy overrides them, and the silicon_rules producers
# write CEILING and REASONS here.  Risky drops the quantile lift; exact_safe
# (EXACT_BASE) walks from the exact prediction and NOCAP also drops the unknown-pair
# estimates (CONSERVATIVE_SAFETY.md sec 10).
LIFT_OFF = NO_PF or RISKY
CEILING = (os.environ.get("SASS_SCHED_CEILING") or "safe").strip().lower()
if CEILING not in ("safe", "likely", "off"):
    KNOB_ERRORS.append("SASS_SCHED_CEILING must be safe, likely or off (got %r)" % CEILING)
EXACT_BASE = bool(os.environ.get("CONS_EXACT_BASE"))
NOCAP = bool(os.environ.get("CONS_NOCAP"))
FAST = False
# hardware mode spaces FP64 rows as nvidia_safe does: no 64-cycle throttle (kernel_predict)
NO_FP64_THROTTLE = False
# No fixed-latency read below the timing law's value for it (hardware_timing.law_floors,
# raise-only; on sm_120a FFMA -> ISETP and BMSK -> FADD at 4 read a stale register). LAW_CLAMP
# raises the floor chain's RAW floors, so every mode's fill and verify keep it. It is on by
# default, so a tool that builds its own Tables (fill_stalls, the miners, the audits) keeps it
# as the Scheduler does (NEXT-QUALITY U4); partial.py's law-off walk turns it off by name.
# LAW_BASE raises the exact prediction itself, for exact mode, which has no floor walk.
LAW_CLAMP = True
LAW_BASE = False
# unknown pairs take their pipe class's floor instead of the structural cap
PIPE_EXTRAP = os.environ.get("SASS_SCHED_NO_PIPE_EXTRAPOLATION") != "1"
# Stall reasons: every layer that proposes, raises or caps a stall records its value, so
# the binding reason is recoverable without re-simulating (STALL_REASONS=1).
REASONS = bool(os.environ.get("STALL_REASONS"))

# repair_schedule's knobs.  The speed paths (REPAIR_BATCH_DESIGN.md) are
# byte-identical either way; _REPAIR_PROBE is the tests' read-only hook,
# callable(event, info).
_REPAIR_ROUND_BUDGET = 2000
_REPAIR_PROBE = None
REPAIR_REUSE = os.environ.get("SASS_REPAIR_REUSE", "1") == "1"
REPAIR_RESUME_WALK = os.environ.get("SASS_REPAIR_RESUME_WALK", "1") == "1"
_RESUME_K = 64      # rows between two checkpoints of a pass
REPAIR_MEMO = os.environ.get("SASS_REPAIR_MEMO", "1") != "0"
_REPAIR_FORMS = True
# from ~150 registers a register-only pass cost about a full pass (chunk_00011 kernel 135)
_REG_PASS_MAX = 48

FIX_FSEL = os.environ.get("FIX_FSEL", "1") != "0"
# SAFEFIX=0 restores the pre-audit floor chain (no strict WAW/WAR tier, no
# rootmax/classmax fallbacks, the old floor artifacts).
SAFEFIX = os.environ.get("SAFEFIX", "1") != "0"


EXACT_FLOORS = os.environ.get("EXACT_FLOORS", "1") != "0"
FLOORS_FULL_DEFAULT = ("floors_full_v28.pkl" if SAFEFIX
                       else "floors_full_v10.pkl")
# The strict pin refines the sm_120a MOV.64 vector store. The full and strict
# tables both keep the A100 descriptor calibration. See DATA.md.
FLOORS_STRICT_PIN = "floors_strict_v22.pkl"
FLOORS_STRICT_DEFAULT = (os.environ.get("FLOORS_STRICT")
                         or (FLOORS_STRICT_PIN if SAFEFIX else "floors_strict.pkl"))
_REASON_PUBLISHED_SEQ = 0


REASON_LOG = ReasonLog()

# The last repair round-budget exhaustion (None when it converged), for callers that
# ignore stderr.
LAST_REPAIR_RESIDUAL = None

# A caller that swaps Tables methods for a call (progpatch's soundness gate) holds this lock, so
# concurrent swaps, from any thread or any loaded copy of the caller, cannot interleave.
TABLES_PATCH_LOCK = threading.Lock()


def _opq_form_key(ca, cq):
    """A row's consumer form for the opaque scans: rows with equal keys share one floor."""
    return (_memo_arg(ca), cq)


def consumer_forms(rows, r, regs_of, ca_of, cq):
    """The opaque scans' consumer forms of register ``r``: ``rows`` grouped by their
    floor argument tuple (``ca_of``) and cover token, as [(ca, token, [(row, place)])]."""
    byk = {}
    for c in dict.fromkeys(rows):
        ca, cqc = ca_of(c), None if cq is None else cq[c]
        ent = byk.setdefault(_opq_form_key(ca, cqc), (ca, cqc, []))
        ent[2].extend((c, q) for q, x in enumerate(regs_of(c)) if x == r)
    return list(byk.values())


def _opq_row(x):
    return x[0]


def _opq_order(x):
    return x[:4]


class _Unkeyed:
    """A memo key part that equals only itself: a guaranteed cache miss, never an alias."""
    __slots__ = ()


def _memo_arg(x):
    """A floor-call argument as a memo key part.  An exact Units compares by attributes
    too, since equal roles can carry different read positions (chunks_all/chunk_00134
    kernel 55), and an unsafe_rows.Pos by its rows too; any other type gets a fresh
    _Unkeyed, so the lookup misses."""
    t = type(x)
    if t is str or t is int or t is bool or x is None:
        return x
    if t is tuple:
        return tuple(_memo_arg(y) for y in x)
    if t is _Units:
        return (t, str.__str__(x),
                tuple(sorted((n, _memo_arg(v)) for n, v in x.__dict__.items())))
    if t is _unsafe_rows.Pos:
        # what a RAW read's law clamp reads (its descriptions, or its rows) is part of its
        # floor
        return (t, tuple(_memo_arg(y) for y in x), x.texts, x.law)
    if t is _unsafe_rows.Row:
        return x.key()
    return _Unkeyed()


def _memo_call(f):
    """``f`` (a floor chain's raw or dep, pure while the ledger is off), memoized."""
    memo = {}

    def g(*a, **k):
        key = (_memo_arg(a), tuple((n, _memo_arg(v)) for n, v in k.items()))
        v = memo.get(key, memo)
        if v is memo:
            v = memo[key] = f(*a, **k)
        return v
    return g


def _opq_open(d, law=None):
    """reg -> the snapshot's windows an opaque landing charges: the unscoreboarded ones,
    plus a law producer's scoreboarded ones."""
    out = {}
    for r, es in d.items():
        keep = tuple(e for e in es
                     if e[2] == 7 or (law is not None and law[e[4]]))
        if keep:
            out[r] = keep
    return out


def _floor_memo_key(e, r, c, clean, own):
    """Memo key for window ``e``'s floor at row ``c``: everything non-static the floor
    reads.  A scoreboarded law producer takes the law, hence e[2] == 7."""
    return (e[4], e[1], e[2] == 7, r, c, clean, own)


def _ckpts_upto(cks, j):
    """The checkpoints a raise at row ``j`` leaves valid: one at row k read preds[:k]."""
    return [c for c in cks if c[0] <= j]


def _walk_kept(resume, wnone, rlo):
    return resume and wnone and rlo is None


def _scan_resume_row(c):
    return c


def _opaque_resume(opq_at, okeys, ostop):
    """(k0, keys): k0 is the first opaque source the last scan cannot stand for."""
    keys, k0 = [], 0
    lim = min(ostop, len(okeys))
    while k0 < len(opq_at):
        keys.append(_opaque_scan_key(*opq_at[k0]))
        if k0 >= lim or keys[k0] != okeys[k0]:
            break
        k0 += 1
    return k0, keys


def _opaque_scan_key(o, snap):
    """What the opaque scan reads of one source's snapshot, with elapsed times: equal
    keys scan alike (REPAIR_BATCH_DESIGN.md "Option 1")."""
    t0 = snap[0]
    return (o,) + tuple(
        {r: tuple((t0 - e[0],) + tuple(e[1:]) for e in es)
         for r, es in d.items()}
        for d in (snap[1], snap[2], snap[3]))


def _bundle_path(name):
    return os.path.join(rsi_paths.sched_data_dir(), name)


# Per-process caches of Tables inputs: re-unpickling dominated cold passes. Each file's value is
# held under the sha256 of the bytes it was read from (input_identity), so a rewrite in place
# misses, and what is built from those values (the floor chains below) is memoized on the very
# objects it was built from. Read-only by contract; Tables shallow-copies the slices it fixes up.
_PICKLE_CACHE = {}
_JSON_CACHE = {}
_BRA_CACHE = {}
_BUILT = {}


def _load_pickle_cached(path):
    from floor_bounds import track_floors
    return input_identity.cached_pickle(_PICKLE_CACHE, path, transform=track_floors)


def _load_json_cached(path, loud=False):
    # loud: read through the .zst alias and fail on a missing tier, since a weaker floor tier
    # rots the never-under-stall guarantee
    return input_identity.cached(_JSON_CACHE, path, json.loads, resolve=loud)


def _built_from(name, build, *inputs):
    """``build(*inputs)``, memoized on the input objects themselves: the loaders above return a
    new object for a rewritten file, so it misses, and a chain never outlives the floors it was
    built from. The entry holds its inputs, so their ids stay theirs."""
    k = (name,) + tuple(map(id, inputs))
    hit = _BUILT.get(k)
    if hit is None:
        hit = _BUILT[k] = (inputs, build(*inputs))
    return hit[1]


class Tables(TableLookups):
    _warned_exact_floors = False

    def __init__(self, path, arch, conservative=False, floors=None,
                 floors_full=None, floors_strict=None, ctx_floors=None,
                 pred_floors=None, bra_rules=None, floors_calib=None):
        _check_knobs()
        t = _load_json_cached(path)
        # a native table always wins; ARCH_ALIAS covers older nvdisasm spellings
        requested_arch = arch
        if requested_arch not in t["raw_pair"]:
            arch = ARCH_ALIAS.get(requested_arch, requested_arch)
        if arch not in t["raw_pair"]:
            arch = min((alias for alias, canonical in ARCH_ALIAS.items()
                        if canonical == requested_arch and alias in t["raw_pair"]), default=arch)
        if arch not in t["raw_pair"]:
            raise ValueError(
                f"unknown arch {arch!r}: no mined tables (known: "
                f"{sorted(t['raw_pair'])}; aliases: {sorted(ARCH_ALIAS)})")
        self.arch = arch
        self.conservative = conservative
        self._path = path  # conservative mode builds its exact twin from it
        # shallow copies: the fixups below mutate them and the json is shared
        for f in ("raw_pair", "raw_prod", "waw_pair", "waw_prod", "war_pair", "war_prod",
                  "pipe_interval", "fixed_stall"):
            setattr(self, f, dict(t[f].get(arch, {})))
        for f in ("raw_sparse", "self_interval", "min_after", "min_after_root", "issue_pair"):
            setattr(self, f, dict(t.get(f, {}).get(arch, {})))
        self.bump = {}
        self._fix_mined(arch)
        self._bra_path = bra_rules if bra_rules is not None \
            else _bundle_path("bra_rules.json")
        self.bra_rules = load_bra_rules(self._bra_path)
        self.floors = {}
        self.floors_full = None  # {'raw': {(a,pk,kind,ck): m}, 'waw', 'war'}
        self.pair_floors = None  # the SAFEFIX repair+verify chain (PairFloors)
        self.exact_floors = None  # exact-tier evidence floors (ExactFloors)
        ffp = floors_full if floors_full is not None else _bundle_path(FLOORS_FULL_DEFAULT)
        fsp = floors_strict if floors_strict is not None else _bundle_path(FLOORS_STRICT_DEFAULT)
        # conservative mode and the exact tier record the floor paths they read
        self._floors_full_path, self._floors_strict_path = (
            (ffp, fsp) if conservative or EXACT_FLOORS else (None, None))
        if conservative:
            # Every floor tier is load-bearing for never-under-stall, so each load fails
            # loud.  Joint stall+yield mode passes its own pred_floors.
            if pred_floors is None:
                # an absolute PRED_FLOORS stands as is
                pred_floors = _bundle_path(os.environ.get("PRED_FLOORS", "pred_floors.pkl"))
            self.floors = _load_json_cached(
                floors if floors is not None
                else _bundle_path("floors_v10.json"), loud=True).get(arch, {})
            self.floors_full = _load_pickle_cached(ffp)
            self.floors_strict = _load_pickle_cached(fsp)
            self.ctx_floors = _load_pickle_cached(
                ctx_floors if ctx_floors is not None else _bundle_path("context_floors_q.pkl"))
            # loaded at use (verification never reads quantile floors); a missing input
            # still refuses construction
            if not floor_shards.slices_only(pred_floors):
                artifact_io.resolve(pred_floors).stat()
            self._pred_floors_path = os.path.abspath(os.path.expanduser(pred_floors))
            self._pred_floors_stamp = floor_shards.floor_stamp(self._pred_floors_path, self.arch)
            if SAFEFIX:
                # the chain of the very floors these Tables hold, never of an older read
                self.pair_floors = pair_floors_of(self.floors_full, self.floors_strict,
                                                  floors_calib)
        elif EXACT_FLOORS:
            # stall_fuzz P0.  Absent, exact mode degrades loudly to the floor-less tier:
            # the hermetic API keeps it constructible and the sass_sched write path
            # fail-closes.
            if artifact_io.exists(ffp) and artifact_io.exists(fsp):
                self.exact_floors = _exact_floors_cached(ffp, fsp)
            elif not Tables._warned_exact_floors:
                Tables._warned_exact_floors = True
                floor_shards.diagnostic_write(
                    "predict_stall: EXACT-mode evidence floors unavailable "
                    "(%s / %s) — exact predictions fall back to the pre-P0 "
                    "floor-less tier, measured 12%% wrong-result schedules "
                    "on silicon when written (analysis/stall_fuzz)\n"
                    % (ffp, fsp))

    def _fix_mined(self, arch):
        """Per-arch fixes of mined table entries that silicon or the corpus audits refuted."""
        if FIX_FSEL and arch == "sm_100a":
            # corpus-polluted: the 12.9.90 mode is 6 (trainB 408/448), and a charge of 8
            # measured non-binding on 7.4M instructions
            for _k in list(self.raw_pair):
                if ("FSEL|" in _k and "FMNMX" in _k and "FMNMX3" not in _k
                        and self.raw_pair[_k] > 6):
                    self.raw_pair[_k] = 6
        if arch == "sm_100a":
            # corpus MUFU|MUFU=8 is a compiler-version artefact; hardware allows 1
            self.self_interval["MUFU"] = 1
            self.issue_pair["MUFU|MUFU"] = 1
            # waw entries above 13 are convention gaps mis-attributed to WAW
            self.waw_pair = {k: v for k, v in self.waw_pair.items() if v <= 13}
            # 897 val2 + 854 trainB obs, min 7
            self.waw_pair.setdefault("UIADD3|VOTEU", 7)
            # 10.9k/12.2k trainB no-wait obs; without them every ULEA before an arrive
            # over-stalls
            self.raw_pair.setdefault("ULEA|UR|SYNCS", 9)
            self.raw_pair.setdefault("ULEA|UR|SYNCS.64", 12)
        if arch in ("sm_100a", "sm_103a"):
            # zero observations below across val2/trainB/trainC and the 13.3 corpus;
            # wait-crossing pollution mined them low
            for kk, mv in (("FADD2|SHFL", 5), ("FMNMX|FADD", 5),
                           ("VIADDMNMX|IMAD", 5), ("PRMT|IMAD", 5)):
                if self.raw_pair.get(kk, 0) < mv:
                    self.raw_pair[kk] = mv
            # 3,448 spans, zero below; classify keys LDG.E.64 as "LDG.64"
            for kk in ("IADD3|LDG", "IMAD|LDG", "IADD3|LDG.64",
                       "IMAD|LDG.64", "IADD3|LDG.128", "IMAD|LDG.128"):
                if self.waw_pair.get(kk, 0) < 6:
                    self.waw_pair[kk] = 6
        if arch == "sm_120a":
            # the uniform pipe is full rate; the mined 2 was stall-train rows
            self.self_interval["UIADD3"] = 1
        # uniform constant loads use another pipe than LDC
        self.issue_pair.pop("LDC|LDCU", None)
        # MUFU.RCP fixup VIADD -> F2I* = 6.  On sm_100a/103a the 6 is the XU cadence (its
        # own laws), not a VIADD latency (audit V14: 532/7,314 pairs below 6 on sm_103a).
        xu = arch in ("sm_100a", "sm_103a")
        for k in list(self.raw_pair):
            if k.startswith("VIADD|F2I"):
                self.raw_pair[k] = 4 if xu else max(self.raw_pair[k], 6)
        self.raw_pair.setdefault("VIADD|F2I", 4 if xu else 6)
        self.raw_pair.setdefault("VIADD|F2IP", 4 if xu else 6)

    @functools.cached_property
    def pred_floors(self):
        path = getattr(self, "_pred_floors_path", None)
        if path is None:
            return None
        # the stamp of the bytes read must be the one the tables were built against
        with artifact_io.gc_disabled():
            return floor_shards.load_sharded(path, self.arch, expect=self._pred_floors_stamp)

    def load_bump(self, path):
        b = input_identity.cached(_JSON_CACHE, path, json.loads)
        self.bump = {k: v for k, v in b.get(self.arch, {}).items()}


#: BF8 leaf features that read the register allocator's choices, not timing
_BRA_REGISTER_FEATURES = frozenset(("rzone", "rpar"))


def load_bra_rules(path):
    """BRA decision-tree rules (mined idiom leaves, >= 90% precision); missing, they do not
    fire, with one warning per path.  A rule keyed on a register number (rzone, rpar) is
    dropped unless it forces BF6's 6 (kernel_floors: only a 6 forces), so the next rule or
    BF6 decides: raise-only.  Memoized per file version
    (input_identity.cached)."""
    return input_identity.cached(_BRA_CACHE, path, lambda raw: _bra_rules_from(path, raw),
                                 missing=True)


def _bra_rules_from(path, raw):
    if raw is not None:
        rules = json.loads(raw)
        return {a: [r for r in rs if r.get("dec") == 6 or not any(
                    c[0] in _BRA_REGISTER_FEATURES for c in r.get("conds", ()))]
                if isinstance(rs, list) else rs for a, rs in rules.items()}
    floor_shards.diagnostic_write(f"predict_stall: optional bra_rules.json missing at {path}; "
                                  "BRA decision rules disabled\n")
    return None


def classmax_of(floors):
    """The unknown-pair classmax of strict ``floors`` ({cls: {key: (floor, ...)}}): per class,
    the largest strict floor per cell (arch, producer root, and for RAW the role kind), clamped
    to the class cap. PairFloors builds its classmax with this, and floor_classes compares two
    tables' classmax with it, so the two cannot disagree."""
    out = {}
    for cls, cap in PAIR_CLASS_CAPS.items():
        d = out[cls] = {}
        for key, v in (floors.get(cls) or {}).items():
            m = v[0] if v[0] < cap else cap
            ck = (key[0], key[1].split(".", 1)[0]) + ((key[2],) if cls == "raw" else ())
            if m > d.get(ck, 0):
                d[ck] = m
    return out


def with_classmax_min(classmax, classmax_min):
    """``classmax`` with each cell raised to at least its value in ``classmax_min`` ({cls:
    {cell: value}}, a strict table's "classmax_min" section), adding a listed cell it lacks.
    floor_classes --classmax-min-from writes the section where a lowered key took its cell's
    maximum down with it, so an unknown pair of that cell keeps the older, evidenced estimate."""
    out = {c: dict(d) for c, d in classmax.items()}
    for cls, cells in (classmax_min or {}).items():
        d = out.setdefault(cls, {})
        for cell, v in cells.items():
            if v > d.get(cell, 0):
                d[cell] = v
    return out


class PairFloors(PairFloorLookups):
    """The SAFEFIX per-pair floor chain shared by repair_schedule, verify_kernel and the
    external verifiers, so every hazard verification finds repair can fix.  Per dependency:
    the pooled floor, raised by the strict full-sig floor (RAW keys carry the operand role:
    guard reads gate at issue); for an unknown pair the fp64 law, rootmax, classmax or the
    structural cap, standing down only on a window covered by a same-pipe wait; then the
    optional calibration overlay, which only lowers."""

    __slots__ = ("full", "full_n", "strict", "rootmax", "classmax", "classcap",
                 "classcap_full", "classcap_ceil", "classcap_full_ceil",
                 "calib", "prod_lat", "prod_lat_root", "reference",
                 "role_floors", "war_role_falls", "war_role_falls_def", "_war_role_index", "dep_class", "base", "figures", "filled",
                 "hardware_falls", "pipe_pooled", "_last_src")

    _grandfathered = False

    def __init__(self, floors_full, floors_strict, calib=None):
        self._last_src = None   # the provenance of the last raw()/dep() value
        # A v7+ strict artifact missing a B1 table is truncated, not legacy: the flat caps
        # would re-open the dormancy B1 closed.
        if floors_strict.get("version", 0) >= 7:
            missing = [t for t in ("classcap", "classcap_full",
                                   "classcap_ceil", "classcap_full_ceil",
                                   "prod_lat")
                       if t not in floors_strict]
            if missing:
                raise ValueError(
                    "floors_strict artifact (version %s) is missing B1 cap "
                    "tables %s — truncated/mis-mined; re-mine or point "
                    "FLOORS_STRICT at a valid artifact"
                    % (floors_strict.get("version"), missing))
            # An artifact stamped bind_filter=False carries the slack-inflated MAX; the
            # shipped v7 predates the stamp and is grandfathered with a warning.
            bf = floors_strict.get("bind_filter")
            if bf is False:
                raise ValueError(
                    "floors_strict artifact (version %s) was mined with "
                    "BIND_FILTER=0 (bind_filter=False) — its unknown-pair caps "
                    "are the legacy slack-inflated MAX, not the B1 de-slacked "
                    "percentile; re-mine with BIND_FILTER=1 or point "
                    "FLOORS_STRICT at a binding-filtered artifact"
                    % floors_strict.get("version"))
            if bf is None and not PairFloors._grandfathered:
                PairFloors._grandfathered = True
                floor_shards.diagnostic_write(
                    "predict_stall: floors_strict v%s predates the "
                    "bind_filter provenance stamp — assuming BIND_FILTER=1 "
                    "(the shipped v7); a NON-shipped absent-stamp artifact may "
                    "instead carry the legacy slack-inflated caps, so re-mine "
                    "to stamp provenance and be certain.\n"
                    % floors_strict.get("version"))
        self.full = {c: floors_full[c] for c in PAIR_CLASS_CAPS}
        ns = (floors_full.get("_meta") or {}).get("n") or {}
        self.full_n = {c: (ns.get(c) or {}) for c in PAIR_CLASS_CAPS}
        fs = floors_strict["floors"]
        self.strict = {c: fs[c] for c in PAIR_CLASS_CAPS}
        self.war_role_falls = floors_strict.get("war_role_falls")
        self.war_role_falls_def = floors_strict.get("war_role_falls_def")
        self.rootmax = {c: floors_strict["rootmax"][c]
                        for c in PAIR_CLASS_CAPS}
        # B1 unknown-pair ceiling; None on v3 artifacts, which keep the flat caps
        for name in ("classcap", "classcap_full", "classcap_ceil", "classcap_full_ceil"):
            tab = floors_strict.get(name)
            setattr(self, name, None if tab is None else {
                c: tab[c] if name == "classcap" else tab.get(c, {}) for c in PAIR_CLASS_CAPS})
        # an unknown pair's estimate below rootmax; a "classmax_min" section raises its cells
        # (with_classmax_min), here and in the base tables below, which bound every lookup
        cm_min = floors_strict.get("classmax_min")
        from floor_bounds import FloorTable
        self.classmax = {c: FloorTable(d) for c, d in
                         with_classmax_min(classmax_of(fs), cm_min).items()}
        self.calib = calib
        # NVIDIA's minimum for a WAR or WAW into a load, by (cls, arch, the first party's
        # pipe, the load's opcode); a WAW whose load also reads the register is its own class,
        # and an unknown pair takes the larger of the two (floor_queries._dep_class)
        self.dep_class = None
        dc = floors_strict.get("dep_classes")
        if dc:
            self.dep_class = {}
            for (cls, a, pipe, root, _reads), v in dc.items():
                k = (cls, a, pipe, root)
                self.dep_class[k] = max(self.dep_class.get(k, v[0]), v[0])
            self.dep_class = FloorTable(self.dep_class)
        # Rows lowered by instruction class ship with the tables they were lowered from ("base")
        # and each read's own figure ("figures"). No lookup may end below both.
        self.base = self.figures = None
        self.hardware_falls = {}
        b, fg = floors_strict.get("base"), floors_strict.get("figures")
        if b is not None or fg is not None:
            if not isinstance(b, dict) or not isinstance(fg, dict) or set(fg) != {
                    "raw", "raw_pos", "war", "waw"}:
                raise ValueError("floors_strict: a class-lowered table carries no base tables "
                                 "or read figures, so no lookup of it could be bounded: rebuild "
                                 "it with this floor_classes.py")
            self.base = PairFloors(b["full"], b["strict"], calib)
            # the base's own section where floor_classes wrote one (held at the older table's
            # base, which bounded the older table's lookups), else the table's
            cm_base = floors_strict.get("classmax_min_base", cm_min)
            if cm_base:
                self.base.classmax = {c: FloorTable(d) for c, d in
                                      with_classmax_min(self.base.classmax, cm_base).items()}
            self.figures = fg
            self.hardware_falls = {}
        # the producer roots each pipe class pools (floor_classes.pipe_pooled): only for those
        # may a pipe class lower a root-wide estimate (floor_queries._pipe_pooled)
        pp = floors_strict.get("pipe_pooled")
        self.pipe_pooled = None if pp is None else frozenset(tuple(x) for x in pp)
        # floor_classes' rows for thin keys, admitted only where they lower a clean window's
        # estimate outside nocap, so the chain reads them only there (floor_queries)
        self.filled = floors_strict.get("filled")
        # prod_lat (strict v5+): result-ready latency, a hard floor on any RAW consumer
        self.prod_lat = floors_strict.get("prod_lat")
        self.prod_lat_root = FloorTable(root_minima(self.prod_lat)) if self.prod_lat else None
        # partial-fill's reference overlay: clean-window minima from one reference
        # kernel's own words, used for unknown pairs before the class cap
        self.reference = None
        # record-only role-split WAR / WAW twins (role_floor() is the audit read)
        rf = floors_strict.get("role_floors")
        self.role_floors = ({c: rf.get(c) or {} for c in ("war", "waw")}
                            if rf is not None else None)

    @classmethod
    def load(cls, floors_full=None, floors_strict=None, calib=None):
        """Bundle-resolved load.  The calibration overlay is the only optional artifact:
        it can only lower values."""
        ff = _load_pickle_cached(
            floors_full or _bundle_path(FLOORS_FULL_DEFAULT))
        st = _checked_strict(_load_pickle_cached(
            floors_strict or _bundle_path(FLOORS_STRICT_DEFAULT)))
        cb = None
        cp = _calib_path(calib)
        if cp:
            cb = _load_pickle_cached(cp)
            _say_calib(cp)
        return cls(ff, st, cb)


def _checked_strict(st):
    if SAFEFIX and not os.environ.get("FLOORS_STRICT") \
            and st.get("version", 0) < 7:
        # a missing version stamp means truncation, which degraded every cap to flat
        raise ValueError(
            "floors_strict artifact reports version %r (<7) on the "
            "DEFAULT path — the shipped default is v7; refusing the "
            "silent flat-cap degradation.  For a deliberate legacy A/B "
            "set FLOORS_STRICT explicitly." % st.get("version"))
    return st


def _calib_path(calib):
    """The calibration overlay asked for (None: FLOORS_CALIB) when present, else None.
    Opt-in: floors_calib_v1 lowers and was fit on validate pools (DATA.md)."""
    cp = calib if calib is not None else os.environ.get("FLOORS_CALIB")
    if cp:
        cp = _bundle_path(cp)   # an absolute path stands as is
        if artifact_io.exists(cp):
            return cp
    return None


def _say_calib(cp):
    floor_shards.diagnostic_write(
        "predict_stall: CALIB overlay ACTIVE (%s) — a gated "
        "LOWERING tier (estimate tiers only)\n" % cp)


def pair_floors_of(floors_full, floors_strict, calib=None):
    """The PairFloors chain of floors already loaded, one per tuple of loaded objects (the
    classmax build walks ~65k strict keys), so a Tables' chain is always of its own floors.
    ``calib``: the overlay's path, None for FLOORS_CALIB."""
    _checked_strict(floors_strict)
    cp = _calib_path(calib)

    def build(ff, st, cb):
        if cb is not None:
            _say_calib(cp)
        return PairFloors(ff, st, cb)
    return _built_from("PairFloors", build, floors_full, floors_strict,
                       _load_pickle_cached(cp) if cp else None)


def _pair_floors_cached(ffp, fsp, cbp=None):
    """pair_floors_of the floor files at these paths, as they read now."""
    return pair_floors_of(_load_pickle_cached(ffp), _load_pickle_cached(fsp), cbp)


class ExactFloors(ExactFloorLookups):
    """Exact-mode evidence floors: pooled and strict per-pair minima and prod_lat, none of
    PairFloors' cap tiers.  Exact schedules below them were wrong on silicon 12% of the
    time."""

    __slots__ = ("full_raw", "strict_raw", "prod_lat", "prod_root", "hardware_falls", "refreshed")

    def __init__(self, floors_full, floors_strict):
        self.full_raw = floors_full.get("raw", {})
        self.strict_raw = floors_strict.get("floors", {}).get("raw", {})
        self.prod_lat = floors_strict.get("prod_lat") or {}
        self.prod_root = root_minima(self.prod_lat)
        self.hardware_falls = {}
        self.refreshed = floor_queries.refreshed_reads(floors_strict)


def _exact_floors_cached(ffp, fsp):
    """ExactFloors of the floor files at these paths as they read now, one per loaded objects."""
    return _built_from("ExactFloors", ExactFloors, _load_pickle_cached(ffp),
                       _load_pickle_cached(fsp))


def _quantile_lift(tbl, texts, preds, ctrls, pe):
    """repair_schedule's layer 1: raise each stall to NVIDIA's emitted-stall quantile for
    its context, in place.  Returns the rows' full sigs."""
    from mine_pred_floors import wait_slack_bucket, yld_vec  # it imports this module
    if PF_TRACE:
        del PF_TRACE_LOG[:]
    a, n0 = tbl.arch, len(preds)
    # spin-poll windows [-4, +14] around each PHASECHK
    in_win = bytearray(n0)
    if WINQ:
        for wi in range(n0):
            if "PHASECHK" in texts[wi]:
                lo, hi = max(0, wi - 4), min(n0, wi + 15)
                in_win[lo:hi] = b"\x01" * (hi - lo)
    fsigs0 = [full_sig(t) for t in texts]
    roots0 = [s.split(".", 1)[0] for s in fsigs0]
    preds0 = list(preds)  # slack reads the pre-lift preds, as mining does
    trf = bytearray(1 if t_.startswith(("@!PT", "@!UPT UIADD3 URZ")) else 0 for t_ in texts)

    def real(k, step):      # the nearest row from k on that is not a train filler
        while 0 <= k < n0 and trf[k]:
            k += step
        return k
    pf = getattr(tbl, "pred_floors", None)
    for i in range(n0):
        yld0 = ctrls[i][1]
        j, p_ = real(i + 1, 1), real(i - 1, -1)
        j2_, p2_ = real(j + 1, 1), real(p_ - 1, -1)
        wide_ = ".64" in fsigs0[i] or "WIDE" in fsigs0[i] or \
            "128" in fsigs0[i] or "x2" in texts[i] or "x4" in texts[i]
        key11 = (a, fsigs0[i], yld0, ctrls[i][2] != 7, ctrls[i][3] != 7, ctrls[i][4] != 0,
                 roots0[j] if j < n0 else "END", roots0[p_] if p_ >= 0 else "BEG", wide_,
                 roots0[j2_] if j2_ < n0 else "END", roots0[p2_] if p2_ >= 0 else "BEG")
        key = key11 + (yld_vec(ctrls, i, n0), wait_slack_bucket(ctrls, preds0, i, n0))
        q, qtier = None, -1
        if pf is not None:
            # support-gated backoff: the finest tier with enough samples, else the finest
            # available, else a 2-cycle margin
            ckey = (key[0], key[1].split(".", 1)[0]) + key[2:7]
            tiers = (pf["predq"].get((key, preds[i])), pf["cellq"].get(key),
                     pf.get("pred11q", {}).get((key11, preds[i])),
                     pf.get("cell11q", {}).get(key11), pf.get("midq", {}).get(key[:9]),
                     pf.get("coarseq", {}).get(ckey))
            q, qtier = next(((c[0], ti) for ti, c in enumerate(tiers)
                             if c is not None and c[1] >= FLOOR_MINSUP), (None, -1))
            if q is None:
                q, qtier = next(((c[0], 10 + ti) for ti, c in enumerate(tiers)
                                 if c is not None), (preds[i] + 2, 16))
        else:
            got = tbl.ctx_floors.get(key)
            if got is not None:
                q, qtier = got[2] if len(got) > 2 else got[0], 17
        if q is None or preds[i] >= q:
            continue
        # no margin: a hand audit found the old +2 covered pad-placement artefacts and
        # over-stalled never-mined families
        new = min(q + LIFT_MARGIN, 11 if yld0 == 1 else 15)
        # coarse tiers pool heterogeneous contexts and mostly land on sites the exact twin
        # already gets right
        if qtier in (3, 4, 5) and LIFT_POLICY != "stock":
            c = tiers[qtier]
            if c is not None and len(c) >= 5:
                if LIFT_POLICY == "skipdomeps" and pe is not None and pe[i] == c[3] \
                        and c[4] >= LIFT_DOM * c[1]:
                    continue  # the exact twin sits on a dominant mode
                new = min(new, max(c[2], preds[i]))
        # NVIDIA paces spin-poll windows tighter than the pooled quantiles
        if WINQ and qtier in (4, 5) and in_win[i]:
            wt = pf.get("winmidq" if qtier == 4 else "wincoarseq")
            wg = wt.get(key[:9] if qtier == 4 else ckey) if wt else None
            if wg is not None and wg[1] >= 20:
                new = min(new, max(wg[0], preds[i]))
        pre_lift = preds[i]
        preds[i] = max(new, pre_lift)
        if PF_TRACE and preds[i] > pre_lift:
            PF_TRACE_LOG.append((i, qtier, pre_lift, preds[i]))
        if _call_state().REASONS:
            _call_state().REASON_LOG.add(
                i, "lift", new, kind="RAISE", applied=(new > pre_lift),
                cause={"tier": qtier, "q": q, "pre": pre_lift, "root": roots0[i]},
                note="emitted-stall quantile (tier %d)" % qtier)
    return fsigs0


def repair_schedule(tbl, texts, his, preds, metas, ctrls, pe=None,
                    addrs=None, constraints=None, lift=True):
    """Conservative-mode post-pass: raise stalls, within per-slot yield caps, until no
    dependency is spaced tighter than NVIDIA's tightest spacing for the pair.

    Under ``constraints`` a pinned stall is never raised, and a window whose only slack
    is pinned is recorded on ``constraints.infeasibilities``.  ``lift=False`` skips the
    quantile lift."""
    _call_state().LAST_REPAIR_RESIDUAL = None
    ff = tbl.floors_full
    if not ff:
        return preds
    a = tbl.arch
    # Layer 1, the context-floor lift.  Not under constraints: the free pass already
    # lifted the free slots, and re-running it would raise pinned stalls.
    lifting = (lift and getattr(tbl, "ctx_floors", None) and not _call_state().LIFT_OFF
               and constraints is None)
    if lifting:
        tbl._fsig_cache = _quantile_lift(tbl, texts, preds, ctrls, pe)
    if NO_REPAIR:
        return preds
    if not lifting:
        tbl._fsig_cache = [full_sig(t) for t in texts]
    fsc = tbl._fsig_cache
    _pfl = getattr(tbl, "pair_floors", None)  # the SAFEFIX chain; None is legacy
    _unsafe = getattr(_pfl, "unsafe", None)
    _base = getattr(_pfl, "inner", _pfl)
    fsr_get = None
    # Law producers' windows are floored whatever the scoreboard
    from sass_sched.barriers import raw_law_producer, waw_law_producer
    rawnb = [raw_law_producer(a, m[3]) for m in metas]
    wawnb = [waw_law_producer(a, m[3]) for m in metas]
    lawnb = [x or y for x, y in zip(rawnb, wawnb)]
    # The path edges, as verify_schedule.  Without addresses every
    # branch is opaque.
    _pe = path_edges(metas, texts, addrs)
    _wregs = _pfl is not None and getattr(_pfl, "waw_regs", False)
    roles = [roles_cached(t) for t in texts]
    war_roles = _pfl.war_read_roles(a, fsc, roles) if getattr(_pfl, "war_role_falls", None) else {}
    # the registers each row reads asynchronously (== verify_kernel)
    asy = async_read_rows(texts, roles)
    gds = [guard_reg_of(t) for t in texts]
    gonly = [guard_only_reg(t) for t in texts]     # the guard-read WAR's rows (war_kind)
    if _pfl is not None:
        pfl_raw, pfl_dep = _pfl.raw, _pfl.dep
        cq, cqs, crq, crqs, crqr, crqg, nosb, cwr, cwo = _vsl.cover_tokens(a, texts, metas)
        _xrd, _xor = xu_order_rows(a, texts)
    else:
        # no chain: the pooled floors raised by the silicon laws
        _fstrict = getattr(tbl, "floors_strict", None)
        fsr_get = _fstrict["floors"]["raw"].get if _fstrict else None
    # only a write that always runs ends another write's window or drops a reader
    _unguarded = [not guard_may_skip(tx) for tx in texts]
    _reenter, _runs, _until = _vsl.reach_rules(_vsl.reach_for(_pe.je))   # shared by every round
    e_late, e_bind, e_grd = earlier_reader_rows(a, metas, texts)
    e_cap = earlier_war_cap()
    _hz = earlier_horizon(a, e_cap)
    n = len(preds)
    caps = [11 if ctrls[i][1] == 1 else 15 for i in range(n)]
    # a widening producer's low half forwards first, so the reference floor keys on it
    low_w = [low_reg(m[1]) for m in metas]
    _ifp = silicon_rules.issue_floor_producers(a)
    _ift = {k: silicon_rules.issue_floors(a, k) for k in _ifp}
    from verify_schedule import ISSUE_FLOOR_BREAKS as _if_breaks
    _prod_key = [issue_floor_key(texts[i], metas[i][3], _ifp) for i in range(n)]
    skipped = set()  # saturated windows (producer, consumer, route)
    # The walk's state, reset in place each pass (the closures hold these objects):
    # verify_kernel's layout without the record sig.
    last_w = {}
    last_r = {}
    # reg -> earlier unscoreboarded readers some path reaches the current row from
    # without an unguarded write; every overwrite checks each (verify's prior_r).
    # A reader past the horizon (_hz) is dropped; _sup holds the latest readers an
    # always-run write dropped.
    prior_r = {}
    _sup = {}
    last_set = [-1] * 6   # scoreboard b -> its most recent SET row
    last_set_q = [None] * 6  # that setter's cover token (None: read barrier, guarded,
    #                          or no in-order cover)
    last_set_rq = [None] * 6  # its read-queue token (a WAR cover)
    last_set_t = [0] * 6  # its issue time
    sets = (last_set, last_set_t, last_set_q, last_set_rq)     # wait_keys' order
    # issue floors (BAR.SYNC successors, MUFU 64H helpers, ...): active producers ->
    # (row, issue time, table)
    act_if = {}
    # what a checkpoint saves of the walk, in its tuple's order
    _state = (last_w, last_r, prior_r, _sup, last_set, last_set_q, last_set_rq, last_set_t,
              act_if)
    t = i = 0

    def _load(vals):
        for x, v in zip(_state, vals):
            if type(x) is dict:
                x.clear()
                x.update(v)
            else:
                x[:] = v

    # verify_schedule's cover tests (B2, S7); none without a chain
    _covered, _war_cover = (None, None) if _pfl is None else _vsl.cover_rules(
        sets, _runs, ctrls, crq, crqg, cwr, cwo)

    def _war_clean(e, c, mask):
        # A cover of the latest reader covers no earlier one
        p = e[4]
        return _pfl is None or not (
            c < e[3] or _war_cover(mask, p, t - e[0], t, i)
            or (cq[p] is not None and cq[c] == cq[p]) or _vsl.xu_ordered(_xrd, _xor, _runs, p, c))

    # the timing law the clamp answers each RAW read from, by the read's descriptions of its two
    # rows: one law object for the whole call
    _lawf = None
    if _pfl is not None and getattr(_pfl, "position_aware", False) and _call_state().LAW_CLAMP:
        import hardware_timing
        _lawf = hardware_timing.law_floors(a)

    fixed_raw = floor_queries.prepare_fixed_raw(
        a, _unsafe_rows, _lawf, _unsafe, with_position=True, repair=True)

    def _ldesc(c, r, side):
        return None if _lawf is None else _lawf.describe(texts[c], r, side)





    def _raw_ca(r, c):
        kind = _kind(r)
        if kind in ("R", "UR"):
            kr = kind
        elif r == gds[c]:
            kr = kind + (".G" if r == gonly[c] else ".GD")
        else:
            kr = kind + ".D"
        return (metas[c][2], kr, fsc[c], roles[c][1].get(r, "?-1h0"), _ldesc(c, r, "c"),
                _unsafe_rows.Row((roles[c], texts[c])) if _unsafe is not None else None)

    def _raw_pa(e, r):
        p = e[4]
        return (e[1], e[2] != 7, fsc[p], roles[p][0].get(r, "d-1h0"),
                0 if (low_w[p] is None or r == low_w[p]) else 1, _ldesc(p, r, "p"),
                sb_law_pdest(texts[p], r) if e[2] != 7 else None,
                _unsafe_rows.Row((roles[p], texts[p], r)) if _unsafe is not None else None)

    def _raw_from(pa, kind, ca, clean, fr=None):
        if pa[1]:     # scoreboard RAW is answered even for a covered window
            if ca[1].endswith(".GD"):
                kd_ = ca[1][:-3]
                return raise_to(sb_raw_law(a, pa[2], ca[2], kd_ + ".G", pa[6]),
                                sb_raw_law(a, pa[2], ca[2], kd_ + ".D", pa[6]))
            return sb_raw_law(a, pa[2], ca[2], ca[1], pa[6])
        if _pfl is not None:
            return fixed_raw(fr or pfl_raw, pa, kind, ca, clean)
        psk, _law, pfs, ppos, _half, _pdesc, _pdest, _pun = pa
        ck, _kr, cfs, cpos, _cdesc, _cun = ca
        pos = (ppos, cpos)
        # verify's no-chain floor, one function so no law goes missing
        sm_ = fsr_get((a, pfs, kind, cfs)) if fsr_get is not None \
            else None
        return _raw_floor(ff, a, psk, kind, ck, pos, pfs, cfs,
                                 None if sm_ is None else sm_[0])

    def _raw_m(e, r, c, clean, fr=None):
        return _raw_from(_raw_pa(e, r), _kind(r), _raw_ca(r, c), clean, fr)

    def _dep_ca(cls, r, c):
        return (metas[c][2], fsc[c],
                write_count(metas[c][1], r)
                if cls == "waw" and _wregs else None,
                _unsafe_rows.Row((roles[c], texts[c])) if _unsafe is not None else None)

    def _dep_pa(cls, e, r):
        p = e[4]
        return (e[1], fsc[p],
                (0 if (low_w[p] is None or r == low_w[p]) else 1)
                if cls == "waw" else 0,
                write_count(metas[p][1], r)
                if cls == "waw" and _wregs else None,
                cls == "waw" and e[2] != 7,
                cls == "war" and r in asy[p],
                war_roles.get((p, r)) if war_roles and cls == "war" else None,
                _unsafe_rows.Row((roles[p], texts[p], r)) if _unsafe is not None else None)

    write_floor, write_order = floor_queries.prepare_fixed_write(
        a, ff, _dep_floor, _unsafe_rows if _unsafe is not None else None, _wregs, sb_waw_law, raise_to)

    def _order_from(psk, pfs, kind, ck, cfs, clean, fd=None):
        return write_order(None if _pfl is None else fd or pfl_dep, psk, pfs, kind, ck, cfs, clean)

    def _dep_from(cls, pa, kind, ca, clean, fd=None):
        return write_floor(None if _pfl is None else fd or pfl_dep, cls, pa, kind, ca, clean,
                           use_position=fd is None)

    def _war_kd(p, r):
        # a WAR against row p's guard read is dep()'s 'P.G' / 'UP.G' (the guard-read
        # class); a dual-use predicate takes max of guard and data WAR (.GD)
        kd = _kind(r)
        if _pfl is None or gonly is None or kd not in ("P", "UP"):
            return kd
        if r == gonly[p]:
            return kd + ".G"
        if r == gds[p]:
            return kd + ".GD"
        return kd

    def _dep_m(cls, e, r, c, clean, fd=None):
        return _dep_from(cls, _dep_pa(cls, e, r), _war_kd(e[4], r) if cls == "war" else _kind(r),
                         _dep_ca(cls, r, c), clean, fd)

    _rd_rows, _wr_rows = {}, {}     # register -> the rows reading / writing it
    for _c, _m in enumerate(metas):
        for _r in _m[0]:
            _rd_rows.setdefault(_r, []).append(_c)
        for _r in _m[1]:
            _wr_rows.setdefault(_r, []).append(_c)

    def _opq_clean(kd, o, e, cqc):
        return not (o < e[3] or (
            kd != "RAW" and kd != "WAW" and _pfl is not None
            and cq[e[4]] is not None and cqc == cq[e[4]]))

    def _ewar_pa(e, r):
        # an async reader also carries its full sig, for its write order
        return (e[1], e_late[e[4]], fsc[e[4]] if r in asy[e[4]] else None)

    def _ewar_ca(c):
        return (metas[c][2], fsc[c])

    def _ewar_from(pa, kind, ca, clean):
        m = earlier_war_floor(a, pa[0], ca[0], kind, clean, pa[1], e_cap)
        if pa[2] is not None:
            m = raise_to(m, _order_from(pa[0], pa[2], kind, ca[0], ca[1], clean))
        return m

    def _opaque_scan(opq_at, k0=0, c0=0):
        # Opaque landings, as verify_kernel.  A source's scan reads only its
        # _opaque_scan_key, ``skipped`` and static data, never ``preds``, so
        # SASS_REPAIR_REUSE may skip sources whose key did not change.
        for k in range(k0, len(opq_at)):
            o, snap = opq_at[k]
            t0 = snap[0]
            lw_o, lr_o, pr_o = (_opq_open(snap[1], lawnb),
                                _opq_open(snap[2]), _opq_open(snap[3]))
            for c in _vsl._opaque_rows(n, lw_o, lr_o, pr_o, _rd_rows, _wr_rows):
                if c < c0 and k == k0:
                    continue
                rc, wc = metas[c][0], metas[c][1]
                cqc = cq[c] if _pfl is not None else None
                for kd, rs, d in (("RAW", rc, lw_o), ("WAW", wc, lw_o), ("WAR", wc, lr_o),
                                  ("WAR_E", wc, pr_o)):
                    e_kd = kd == "WAR_E"    # an earlier reader, charged as a WAR
                    for r in rs:
                        for e in d.get(r, ()):
                            if e[2] != 7 and not ((kd == "RAW" and rawnb[e[4]]) or
                                                  (kd == "WAW" and wawnb[e[4]])):
                                continue
                            clean = _opq_clean(kd, o, e, cqc)
                            if e_kd:
                                m = _ewar_from(_ewar_pa(e, r), _kind(r), _ewar_ca(c), clean)
                            else:
                                m = (_raw_m(e, r, c, clean) if kd == "RAW"
                                     else _dep_m(kd.lower(), e, r, c, clean))
                            sp = t0 - e[0]
                            rt = (e[5], (o, c))
                            if m is not None and sp < m and (e[4], c, rt) not in skipped:
                                if e_kd and _call_state().REASONS and _pfl is not None:
                                    _pfl._last_src = "earlier"
                                yield k, (e[4], c, m - sp, "WAR" if e_kd else kd, r, m, rt)

    lw_get = last_w.get
    lr_get = last_r.get
    _src, _fwd, _bck, _opq, _ends, _flt = _pe.src, _pe.fwd, _pe.back, \
        _pe.opq, _pe.ends, _pe.flt
    _join, _snapw, _ew = _vsl.join_state, _vsl.snapshot_windows, \
        _vsl.edge_windows
    _gm = _vsl.GuardMasks(texts, metas, 4, land=(d for _s, d in _pe.je[0]))

    def _hb_floor(cls, p, r, c, clean):
        # the unlowered floors: an unsafe_rows lowered pair must not shrink a horizon
        # (_hb_raw / _hb_dep are None without a chain: the default floors)
        e = (0, metas[p][2], 7, 0, p, None)
        m = (_raw_m(e, r, c, clean, _hb_raw) if cls == "raw"
             else _dep_m("waw", e, r, c, clean, _hb_dep))
        if (rawnb if cls == "raw" else wawnb)[p]:
            # The barrier-free window above does not ask the law
            e = (0, metas[p][2], 0, 0, p, None)
            law = _raw_m(e, r, c, clean) if cls == "raw" else _dep_m("waw", e, r, c, clean)
            if law is not None and (m is None or law > m):
                m = law
        return m

    # The speed knobs skip lookups whose results are known, so they stay off when the
    # ledger records _last_src, which a skipped lookup does not replay.
    _quiet = not _call_state().REASONS
    _resume = REPAIR_RESUME_WALK and _quiet
    _hb_raw, _hb_dep = ((_base.raw, _base.dep) if _base is not None
                        else (None, None))
    if _quiet and REPAIR_MEMO:
        # Rounds ask the same floors again.  A floor is a pure function of the
        # window's producer and sig, the register, the consumer, ``clean`` and the chain
        # (never ``preds`` or a time).  Not under a lowering that is not a function of those
        # (unsafe_rows.keyed), which keeps the walk it was checked with.
        if _pfl is not None and _unsafe_rows.keyed(_pfl):
            pfl_raw, pfl_dep = _memo_call(pfl_raw), _memo_call(pfl_dep)
            if _base is _pfl:
                _hb_raw, _hb_dep = pfl_raw, pfl_dep
        _raw_m0, _dep_m0 = _raw_m, _dep_m
        _rmemo, _dmemo = {}, {}

        def _raw_m(e, r, c, clean, fr=None):
            k = _floor_memo_key(e, r, c, clean, fr is None)
            m = _rmemo.get(k, _rmemo)
            if m is _rmemo:
                m = _rmemo[k] = _raw_m0(e, r, c, clean, fr)
            return m

        def _dep_m(cls, e, r, c, clean, fd=None):
            k = (cls,) + _floor_memo_key(e, r, c, clean, fd is None)
            m = _dmemo.get(k, _dmemo)
            if m is _dmemo:
                m = _dmemo[k] = _dep_m0(cls, e, r, c, clean, fd)
            return m
    # floor_bound's keys are the argument tuples _hb_floor's floors read, so they hold every
    # part the floors answer from (the law's descriptions included) by construction.
    # The tuples' last part, what an unsafe_rows lowering matches, is left out: _hb_floor asks
    # the unlowered floors. _memo_arg keys a Units role by every position.
    def _hb_pkey(p, r):
        e, eb = (0, metas[p][2], 7, 0, p, None), (0, metas[p][2], 0, 0, p, None)
        return (_memo_arg(_raw_pa(e, r)[:-1]), _memo_arg(_dep_pa("waw", e, r)[:-1]),
                _memo_arg(_raw_pa(eb, r)[:-1]) if rawnb[p] else None,
                _memo_arg(_dep_pa("waw", eb, r)[:-1]) if wawnb[p] else None)

    def _hb_ckey(cls, r, c):
        if cls == "waw":
            return (_memo_arg(_dep_ca("waw", r, c)[:-1]),)
        return (_memo_arg(_raw_ca(r, c)[:-1]),)
    _hb = _vsl.floor_bound(metas, _hb_floor, _hb_ckey, _hb_pkey)
    # an async reader's earlier-reader window holds until its write order is met, so the
    # horizon reaches the largest floor that order charges (== verify_kernel)
    for _p, _rs in enumerate(asy):
        for _r in _rs:
            for _c in _wr_rows.get(_r, ()):
                for _clean in (True, False):
                    _hz = raise_to(_hz, _ewar_from(
                        _ewar_pa((0, metas[_p][2], 7, 0, _p, None), _r), _kind(_r),
                        _ewar_ca(_c), _clean))

    # The opaque scan by consumer form: each source asks each window once per
    # form.  The candidate list depends on the source, its snapshot and static data, so
    # it is kept while the snapshot object is the one the last scan read.
    _forms_on = (_REPAIR_FORMS and _quiet and REPAIR_MEMO
                 and _pfl is not None and _unsafe_rows.keyed(_pfl))
    _ofroms = {}     # (kind, reg) -> [(row side, cover token, [(row, place)])]
    _ofl = {}        # (kind, reg, form, producer, sig, clean) -> floor
    _ocands = {}     # source index -> (snapshot, row, its candidates)

    def _opq_forms(kd, r):
        g = _ofroms.get((kd, r))
        if g is None:
            g = _ofroms[(kd, r)] = consumer_forms(
                (_rd_rows if kd == "RAW" else _wr_rows).get(r, ()), r,
                lambda c: metas[c][0] if kd == "RAW" else metas[c][1],
                lambda c: (_raw_ca(r, c) if kd == "RAW" else _dep_ca(kd.lower(), r, c)
                           if kd != "WAR_E" else _ewar_ca(c)),
                cq if kd in ("WAR", "WAR_E") else None)
        return g

    def _opq_cands(o, snap):
        t0 = snap[0]
        out = []
        # RAW includes a law producer's scoreboarded window
        for kb, kd, d in ((0, "RAW", _opq_open(snap[1], rawnb)), (1, "WAW", _opq_open(snap[1], wawnb)),
                          (2, "WAR", _opq_open(snap[2])), (3, "WAR_E", _opq_open(snap[3]))):
            kdo = "WAR" if kd == "WAR_E" else kd
            for r, es in d.items():
                forms = _opq_forms(kd, r)
                if not forms:
                    continue
                for w, e in enumerate(es):
                    sp = t0 - e[0]
                    for fi, (ca, cqc, rows) in enumerate(forms):
                        clean = _opq_clean(kd, o, e, cqc)
                        fk = (kd, r, fi, e[4], e[1], e[2] == 7, clean)
                        m = _ofl.get(fk, _ofl)
                        if m is _ofl:
                            m = _ofl[fk] = (
                                _raw_from(_raw_pa(e, r), _kind(r), ca, clean)
                                if kd == "RAW"
                                else _ewar_from(_ewar_pa(e, r), _kind(r), ca, clean)
                                if kd == "WAR_E"
                                else _dep_from(kd.lower(), _dep_pa(kd.lower(), e, r),
                                               _war_kd(e[4], r) if kd == "WAR"
                                               else _kind(r), ca, clean))
                        if m is None or not sp < m:
                            continue
                        for c, q in rows:
                            out.append((c, kb, q, w, (e[4], c, m - sp, kdo, r,
                                                      m, (e[5], (o, c)))))
        out.sort(key=_opq_order)
        return out

    def _opaque_scan_forms(opq_at, k0=0, c0=0):
        for k in range(k0, len(opq_at)):
            o, snap = opq_at[k]
            got = _ocands.get(k)
            if got is None or got[0] is not snap or got[1] != o:
                got = _ocands[k] = (snap, o, _opq_cands(o, snap))
            cands = got[2]
            x0 = (bisect.bisect_left(cands, c0, key=_opq_row)
                  if k == k0 and c0 else 0)
            for x in range(x0, len(cands)):
                v = cands[x][4]
                if (v[0], v[1], v[6]) not in skipped:
                    yield k, v

    def _alive(e, r):
        return t - e[0] < _hb(e[4], r)

    def _w_viol(kd, r, wat):
        # the first window of r that row i's RAW read (kd "RAW") or WAW write is spaced
        # below, else None
        raw = kd == "RAW"
        dd = _gm.dead(i, r)
        for lw in lw_get(r, ()):
            if (lw[2] != 7 and not (rawnb if raw else wawnb)[lw[4]]) or (dd and (lw[4], lw[0]) in dd):
                continue
            clean = _pfl is None or not (i < lw[3] or _covered(wat, lw[4], cq[lw[4]], t, i))
            m = _raw_m(lw, r, i, clean) if raw else _dep_m("waw", lw, r, i, clean)
            if m is not None and t - lw[0] < m and (lw[4], i, lw[5]) not in skipped:
                return (lw[4], i, m - (t - lw[0]), kd, r, m, lw[5])
        return None
    viol = None
    # SASS_REPAIR_REUSE (REPAIR_BATCH_DESIGN.md "Option 1"): every source before
    # the first changed key was scanned clean with the same key and ``skipped`` only
    # grew, so the first violation is the one a full scan finds.
    _okeys = []      # the last scan's source keys, in scan order
    _ostop = 0       # the source index it stopped at
    _rounds = _scanned = _walked = _rwalked = _kept = _nat_walks = 0
    # SASS_REPAIR_RESUME_WALK ("Option 2"): checkpoints of the walk every _RESUME_K rows,
    # valid for the current preds.  Before row k the walk reads only preds[:k], static
    # data, back_in and ``skipped``, so a checkpoint restores what a walk from row 0
    # builds.
    _ckpts = {}      # pass -> [(row, state), ...] in row order
    _cbin = {}       # pass -> the back_in its checkpoints joined
    # The kept walk: a round that met no violation and raised no stall leaves
    # the next round the same preds, so its walk would repeat row for row.
    _wkeep = None
    _ostop_c = 0     # the consumer row the last scan's charge met
    # stallwalk_native (SASS_NATIVE_WALK, on by default, 0 is off) runs each round's walk and
    # opaque scan in Rust; after a refusal the Python walk runs the rest of the call.
    _nat_mode, _nat_h = _native_mode(), None
    _nat_rlo, _nat_skip = None, False
    if _nat_mode != "0":
        import stallwalk_native as _swn
        if not _forms_on:
            _nat_why = "gate: no quiet chain, floor memo or form scan here"
        else:
            _nat_h, _nat_why = _swn.repair_start({
                "metas": metas, "texts": texts, "ctrls": ctrls,
                "stalls": list(preds), "full_sig": fsc, "gm": _gm, "pe": _pe,
                "addrs": addrs, "arch": a, "chain": _pfl, "cq": cq,
                "cqs": cqs, "crq": crq, "crqs": crqs, "crqr": crqr,
                "crqg": crqg, "cwr": cwr, "cwo": cwo, "xrd": _xrd,
                "xor_": _xor, "nosb": nosb, "rawnb": rawnb, "wawnb": wawnb,
                "e_bind": e_bind,
                "e_grd": e_grd, "e_late": e_late, "e_cap": e_cap,
                "skips": [not u for u in _unguarded], "hz": _hz,
                "_ifp": _ifp, "_ift": _ift, "_prod_key": _prod_key,
                "erep": lambda p: (0, metas[p][2], 7 if nosb[p] else
                                   ctrls[p][2], 0, p, None),
                "_raw_pa": _raw_pa, "_raw_ca": _raw_ca, "_dep_pa": _dep_pa,
                "_dep_ca": _dep_ca, "_sb_pa": None, "_sb_ca": None,
                "_ewar_pa": _ewar_pa, "_ewar_ca": _ewar_ca, "_pkey": _hb_pkey,
                "_ewar_fl": lambda p, r, c, clean: _ewar_from(
                    _ewar_pa((0, metas[p][2], 7, 0, p, None), r), _kind(r), _ewar_ca(c),
                    clean),
                "_vforms": _opq_forms, "_raw_m": _raw_m, "_dep_m": _dep_m,
                "_war_kd": _war_kd, "_hb": _hb, "_ckey": _hb_ckey, "_floor_of": _hb_floor})
        _swn.note(_nat_mode, "repair_schedule", _nat_why)
    # the work budget of a patch's fill (repair_parts.walk_budget): the rows the Python walk and the
    # native walk visited, each once, checked before each round and each Python pass
    _wlim, _nat_rows, _cons = repair_parts.walk_limit(), 0, constraints is not None
    for _round in range(_REPAIR_ROUND_BUDGET):  # one violation fixed or skipped per round
        repair_parts.charge_walk(_wlim, _walked + _rwalked + _nat_rows, _rounds, _pe, metas, _cons)
        _rounds += 1
        _nat_v = None
        if _nat_h is not None:
            _nat_v, _nat_why = _nat_h.round(preds, _nat_rlo, _nat_skip)
            _nat_rows = _nat_h.walked_rows
            _swn.note(_nat_mode, "repair_schedule:round", _nat_why)
            if _nat_v is None:
                _nat_h = None
                _ckpts.clear()
                _cbin.clear()
                _wkeep = None
                _okeys, _ostop, _ostop_c = [], 0, 0
            _nat_rlo, _nat_skip = None, False
        _nat_use = _nat_v is not None and not _nat_mode.startswith("shadow")
        # The walk, as verify_kernel: passes repeat to a fixed point.
        viol = None  # (prod, cons, deficit, kind, reg, floor, route)
        _vbrk = False   # viol is a flow break's charge (cons = its next issue)
        back_in = {}
        _psrc = None     # the last pass's source snapshots (register-only passes)
        _pctl = None     # its clock and setters at each loop head
        opq_at = []
        _wkept = _wkeep is not None
        if _wkept:
            opq_at, _pass, i = _wkeep
        for _pass in range(0 if (_wkept or _nat_use)
                           else _vsl.path_passes(_pe)):
            if _pass:
                repair_parts.charge_walk(_wlim, _walked + _rwalked + _nat_rows, _rounds - 1, _pe,
                                         metas, _cons)
            k0 = 0
            cks = _ckpts.get(_pass, []) if _resume else []
            if cks and _pass:
                lim = repair_parts._back_in_limit(_cbin[_pass], back_in, cks[-1][0] + 1)
                cks = [c for c in cks if c[0] <= lim]
            # A register-only pass: the last pass walked the same stalls with no
            # violation and its back-edge windows differ only in ``_rf``'s registers, so
            # this pass walks those alone and takes the rest from the last pass.
            _rf = None
            if _resume and _pass and _psrc is not None:
                _rf = repair_parts._dirty_regs(_cbin[_pass - 1], back_in, _pctl)
                if _rf is not None and len(_rf) > _REG_PASS_MAX:
                    _rf = None  # as dear as a full pass
            if _rf is not None:
                cks = []
            if _resume and _pass and _ckpts.get(_pass - 1) and _rf is None:
                # or resume from the last pass: its back_in differs only at the targets
                # _back_in_limit finds
                pc = repair_parts._last_pass_ckpts(_ckpts[_pass - 1], _cbin[_pass - 1],
                                      back_in)
                if pc and (not cks or pc[-1][0] > cks[-1][0]):
                    cks = pc
            if cks:
                k0, (t, prune_at, *saved, gm0, pend0, bout0, opq0, bsrc0, ctl0) = cks[-1]
                _load(saved)
                repair_parts._gm_load(_gm, gm0)
                pend = {d: list(v) for d, v in pend0.items()}
                back_out = {d: list(v) for d, v in bout0.items()}
                opq_at, bsrc_at, ctl_at = list(opq0), list(bsrc0), dict(ctl0)
            else:
                t, prune_at = 0, _hz
                _load(({}, {}, {}, {}, [-1] * 6, [None] * 6, [None] * 6, [0] * 6, {}))
                _gm.reset()
                pend, back_out, opq_at, bsrc_at, ctl_at = {}, {}, [], [], {}
            if _resume:
                if _rf is not None:
                    _pc = _ckpts.get(_pass - 1)
                    cks = (repair_parts._last_pass_ckpts(_pc, _cbin[_pass - 1], back_in)
                           if _pc else [])
                _ckpts[_pass] = cks
                _cbin[_pass] = back_in
            for i in range(k0, n):
                if _resume and _rf is None and i > k0 and \
                        i % _RESUME_K == 0:
                    st = (t, prune_at,
                          *(dict(x) if type(x) is dict else tuple(x) for x in _state),
                          repair_parts._gm_save(_gm), {d: list(v) for d, v in pend.items()},
                          {d: list(v) for d, v in back_out.items()},
                          list(opq_at), list(bsrc_at), dict(ctl_at))
                    cks.append((i, st))
                    if _REPAIR_PROBE is not None:
                        _REPAIR_PROBE("ckpt", {"pass": _pass, "row": i,
                                               "state": st})
                if _rf is None:
                    _walked += 1
                else:
                    _rwalked += 1
                _gm.enter(i)
                if i in pend or i in back_in:
                    for snap, hop in pend.pop(i, ()):
                        _join(t, snap, hop, False, last_w, last_r, prior_r,
                              _sup, last_set, last_set_t, 4, 3, _hz)
                    if _resume and i in back_in:
                        ctl_at[i] = (t, tuple(last_set), tuple(last_set_t))
                    for snap, hop in back_in.get(i, ()):
                        if _rf is not None:
                            snap = repair_parts._restrict_snap(snap, _rf)
                        _join(t, snap, hop, True, last_w, last_r, prior_r,
                              _sup, last_set, last_set_t, 4, 3, _hz)
                if prune_at is not None and t >= prune_at:
                    _vsl.prune_prior(prior_r, t, _hz)
                    prune_at = t + max(_hz, 1)
                reads, writes, sk, root, barrier = metas[i]
                wreads = war_reads(reads)   # not a bank move's bank
                if _rf is not None:
                    # the WAR view is taken first: a filtered copy is no BankReads
                    # (chunk_00011 kernel 134, R2P)
                    reads = tuple(x for x in reads if x in _rf)
                    writes = tuple(x for x in writes if x in _rf)
                    wreads = tuple(x for x in wreads if x in _rf)
                if act_if:
                    for _k, (_pi, _pt, _f) in list(act_if.items()):
                        bf = _f.floor_for(root)
                        if bf and t - _pt < bf and \
                                (_pi, i, None) not in skipped:
                            viol = (_pi, i, bf - (t - _pt), _k, "", bf, None)
                            break
                        if t - _pt >= _f.max:
                            del act_if[_k]
                    if viol is not None:
                        break
                if _prod_key[i] is not None:
                    act_if[_prod_key[i]] = (i, t, _ift[_prod_key[i]])
                if act_if and root in _if_breaks:
                    # A flow break pays every active floor by the next issue,
                    # which is the consumer, so [producer, this row] takes the pad
                    for _k, (_pi, _pt, _f) in list(act_if.items()):
                        if t + preds[i] - _pt < _f.max and \
                                (_pi, i + 1, None) not in skipped:
                            viol = (_pi, i + 1, _f.max - (t + preds[i] - _pt),
                                    _k, "", _f.max, None)
                            _vbrk = True
                            break
                    if viol is not None:
                        break
                    act_if.clear()
                wat_i = ctrls[i][4]
                for r in (reads if not _gm.never[i] else ()):
                    viol = _w_viol("RAW", r, wat_i)
                    if viol is not None:
                        break
                if viol is None:
                    for r in (writes if not _gm.never[i] else ()):
                        viol = _w_viol("WAW", r, wat_i)
                        if viol is not None:
                            break
                        # A cover of the latest reader covers no earlier one
                        for lr in lr_get(r, ()):
                            if lr[2] != 7:
                                continue
                            m = _dep_m("war", lr, r, i, _war_clean(lr, i, wat_i))
                            if m is not None and t - lr[0] < m and \
                                    (lr[4], i, lr[5]) not in skipped:
                                viol = (lr[4], i, m - (t - lr[0]), "WAR", r,
                                        m, lr[5])
                                break
                        if viol is not None:
                            break
                        for e in _vsl.readers_inside(prior_r, r, t, _hz):
                            p_ = e[4]
                            sp_ = t - e[0]
                            m = _ewar_from(_ewar_pa(e, r), _kind(r), _ewar_ca(i),
                                           _war_clean(e, i, wat_i))
                            if m is not None and sp_ < m and \
                                    (p_, i, e[5]) not in skipped:
                                viol = (p_, i, m - sp_, "WAR", r, m, e[5])
                                if _call_state().REASONS and _pfl is not None:
                                    _pfl._last_src = "earlier"
                                break
                        if viol is not None:
                            break
                if viol is not None:
                    break
                ci = ctrls[i]
                if _unguarded[i]:
                    _vsl.drop_readers(i, writes, prior_r, last_r, _sup, _reenter, 4)
                if _pfl is not None:
                    if ci[4]:
                        _vsl.extend_covers(i, ci[4], t, last_w, last_r, prior_r, sets,
                                           (cq, crq, crqg), _covered, _war_cover, _until, 4, 3)
                    _vsl.set_barriers(i, t, ci[2], ci[3], sets, cqs[i], crqs[i], crqr[i])
                # A value-no-op scoreboard (sb_value_noop) is recorded barrier-free: only
                # the floor orders it.  A guarded write keeps the earlier windows beside its
                # own, bar those its guard proves dead.
                wb = 7 if _pfl is not None and nosb[i] else ci[2]
                for r in writes:
                    last_w[r] = _gm.write(i, r, lw_get(r), (t, sk, wb, 0, i, None),
                                          not _unguarded[i], _alive)
                for r in (wreads if not _gm.never[i] else ()):    # not the bank read
                    _vsl.queue_read(r, i, last_r, prior_r, _sup, 4, 3, 2, t, _hz, e_bind,
                                    e_grd)
                    last_r[r] = ((t, sk, ci[3], 0, i, None),)
                _gm.preds(i)
                if _gm.brk[i]:
                    _gm.cut()
                t += preds[i]
                if i in _src:
                    snap = _vsl.edge_snapshot(
                        _snapw(t, last_w, last_r, prior_r, _sup, last_set,
                               last_set_t, _hz), i, wreads, 4)
                    _ewc = {}
                    for d in _fwd.get(i, ()):
                        pend.setdefault(d, []).append(
                            (_ew(snap, _flt.get((i, d)), 4, _ewc), (i, d)))
                    if _rf is not None and (i in _bck or i in _opq):
                        snap = repair_parts._merge_snap(_psrc[i], snap, _rf)
                        _ewc = {}
                    if i in _bck:
                        bsrc_at.append((i, snap))
                    for d in _bck.get(i, ()):
                        _w = _ew(snap, _flt.get((i, d)), 4, _ewc)
                        if _w is not None:  # an "outer" edge with nothing
                            back_out.setdefault(d, []).append((_w, (i, d)))
                    if i in _opq:
                        opq_at.append((i, snap))
                if i in _ends:
                    for d in (last_w, last_r, prior_r, _sup):
                        d.clear()
            if viol is not None or not back_out:
                break
            if _resume:
                _psrc = dict(bsrc_at)
                _psrc.update(opq_at)
                _pctl = ctl_at
            if _rf is not None:
                # the other registers' windows are the last pass's
                if _vsl._canon_back(back_out, regs=_rf) == \
                        _vsl._canon_back(back_in, regs=_rf):
                    break
            elif _vsl._back_equal(back_out, back_in):
                break
            back_in = back_out
        # passes that never settle leave verify's "path" record: refused
        if _nat_use:
            viol, _vbrk, _pass, i, _nat_walked = _nat_v
            _nat_walks += int(_nat_walked)
        if _REPAIR_PROBE is not None:
            _REPAIR_PROBE("walk", {"pass": _pass, "viol": viol, "row": i,
                                   "preds": preds})
        _wnone = viol is None
        if viol is None and not _nat_use:
            k0 = c0 = 0
            if REPAIR_REUSE and _quiet and _wkept:
                k0, c0 = _ostop, _scan_resume_row(_ostop_c)
            elif REPAIR_REUSE and _quiet:
                k0, _okeys = _opaque_resume(opq_at, _okeys, _ostop)
            kv = next((_opaque_scan_forms if _forms_on else
                       _opaque_scan)(opq_at, k0, c0), None)
            _ostop, viol = kv if kv is not None else (len(opq_at), None)
            _ostop_c = viol[1] if viol is not None else 0
            _scanned += _ostop - k0 + (kv is not None)
            if REPAIR_REUSE and _quiet:
                _okeys += [_opaque_scan_key(*opq_at[x])
                           for x in range(len(_okeys), min(_ostop, len(opq_at)))]
            if _REPAIR_PROBE is not None:
                _REPAIR_PROBE("opaque", {"viol": viol, "k0": k0,
                                         "stop": _ostop})
        if _nat_v is not None and not _nat_use and (viol, _vbrk) != (_nat_v[0], _nat_v[1]):
            _swn.report_mismatch("repair_schedule", [(viol, _vbrk)],
                                 [tuple(_nat_v[:2])],
                                 (a, texts, list(preds), metas, ctrls))
            _nat_h = None
            if _nat_mode == "shadow-strict":
                raise AssertionError("stallwalk shadow-strict: "
                                     "repair_schedule's round %d differs "
                                     "from the native walk" % _round)
        if viol is None:
            break
        p_i, c_i, deficit, _vkind, _vreg, _vfloor, _vroute = viol
        need = deficit
        spacing0 = _vfloor - need  # the round-start spacing on the window's path
        # Spread the deficit over the window's path rows, nearest the consumer
        # first.  A constrained fill raises free stalls before a pinned one, so a
        # compiler word changes only when no free row can cover the floor (O6).
        rows = route_rows(p_i, _vroute, c_i)
        deficit, raises = absorb(preds, rows, deficit, caps, constraints, fill_stages(
            constraints, rows if (_vbrk or c_i >= n) else rows + [c_i]))
        if _call_state().REASONS:
            record_absorbs(raises, "floor:" + _vkind.lower(), {
                "prod": p_i, "cons": c_i, "reg": _vreg, "dep": _vkind, "floor": _vfloor,
                "add": 0, "prod_root": metas[p_i][3],
                "cons_root": metas[c_i][3] if c_i < n else "",
                "src": _pfl._last_src if _pfl is not None else "legacy"},
                "%s on %s #%d->#%d needs spacing >= %d" % (_vkind, _vreg, p_i, c_i, _vfloor))
        _rlo = min((j for j, _a, _v in raises), default=None)   # the lowest row raised
        if deficit > 0:
            # a WAR's producer is a reader, gated on its read barrier
            _gate7 = ctrls[p_i][3] if _vkind == "WAR" else ctrls[p_i][2]
            if constraints is not None and _gate7 == 7:
                # No pin-respecting fix: free slack is exhausted and the producer takes
                # no write scoreboard, so only issue spacing could cover the dep.
                constraints.infeasibilities.append(Infeasibility(
                    rule="raw_or_dep", i=p_i, j=c_i,
                    floor=spacing0 + need, achieved=spacing0 + need - deficit,
                    reg=None, dep=_vkind,
                    note="%sfixed-latency producer (no write scoreboard); "
                         "only issue spacing can cover this dep and the "
                         "window's free-stall slack is exhausted"
                         % ("%s, " % _vkind if _vkind else "")))
            # Skipped to make progress, not silently safe: verify_kernel flags the window.
            # A window a yield caps at 11 is not saturated, so the yield flip resolves it
            # or it fails closed; a saturated one refuses unless its producer's interlock
            # holds the dependent row (stall_rows.SAT_INTERLOCKED).
            skipped.add((p_i, c_i, _vroute))
            _nat_skip = True
        _nat_rlo = _rlo
        if _rlo is not None:
            _ckpts = {_p: _ckpts_upto(_ck, _rlo) for _p, _ck in _ckpts.items()}
        _wkeep = ((opq_at, _pass, i) if not _nat_use
                  and _walk_kept(_resume, _wnone, _rlo) else None)
        _kept += _wkept
    if _nat_h is not None:
        _nat_h.close()
    if _REPAIR_PROBE is not None:
        _REPAIR_PROBE("done", {"preds": list(preds), "skipped": set(skipped),
                               "rounds": _rounds, "scanned": _scanned,
                               "walked": _walked + _nat_walks, "reg_walked": _rwalked,
                               "kept": _kept})
    if viol is not None:
        # the round budget ran out with a live violation: never return silently
        _call_state().LAST_REPAIR_RESIDUAL = {
            "rounds": _REPAIR_ROUND_BUDGET,
            "prod": viol[0], "cons": viol[1], "kind": viol[3],
            "reg": viol[4], "floor": viol[5],
            "achieved": viol[5] - viol[2]}
        floor_shards.diagnostic_write(
            "repair_schedule: round budget exhausted with residual floor "
            "violations (n=%d) — relying on the verify gate to catch them\n"
            % n)
        if constraints is not None:
            constraints.infeasibilities.append(Infeasibility(
                rule="repair_budget", i=viol[0], j=viol[1],
                floor=viol[5], achieved=viol[5] - viol[2], reg=viol[4],
                note="repair round budget exhausted before convergence"))
    # Loop-carried floors last: the pass is raise-only, so it cannot re-open a linear
    # floor the walk satisfied.
    preds = _repair_loop_carried(tbl, texts, preds, metas, ctrls, addrs,
                                 caps, constraints)
    return _repair_contract(tbl, texts, preds, metas, ctrls, addrs, caps,
                            constraints)


_CALL_POLICY = ContextVar("predict_stall_call", default=None)
# the module defaults a call may override (call_policy's flags)
_CALL_FLAGS = ("LIFT_OFF", "EXACT_BASE", "NOCAP", "CEILING", "PIPE_EXTRAP", "FAST",
               "NO_FP64_THROTTLE", "LAW_CLAMP", "LAW_BASE", "REASONS", "REASON_LOG",
               "LAST_REPAIR_RESIDUAL")


def _call_state():
    owner = _CALL_POLICY.get()
    return owner if owner is not None else sys.modules[__name__]


@contextmanager
def call_policy(flags=None):
    """Nested per-call policy and reason scratch; never mutate defaults.

    An unknown flag name is refused, because nothing reads it and it would change nothing. The
    old private spellings ("_LAW_CLAMP") did exactly that once the knobs became public."""
    unknown = sorted(set(flags or {}) - set(_CALL_FLAGS))
    if unknown:
        raise ValueError("call_policy: unknown flag %s; a call may set only %s"
                         % (", ".join(unknown), ", ".join(_CALL_FLAGS)))
    previous = _call_state()
    values = {name: getattr(previous, name) for name in _CALL_FLAGS}
    values.update(flags or {})
    owns_log = _CALL_POLICY.get() is None or "REASON_LOG" in (flags or {})
    if _CALL_POLICY.get() is None:
        values["REASON_LOG"] = ReasonLog()
        values["LAST_REPAIR_RESIDUAL"] = None
    state = SimpleNamespace(**values)
    token = _CALL_POLICY.set(state)
    try:
        yield _call_state()
    finally:
        _CALL_POLICY.reset(token)
        # Legacy contract (STALL_REASONS=1): the module REASON_LOG holds the last filled
        # ledger, published only when filled after the last published one.
        global _REASON_PUBLISHED_SEQ
        module = sys.modules[__name__]
        log = state.REASON_LOG
        if (owns_log and module.REASONS and log.n and log is not module.REASON_LOG
                and log.seq > _REASON_PUBLISHED_SEQ):
            _REASON_PUBLISHED_SEQ = log.seq
            module.REASON_LOG.n = log.n
            module.REASON_LOG.stall = log.stall
            module.REASON_LOG.yld = log.yld
            module.REASON_LOG.bar = log.bar


if __name__ == "__main__":
    from kernel_predict import main
    main()
