"""NVIDIA's contract for a fixed-latency dependency spacing.

The contract of a pair (producer, consumer, register kind) is the tightest
issue distance NVIDIA's compiler gave it, from sass_sched's two NVIDIA-sourced
PairFloors tiers (``tools/stall/predict_stall.py``): ``mined`` (floors_full,
pooled on the census sig key) and ``strict`` (floors_strict, the full opcode
token; predicate reads carry ``P.G`` / ``P.D``). With an operand position the
position tier answers instead: NVIDIA's smallest spacing for the exact pair at
that position (``d0h1`` / ``A0h0`` / ``G-1h0``) over every CFG path of the
sm_120a corpus (``contract_positions.json``, mine_contract_positions.py), from
the narrowest pool with STRONG_MIN_N reads, else the broadest (``thin``).

Two optional rules sit on top, off by default:
the pressed rule (PRESSED_RULE / ``SASS_SCHED_CONTRACT_PRESSED=1``) lowers a
minimum more than 3 cycles above the law's measured floor toward it when every
read at it is provably FREE; the clean-window rule (CLEAN_WINDOWS /
``SASS_SCHED_CONTRACT_CLEAN=1``) counts only windows without a yield point.
The pressed rule needs a GPU fuzz campaign first; the clean rule waits for a
yield-aware contract guard.

Floors count a spacing only when three of NVIDIA's words show it
(``mine_floors_strict --min-val-n 3``); the chain's other tiers are not NVIDIA's
and never set a contract. The pinned floor tables are lowered by NVIDIA's
read classes (``floor_classes.py``): a row may fall to the clean minimum of the classes
its windows link, held at each exact read's own figure, so for a spelling NVIDIA never
wrote this tier can answer a class minimum. The position tier, which
the default contract guard reads, is not lowered. A predicate read's ``mined`` key pools guard and
operand reads (~13 vs ~5 cycles), so a pair takes the larger.

No sample in either tier: the contract is None with a ``reason``.

    import contract                       # sass-isa/timing/contract.py
    contract.pair("sm_120a", "ISETP.NE.AND", "LDGSTS.E.LTC128B.64", "P.D")
      -> {"value": 13, "source": "any_position", "samples": ..., "samples_at_value": ...,
          "pair": ["ISETP.NE.AND", "P.D", "LDGSTS.E.LTC128B.64"]}

Floors load once per content of the files they read (their sha256, through
rsi_core.identity's stat-memoized digests); ``SASS_SCHED_DATA`` names the bundle,
else the md5-pinned copies in ``tools/stall/bundle_artifacts`` are read.
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import threading
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
#: == predict_stall's _FLOORS_*_DEFAULT (tests/test_timing_contract.py pins them)
FLOORS_FULL = "floors_full_v28.pkl"
FLOORS_STRICT = "floors_strict_v22.pkl"
TRACKED = os.path.join(os.path.dirname(HERE), "tools", "stall", "bundle_artifacts")
#: == analyze_deps.SALIENT_MODS (pinned by the test)
SALIENT = frozenset({"WIDE", "HI", "X", "64", "128", "F64", "S64", "U64", "F16", "BF16", "F32",
                     "E8M0", "E4M3", "E5M2", "S8", "U8", "MMA", "E8"})
KINDS = ("R", "UR", "P.G", "P.D", "UP.G", "UP.D")
ROLE_KINDS = frozenset({"P.G", "P.D", "UP.G", "UP.D"})
CLASSES = ("raw", "war", "waw")
#: where a contract's value came from (position tiers, then the scheduler's floors)
TIERS = ("position", "spelling_pooled", "exact_any_position", "sig_any_position", "root_any_position",
         "producer_any_position", "floors")
STRONG_MIN_N = 30
#: a spacing counts only when this many windows show it (mine_floors_strict --min-val-n)
MIN_VAL_N = 3
POSITIONS = os.path.join(HERE, "contract_positions.json")
#: the pressed rule (mine_contract_positions.apply_rule): on, position keys and
#: guard pools take their applied value; off (the default),
#: the minimum. PRESSED_ENV overrides ("0" off, "1" on).
PRESSED_RULE = False
PRESSED_ENV = "SASS_SCHED_CONTRACT_PRESSED"
#: the clean-window rule: on, only windows with no yield
#: point count (mine_contract_positions.clean_spacings). Off by default until the
#: contract guard is yield-window aware. CLEAN_ENV overrides ("0"/"1").
#: Independent of the pressed rule, which applies on top.
CLEAN_WINDOWS = False
CLEAN_ENV = "SASS_SCHED_CONTRACT_CLEAN"

try:
    from rsi_core import forksafe as _forksafe
except ImportError:     # loaded alone where rsi_core is not importable: a plain lock
    _forksafe = None
# Free in every forked child (rsi_core.forksafe.fresh): a serve's zygote keeps this module, its floors and its copy of
# resolve.py (_resolve) loaded and forks a child per op, which must never inherit the lock held.
_LOCK = _forksafe.fresh(threading.Lock()) if _forksafe else threading.Lock()
_CACHE: Dict[tuple, "Floors"] = {}


def pressed_rule() -> bool:
    """``$SASS_SCHED_CONTRACT_PRESSED`` ("0"/"1") else PRESSED_RULE; other values raise ValueError."""
    v = os.environ.get("SASS_SCHED_CONTRACT_PRESSED", "").strip()      # == PRESSED_ENV
    if not v:
        return bool(PRESSED_RULE)
    if v in ("0", "1"):
        return v == "1"
    raise ValueError("%s=%r: use 0 (the mined minima) or 1 (the pressed rule)" % (PRESSED_ENV, v))


def clean_rule() -> bool:
    """``$SASS_SCHED_CONTRACT_CLEAN`` ("0"/"1") else CLEAN_WINDOWS; other values raise ValueError."""
    v = os.environ.get("SASS_SCHED_CONTRACT_CLEAN", "").strip()        # == CLEAN_ENV
    if not v:
        return bool(CLEAN_WINDOWS)
    if v in ("0", "1"):
        return v == "1"
    raise ValueError("%s=%r: use 0 (every window) or 1 (clean windows)" % (CLEAN_ENV, v))


def rules() -> Tuple[bool, bool]:
    return pressed_rule(), clean_rule()


def _base(v, clean: bool) -> tuple:
    """(minimum, reads, reads at it) of a stored row under the window rule: the
    clean minimum and clean reads (a key without clean reads, or an old-layout
    row, keeps its every-window facts)."""
    v = tuple(v)
    if clean and len(v) >= 15:
        return (v[8], v[9] or v[1], v[10])
    return (v[0], v[1], v[2])


def _eff(v, pressed: bool, clean: bool = False) -> tuple:
    """(value, reads, reads at value) of a stored row: the applied value with
    the pressed rule on, else the minimum."""
    v = tuple(v)
    b = _base(v, clean)
    if not pressed or len(v) < 4:
        return b
    a = v[11] if clean and len(v) >= 15 else v[3]
    return (a, b[1], b[2] if a == b[0] else 0)


POSITIONS_SCHEMA = "sass-isa/timing_contract_positions@3"


def law_sha(law_path: Optional[str] = None) -> str:
    """Digest of what the floors read: law.json minus its contract objects, plus
    identical.json. Cached per file identity."""
    lp = law_path or os.path.join(HERE, "law.json")
    idn = os.path.join(HERE, "identical.json")
    key = ("law_sha", _ident(lp), _ident(idn) if os.path.isfile(idn) else None)
    hit = _R.get(key) if law_path is None else None
    if hit is None:
        with open(lp, encoding="utf-8") as f:
            law = json.load(f)
        h = hashlib.sha256(json.dumps(strip(law), sort_keys=True).encode())
        if os.path.isfile(idn):
            with open(idn, "rb") as f:
                h.update(f.read())
        hit = h.hexdigest()
        if law_path is None:
            _R[key] = hit
    return hit


def window_rule() -> str:
    """The census window rule digest (sass_sched.fast.WINDOW_RULE)."""
    import sys
    stall = os.path.join(os.path.dirname(HERE), "tools", "stall")
    if stall not in sys.path:
        sys.path.insert(0, stall)
    from sass_sched.fast import WINDOW_RULE
    return WINDOW_RULE


def check_positions(cd: dict, arch: str, pressed: bool, clean: bool = False) -> None:
    """Refuse (ValueError) a position file mined for another schema, another
    law (pressed rule on), missing a guard pool row, or under another window
    rule (clean rule on)."""
    rows = (cd.get("archs") or {}).get(arch)
    if not rows:
        return
    if cd.get("schema") != POSITIONS_SCHEMA:
        raise ValueError("contract_positions.json is %r, not %s: regenerate it (mine_contract_positions.py)"
                         % (cd.get("schema"), POSITIONS_SCHEMA))
    if pressed:
        got = ((cd.get("_prov") or {}).get(arch) or {}).get("law_sha")
        if got != law_sha():
            raise ValueError("contract_positions.json's applied values for %s come from another law "
                             "(law_sha %s, law.json is %s): rerun mine_contract_positions.py (--from-dump) "
                             "or set SASS_SCHED_CONTRACT_PRESSED=0" % (arch, got, law_sha()))
    if clean:
        got = ((cd.get("_prov") or {}).get(arch) or {}).get("window_rule")
        if got != window_rule():
            raise ValueError("contract_positions.json's clean columns for %s were mined under window rule %r, "
                             "not %r: rerun mine_contract_positions.py over the pools, or set "
                             "SASS_SCHED_CONTRACT_CLEAN=0" % (arch, got, window_rule()))


def _aggregate(values: dict) -> tuple:
    """(positions, pos_sig, pos_pair, pos_exact, pos_root, pos_prod) pools over
    ``{key: (value, reads, at value)}``, each [least, reads, at it, first key]."""
    pos_sig: Dict[tuple, list] = {}
    pos_pair: Dict[tuple, list] = {}
    pos_exact: Dict[tuple, list] = {}
    pos_root: Dict[tuple, list] = {}
    pos_prod: Dict[tuple, list] = {}
    for k, v in values.items():
        p, kd, c, pd, cr = k.split("|")
        for agg, key in ((pos_sig, (sig(p), kd, sig(c), pd, cr)), (pos_pair, (sig(p), kd, sig(c))),
                         (pos_exact, (p, kd, c)), (pos_root, (sig(p), kd, c.split(".", 1)[0])),
                         (pos_prod, (sig(p), kd))):
            a = agg.get(key)
            if a is None:
                agg[key] = [v[0], v[1], v[2], k]
                continue
            if v[0] < a[0]:
                a[0], a[2], a[3] = v[0], v[2], k
            elif v[0] == a[0]:
                a[2] += v[2]
            a[1] += v[1]
    return values, pos_sig, pos_pair, pos_exact, pos_root, pos_prod


_R = {}
#: floor statuses the pressed rule may lower to
MEASURED = frozenset({"measured", "CONFIRMED"})
_WIDE_MODS = frozenset({"64", "U64", "S64"})


def _resolve():
    R = _R.get("mod")
    if R is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location("_timing_resolve_for_contract_floor",
                                                      os.path.join(HERE, "resolve.py"))
        R = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(R)
        _R["mod"] = R
    return R


def law_floor(arch: str, producer: str, kind: str, consumer: str) -> Tuple[Optional[int], bool, str]:
    """The law's RAW floor for the exact pair: ``(value, measured, why)``, the
    largest of the predicate guard / data distances, the producer's raw fields,
    the 64-bit bound, every pair-table entry naming the pair, and a warp MMA's
    operand reads. ``measured``: that value is measured / CONFIRMED and the
    consumer's pipe is measured (else the pressed rule must not use it). Cached."""
    key = (arch, producer, kind, consumer)
    hit = _R.get(key)
    if hit is not None:
        return hit
    R = _resolve()

    def val(f):
        if not isinstance(f, dict):
            return None
        x = f.get("value")
        return x if isinstance(x, (int, float)) and not isinstance(x, bool) else None
    cands: List[Tuple[float, Optional[str], str]] = []
    why = ""
    try:
        E = R.law()["archs"].get(arch) or {}
        fw = E.get("forward") or {}
        if kind in ("P.D", "UP.D"):
            g = R.guard_read(arch, consumer, producer) if kind == "P.D" else None
            if val(g) is not None:
                cands.append((val(g), g.get("status"), "guard_read"))
        r = R.resolve(arch, producer)
        if kind.endswith(".G"):
            fields = ("pred_guard",)
        elif kind.endswith(".D"):
            fields = ("pred_data",)
        else:
            fields = ("raw_same", "raw_cross", "raw_far", "raw_d0", "raw_d1", "raw_acc")
        for f in fields:
            if val(r.get(f)) is not None:
                cands.append((val(r[f]), r[f].get("status"), f))
        if kind in ("R", "UR") and cands:
            if any(_WIDE_MODS & set(x.split(".")[1:]) for x in (producer, consumer)):
                wb = fw.get("wide_bound")
                if val(wb) is not None:
                    cands.append((val(wb), wb.get("status"), "wide_bound"))
            for tb in ("lsu_pairs", "half_pairs", "class_b_pairs"):
                t = fw.get(tb) or {}
                kk = t.get("_key") or {}
                pk = "%s|%s" % (R.pair_key(producer, kk.get("producer_mods") or ()),
                                R.pair_key(consumer, kk.get("consumer_mods") or ()))
                st0 = (t.get("_prov") or {}).get("status") if isinstance(t.get("_prov"), dict) else None
                for ek, e in t.items():
                    if isinstance(e, dict) and (ek == pk or ek.startswith(pk + "|")) and val(e) is not None:
                        cands.append((val(e), e.get("status") or st0, "%s:%s" % (tb, ek)))
            mi = R.mma_in(arch, consumer)
            for pos, f in ((mi or {}).get("positions") or {}).items():
                if val(f) is not None:
                    cands.append((val(f), f.get("status"), "raw_in:%s" % pos))
        cp = R.resolve(arch, consumer).get("pipe")
        cons_ok = isinstance(cp, dict) and cp.get("status") in MEASURED
        if not cons_ok:
            why = "the consumer form %s has no measured pipe" % consumer
    except Exception as e:                    # noqa: BLE001 - no floor: the rule stays off
        cands, cons_ok, why = [], False, "%s: %s" % (type(e).__name__, e)
    if not cands:
        out = (None, False, why or "the law has no RAW value for the pair")
    else:
        v = max(c[0] for c in cands)
        src = [c for c in cands if c[0] == v]
        ok = any(c[1] in MEASURED for c in src) and cons_ok
        out = (int(v), ok, why or ("" if ok else "the floor %s is %s" % (v, "/".join(
            "%s %s" % (c[2], c[1]) for c in src))))
    _R[key] = out
    return out


def opcode(text: str) -> str:
    """Full opcode token (strict key): guard, ``.reuse`` and ``;`` removed."""
    parts = text.strip().split(None, 1)
    if parts and parts[0].startswith("@"):
        parts = parts[1].split(None, 1) if len(parts) > 1 else []
    return parts[0].replace(".reuse", "").rstrip(";") if parts else ""


def sig(mnemonic: str) -> str:
    """The census sig key (mined key): root plus salient modifiers."""
    p = opcode(mnemonic).split(".")
    keep = [m for m in p[1:] if m in SALIENT]
    return ".".join([p[0]] + keep)


def paths(floors_full: Optional[str] = None, floors_strict: Optional[str] = None) -> Tuple[str, str]:
    """(floors_full, floors_strict): explicit, else $SASS_SCHED_DATA's, else the pinned copies."""
    out = []
    for given, name in ((floors_full, FLOORS_FULL), (floors_strict, FLOORS_STRICT)):
        if given:
            out.append(given)
            continue
        d = os.environ.get("SASS_SCHED_DATA")
        out.append(os.path.join(d, name) if d else os.path.join(TRACKED, name))
    return out[0], out[1]


def available(floors_full: Optional[str] = None, floors_strict: Optional[str] = None) -> bool:
    return all(os.path.isfile(p) for p in paths(floors_full, floors_strict))


class Floors:
    """One arch's tiers: ``mined[cls][(psk, kind, csk)] = (floor, n)`` and
    ``strict[cls][(pfs, kind, cfs)] = (floor, n, n_at_floor)``."""

    def __init__(self, arch: str, full: dict, strict: dict, ident: dict, positions: Optional[dict] = None,
                 pools: Optional[dict] = None, pressed: Optional[bool] = None, clean: Optional[bool] = None):
        self.arch = arch
        self.ident = ident
        self._args = (arch, full, strict, ident, positions, pools)
        self._every = None
        self.pressed = pressed_rule() if pressed is None else bool(pressed)
        self.clean = clean_rule() if clean is None else bool(clean)
        self.rows = {k: tuple(v) for k, v in (positions or {}).items()}
        #: the position tier pooled without the pressed rule: the rule-off values and the
        #: cap on every value with it on
        self.off = _aggregate({k: _base(v, self.clean) for k, v in self.rows.items()})
        self.off_positions = self.off[0]
        #: position keys and pools: applied values with the pressed rule on, else minima
        if not self.pressed:
            agg = self.off
        else:
            agg = _aggregate({k: _eff(v, True, self.clean) for k, v in self.rows.items()})
        (self.positions, self.pos_sig, self.pos_pair, self.pos_exact, self.pos_root,
         self.pos_prod) = agg
        #: guard pools judged on their own reads (the file's ``pools``)
        self.pool_rows = {k: tuple(v) for k, v in (pools or {}).items()}
        if self.pressed and any(len(v) >= 4 for v in self.rows.values()):
            # a missing pool row would serve its keys' least value, below its own floor
            need = {"%s|%s|%s" % k for k in self.off[4]} | {"%s|%s|*" % k for k in self.off[5]}
            miss = sorted(need - set(self.pool_rows))
            if miss:
                raise ValueError("contract: %d guard pools have no row (%s ...): regenerate "
                                 "contract_positions.json" % (len(miss), ", ".join(miss[:3])))
            # a pool's reads are its keys' under either window rule; only its value is its own
            allr = self.off if not self.clean else _aggregate({k: _base(v, False) for k, v in self.rows.items()})
            for pk, v in self.pool_rows.items():
                s_, kd, c = pk.split("|")
                key = (s_, kd) if c == "*" else (s_, kd, c)
                j = 5 if c == "*" else 4
                agg_, a, al = (self.pos_prod if j == 5 else self.pos_root), self.off[j].get(key), allr[j].get(key)
                if a is None or _base(v, self.clean)[0] != a[0] or v[1] != al[1]:
                    raise ValueError("contract: pool %s does not match the position rows" % pk)
                e = _eff(v, True, self.clean)
                agg_[key] = [e[0], a[1], e[2], a[3]]
        if self.pressed:
            # a pool never falls below min(unlowered value, largest applied key value)
            top: List[Dict[tuple, int]] = [dict() for _ in range(6)]
            for k, v in self.positions.items():
                p, kd, c, pd, cr = k.split("|")
                for j, key in ((1, (sig(p), kd, sig(c), pd, cr)), (2, (sig(p), kd, sig(c))), (3, (p, kd, c)),
                               (4, (sig(p), kd, c.split(".", 1)[0])), (5, (sig(p), kd))):
                    if v[0] > top[j].get(key, -1):
                        top[j][key] = v[0]
            for j, tab in ((1, self.pos_sig), (2, self.pos_pair), (3, self.pos_exact), (4, self.pos_root),
                           (5, self.pos_prod)):
                for key, a in tab.items():
                    bound = min(self.off[j][key][0], top[j][key])
                    if a[0] < bound:
                        tab[key] = [bound, a[1], self.off[j][key][2] if bound == self.off[j][key][0] else 0, a[3]]
        ns = (full.get("_meta") or {}).get("n") or {}
        self.mined: Dict[str, dict] = {}
        self.strict: Dict[str, dict] = {}
        for c in CLASSES:
            nc = ns.get(c) or {}
            self.mined[c] = {k[1:]: (v, nc.get(k)) for k, v in (full.get(c) or {}).items() if k[0] == arch}
            self.strict[c] = {k[1:]: tuple(v) for k, v in ((strict.get("floors") or {}).get(c) or {}).items()
                              if k[0] == arch}


def _ident(path: str) -> tuple:
    """A file's identity for the memos here: its name and the sha256 of its bytes, from
    rsi_core.identity's digests, which are memoized by the full stat and never trusted on a stat
    taken within a clock tick of a change. So a rewrite that keeps the size and the mtime is read
    again, and a touch or a copy of the same bytes is not."""
    from rsi_core import identity
    return (os.path.basename(path), identity.digest(path))


def _named(path: str, data: bytes) -> tuple:
    """_ident of the bytes that were read from ``path``."""
    return (os.path.basename(path), hashlib.sha256(data).hexdigest())


def _read(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


def _floors_from_native(lib, arch: str, pf: str, ps: str, pc: str, pressed: bool,
                        clean: bool) -> Tuple[Floors, Optional[str]]:
    """libtiming's Floors, and the md5 of the position file's bytes it read (None when it read none)."""
    import ctypes
    ls = law_sha() if pressed else None
    wr = window_rule() if clean else None
    pfb, psb, ab = pf.encode("utf-8"), ps.encode("utf-8"), arch.encode("utf-8")
    pcb = pc.encode("utf-8") if pc else None
    lsb = ls.encode("utf-8") if ls is not None else None
    wrb = wr.encode("utf-8") if wr is not None else None
    ptr, n, cap = ctypes.POINTER(ctypes.c_uint8)(), ctypes.c_size_t(), ctypes.c_size_t()
    rc = lib.timing_contract_floors_packed(
        ab, len(ab), pfb, len(pfb), psb, len(psb),
        pcb, len(pcb) if pcb is not None else 0,
        1 if pressed else 0, 1 if clean else 0,
        lsb, len(lsb) if lsb is not None else 0,
        wrb, len(wrb) if wrb is not None else 0,
        ctypes.byref(ptr), ctypes.byref(n), ctypes.byref(cap),
    )
    # a pickle or file libtiming does not read as Python does, or an error of its own, refuses: Python answers
    d = _resolve()._unpack_native_call(lib, rc, ptr, n, cap)
    fl = Floors.__new__(Floors)
    fl.arch = arch
    fl.ident = d["ident"]
    fl._args = None
    # a clean Floors' every-window tier, worked out now from the same files, as Python's comes from the bytes it
    # read: worked out later by path, a file replaced or removed meanwhile would mix two files' floors or raise
    fl._every = _floors_from_native(lib, arch, pf, ps, pc, pressed, False)[0] if clean else None
    fl.pressed = pressed
    fl.clean = clean
    fl.rows = d["rows"]
    fl.pool_rows = d["pool_rows"]
    fl.off = d["off"]
    fl.off_positions = fl.off[0]
    agg = fl.off if not pressed else d["agg"]
    (fl.positions, fl.pos_sig, fl.pos_pair, fl.pos_exact, fl.pos_root, fl.pos_prod) = agg
    fl.mined = d["mined"]
    fl.strict = d["strict"]
    return fl, d["pos_md5"]


def _made_key(arch: str, pf: str, ps: str, pc: str, full_b: bytes, strict_b: bytes, pos_b: Optional[bytes],
              key: tuple) -> tuple:
    """The key a Floors is kept under: the digests of the bytes it was made from, so a file rewritten after the
    lookup's key was taken leaves the new floors under the new bytes' key, never the old one's."""
    return (arch, _named(pf, full_b), _named(ps, strict_b), None if pos_b is None else _named(pc, pos_b)) + key[4:]


def _keep(made: tuple, fl: Floors) -> None:
    with _LOCK:
        _CACHE[made] = fl


def _keep_native(arch: str, pf: str, ps: str, pc: str, fl: Floors, pos_md5: Optional[str], key: tuple) -> None:
    """Keep libtiming's Floors under the bytes it was made from. libtiming reads the files by path itself, so they
    are read again here and kept under only if their md5s are the ones it reports: a file that changed during the
    call, even one changed back, never leaves another file's floors under its key."""
    try:
        full_b, strict_b = _read(pf), _read(ps)
        pos_b = _read(pc) if pc and os.path.isfile(pc) else None
    except OSError:     # a file gone since libtiming read it: the answer stands, and is not kept
        return
    read = (hashlib.md5(full_b).hexdigest(), hashlib.md5(strict_b).hexdigest(),
            None if pos_b is None else hashlib.md5(pos_b).hexdigest())
    if read == (fl.ident["floors_full"]["md5"], fl.ident["floors_strict"]["md5"], pos_md5):
        _keep(_made_key(arch, pf, ps, pc, full_b, strict_b, pos_b, key), fl)


def _floors_made(arch: str, pf: str, ps: str, pc: str, pressed: bool, clean: bool,
                 key: tuple) -> Tuple[Floors, tuple]:
    """Python's Floors and the key to keep it under (_made_key)."""
    full_b, strict_b = _read(pf), _read(ps)
    full, strict = pickle.loads(full_b), pickle.loads(strict_b)
    ident = {"floors_full": {"name": os.path.basename(pf), "md5": hashlib.md5(full_b).hexdigest()},
             "floors_strict": {"name": os.path.basename(ps), "md5": hashlib.md5(strict_b).hexdigest()},
             "min_val_n": strict.get("min_val_n"), "min_n": strict.get("min_n")}
    cen = pools = pos_b = None
    if pc and os.path.isfile(pc):
        pos_b = _read(pc)
        cd = json.loads(pos_b)
        check_positions(cd, arch, pressed, clean)
        cen = (cd.get("archs") or {}).get(arch)
        pools = (cd.get("pools") or {}).get(arch)
        if cen is not None:
            ident["positions"] = dict(cd.get("_prov") or {}, file=os.path.basename(pc),
                                      md5=hashlib.md5(pos_b).hexdigest(),
                                      pressed_rule=pressed, clean_rule=clean)
    fl = Floors(arch, full, strict, ident, cen, pools, pressed, clean)
    return fl, _made_key(arch, pf, ps, pc, full_b, strict_b, pos_b, key)


def _floors_py(arch: str, pf: str, ps: str, pc: str, pressed: bool, clean: bool, key: tuple) -> Floors:
    fl, made = _floors_made(arch, pf, ps, pc, pressed, clean, key)
    _keep(made, fl)
    return fl


def _same_floors(a: Floors, b: Floors) -> bool:
    """Whether two Floors hold the same tables, each dict in the same order too, since a caller that walks one sees
    its order."""
    same = _resolve()._native_mod().values_equal
    return (
        a.arch == b.arch and a.pressed == b.pressed and a.clean == b.clean
        and same(a.ident, b.ident) and same(a.rows, b.rows) and same(a.pool_rows, b.pool_rows)
        and same(a.off, b.off) and same(a.positions, b.positions)
        and same(a.pos_sig, b.pos_sig) and same(a.pos_pair, b.pos_pair)
        and same(a.pos_exact, b.pos_exact) and same(a.pos_root, b.pos_root)
        and same(a.pos_prod, b.pos_prod) and same(a.mined, b.mined) and same(a.strict, b.strict)
    )


def floors(arch: str, floors_full: Optional[str] = None, floors_strict: Optional[str] = None,
           positions: Optional[str] = None, pressed: Optional[bool] = None,
           clean: Optional[bool] = None) -> Floors:
    """The arch's tiers, cached per file identity and rule states.
    ``positions``: the position file (default contract_positions.json; "" none)."""
    pf, ps = paths(floors_full, floors_strict)
    pc = POSITIONS if positions is None else positions
    for p in (pf, ps):
        if not os.path.isfile(p):
            raise FileNotFoundError(
                "contract: floors artifact %s missing (set SASS_SCHED_DATA to the sass_sched bundle, "
                "or pass floors_full= / floors_strict=)" % p)
    pressed = pressed_rule() if pressed is None else bool(pressed)
    clean = clean_rule() if clean is None else bool(clean)
    # the mode is part of the key, so a Floors one mode built never answers for another (shadow-strict would
    # otherwise return Python's without loading libtiming, and 0 could return libtiming's)
    m = (os.environ.get("TIMING_NATIVE") or "").strip().lower()
    key = (arch, _ident(pf), _ident(ps), _ident(pc) if pc and os.path.isfile(pc) else None, pressed, clean,
           law_sha() if pressed else None, m)
    with _LOCK:
        hit = _CACHE.get(key)
    if hit is not None:
        return hit
    if m != "0":
        mode_ = m or "auto"
        res = _resolve()
        nt, lib = res._native_lib(mode_)
        if lib is not None:
            def native():
                return res._call_native(nt, lambda: _floors_from_native(lib, arch, pf, ps, pc, pressed, clean))

            if mode_ in ("shadow", "shadow-strict"):
                try:
                    nat_fl = native()[0]
                except res._Refused as e:
                    nat_fl = e
                try:
                    py_fl, made = _floors_made(arch, pf, ps, pc, pressed, clean, key)
                except Exception as e:  # noqa: BLE001
                    if not isinstance(nat_fl, res._Refused):
                        res._shadow_differs(mode_, f"TIMING_NATIVE={mode_} (contract.floors {arch}): libtiming "
                                                   f"answered where Python raised {e!r}")
                    raise
                if isinstance(nat_fl, res._Refused):
                    differs = (f"TIMING_NATIVE={mode_} (contract.floors {arch}): libtiming refused where Python "
                               f"answers: {nat_fl}")
                elif not _same_floors(nat_fl, py_fl):
                    differs = f"TIMING_NATIVE={mode_} (contract.floors {arch}): mismatch"
                else:
                    differs = None
                if differs:
                    res._shadow_differs(mode_, differs)
                else:   # kept only once libtiming agreed, so a call after a difference is checked again
                    _keep(made, py_fl)
                return py_fl
            try:
                fl, pos_md5 = native()
            except res._Refused:
                return _floors_py(arch, pf, ps, pc, pressed, clean, key)
            _keep_native(arch, pf, ps, pc, fl, pos_md5, key)
            return fl
    return _floors_py(arch, pf, ps, pc, pressed, clean, key)


def _none(reason: str, pair_: Optional[list] = None) -> dict:
    out = {"value": None, "source": None, "samples": 0, "samples_at_value": None, "reason": reason}
    if pair_ is not None:
        out["pair"] = pair_
    return out


def _floor(fl: Floors, arch: str, pfs: str, cfs: str, kind: str, cls: str) -> dict:
    if cls == "raw":
        pr = [pfs, kind, cfs]
        mm = fl.mined["raw"].get((sig(pfs), kind.split(".")[0], sig(cfs)))
        ss = fl.strict["raw"].get((pfs, kind, cfs))
    else:
        pr = [pfs, cfs]
        mm = fl.mined[cls].get((sig(pfs), sig(cfs)))
        ss = fl.strict[cls].get((pfs, cfs))
    if mm is None and ss is None:
        return _none("no NVIDIA %s sample for %s -> %s (%s)"
                     % (arch, pfs, cfs, kind if cls == "raw" else cls), pr)
    if ss is not None and (mm is None or ss[0] >= mm[0]):
        return {"value": int(ss[0]), "source": "floors", "floor_tier": "strict", "samples": ss[1],
                "samples_at_value": ss[2], "pair": pr}
    out = {"value": int(mm[0]), "source": "floors", "floor_tier": "mined", "samples": mm[1] or 0,
           "samples_at_value": None, "pair": pr}
    if cls == "raw" and kind in ROLE_KINDS:
        out["note"] = ("pooled over guard and operand reads: the strict tier has no %s key for the pair"
                       % kind)
    return out


def pair(arch: str, producer: str, consumer: str, kind: str = "R", cls: str = "raw",
         fl: Optional[Floors] = None, pos: Optional[Sequence[str]] = None) -> dict:
    """NVIDIA's contract for one exact pair: ``{value, source, samples,
    samples_at_value, pair}``, or value None with a ``reason``.

    ``pos`` None (or "any"): the STRONG value, the smallest spacing NVIDIA gives
    the producer's sig key into the consumer's root at any position
    ("root_any_position"), else into any consumer of the kind
    ("producer_any_position"), the first with STRONG_MIN_N reads (``strong``
    says whether one had them; without NVIDIA reads of the producer, the
    scheduler's floors, source "floors"). ``exact`` is the exact pair's own
    minimum. The pools reach over spellings and positions because exact pairs
    are sparse (nvcc emits SEL.64 -> SHF.L.U32 at 5 though its 290 corpus reads
    never go below 7). ``pos`` = (pdest, crole) gives the sparser INFO value at
    that position (see _pooled), never a flag on its own.

    ``producer`` / ``consumer``: mnemonics or texts. ``kind`` (raw only): "R" /
    "UR", or "P.G" / "P.D" / "UP.G" / "UP.D". ``cls``: "raw", "war" (producer
    = reader, consumer = later writer) or "waw". ``floor`` is the scheduler's
    floor beside the value; ``samples`` the pool's reads; ``samples_at_value``
    those at the value."""
    if cls not in CLASSES:
        raise ValueError("cls must be one of %s" % (CLASSES,))
    if cls == "raw" and kind not in KINDS:
        raise ValueError("kind must be one of %s (a predicate read names its role)" % (KINDS,))
    fl = fl or floors(arch)
    pfs, cfs = opcode(producer), opcode(consumer)
    out = _floor(fl, arch, pfs, cfs, kind, cls)
    if cls != "raw":
        return out
    got = (_any_position(fl, pfs, kind, cfs, out) if pos is None or pos == "any"
           else _pooled(fl, pfs, kind, cfs, out, tuple(pos)))
    if fl.clean:
        # the clean rule only raises: the every-window lookup is its floor
        # (a thin clean tier could escalate lower: MOV.64 -> FSETP.GEU.AND 13 -> 4)
        base = pair(arch, producer, consumer, kind, cls, fl=_every_window(fl), pos=pos)
        bv, gv = base.get("value"), got.get("value")
        why = "the every-window value (the clean rule only raises)"
        if bv is not None and (gv is None or bv > gv):
            return dict(base, held=why)
        if base.get("strong") and got.get("strong") is False:
            return dict(got, strong=True, held=why)
    return got


def _every_window(fl: "Floors") -> "Floors":
    """A clean Floors' every-window tier: Python's is made from the bytes the Floors was, on first use; libtiming's
    is made with the Floors (_floors_from_native)."""
    if fl._every is None:
        fl._every = Floors(*fl._args, pressed=fl.pressed, clean=False)
    return fl._every


def _pool_entry(pe: list, key: str) -> list:
    return [pe[0], pe[1], pe[2], key]


def _pools(fl: Floors, pfs: str, kind: str, cfs: str, pos: Optional[tuple]) -> List[tuple]:
    """(pool name, [value, reads, at value, from]), narrowest first. With the
    pressed rule on a value is min(mined, max(applied, law_floor)): the rule
    only lowers, and an unmeasured floor keeps the mined value."""
    out = []
    tabs = (fl.positions, fl.pos_sig, fl.pos_pair, fl.pos_exact, fl.pos_root, fl.pos_prod)
    if fl.pressed:
        fv, ok, _why = law_floor(fl.arch, pfs, kind, cfs)
        if not ok:
            tabs = fl.off
    k = "%s|%s|%s|%s|%s" % (pfs, kind, cfs, pos[0], pos[1]) if pos is not None else None
    keys = []
    if pos is not None:
        keys += [("position", 0, k), ("spelling_pooled", 1, (sig(pfs), kind, sig(cfs), pos[0], pos[1]))]
    keys += [("exact_any_position", 3, (pfs, kind, cfs)), ("sig_any_position", 2, (sig(pfs), kind, sig(cfs))),
             ("root_any_position", 4, (sig(pfs), kind, cfs.split(".", 1)[0])),
             ("producer_any_position", 5, (sig(pfs), kind))]
    for name, j, key in keys:
        pe = tabs[j].get(key)
        if pe is not None and j == 0:
            pe = _pool_entry(pe, key)
        if pe is not None and fl.pressed and tabs is not fl.off:
            off = fl.off[j].get(key)
            mined = off[0]
            v = min(mined, max(pe[0], fv))
            if v != pe[0]:
                pe = [v, pe[1], off[2] if v == mined else 0, pe[3]]
        out.append((name, pe))
    return out


def _pooled(fl: Floors, pfs: str, kind: str, cfs: str, floor: dict, pos: tuple) -> dict:
    """The INFO value at a position: the narrowest pool with STRONG_MIN_N reads,
    else the broadest (``thin``), else the floors (``thin``)."""
    # stay with the consumer's root: reads into other pipes say nothing here
    pools = [(n, pe) for n, pe in _pools(fl, pfs, kind, cfs, pos)
             if pe is not None and n != "producer_any_position"]
    hit = next(((n, pe) for n, pe in pools if pe[1] >= STRONG_MIN_N), None)
    thin = hit is None
    if hit is None and pools:
        hit = pools[-1]           # the broadest pool holds the exact reads: never above them
    if hit is None:
        return dict(floor, pos=list(pos), thin=True)
    name, pe = hit
    out = {"value": int(pe[0]), "source": name, "samples": pe[1], "samples_at_value": pe[2],
           "pair": [pfs, kind, cfs], "pos": list(pos), "from": pe[3]}
    if thin:
        out["thin"] = True
    if floor.get("value") is not None:
        out["floor"] = floor["value"]
    return out


def _any_position(fl: Floors, pfs: str, kind: str, cfs: str, floor: dict) -> dict:
    """The STRONG value: producer sig into the consumer root at any position, else
    into any consumer, first with STRONG_MIN_N reads; else widest pool / floors."""
    pools = [(n, pe) for n, pe in _pools(fl, pfs, kind, cfs, None)
             if n in ("root_any_position", "producer_any_position") and pe is not None]
    hit = next(((n, pe) for n, pe in pools if pe[1] >= STRONG_MIN_N), None)
    strong = hit is not None
    if hit is None and pools:
        hit = pools[-1]
    if hit is None:
        return dict(floor, strong=False)
    src, pe = hit
    out = {"value": int(pe[0]), "source": src, "strong": strong, "samples": pe[1], "samples_at_value": pe[2],
           "pair": [pfs, kind, cfs], "from": pe[3]}
    ex = fl.pos_exact.get((pfs, kind, cfs))
    out["exact"] = {"value": int(ex[0]), "samples": ex[1]} if ex is not None else {"value": None, "samples": 0}
    if floor.get("value") is not None:
        out["floor"] = floor["value"]
    return out


def over(arch: str, pairs: Iterable[Sequence[str]], cls: str = "raw", fl: Optional[Floors] = None,
         what: str = "member pairs") -> dict:
    """NVIDIA's minimum over member pairs ``(producer, consumer, kind[, pos])``:
    the minimum member's contract plus ``pairs``, ``members`` and ``argmin``;
    None with a reason when no member has a sample."""
    fl = fl or floors(arch)
    best, n, tot = None, 0, 0
    seen = set()
    for pk in pairs:
        pk = tuple(pk)
        if pk in seen:
            continue
        seen.add(pk)
        tot += 1
        c = pair(arch, pk[0], pk[1], pk[2] if len(pk) > 2 else "R", cls, fl,
                 pos=pk[3] if len(pk) > 3 else None)
        if c["value"] is None:
            continue
        n += 1
        if best is None or (c["value"], c["pair"]) < (best["value"], best["pair"]):
            best = c
    if best is None:
        return _none("no NVIDIA %s sample for any of the %d %s" % (arch, tot, what))
    out = {k: best.get(k) for k in ("value", "source", "floor_tier", "samples", "samples_at_value")}
    out.update(pairs=n, members=tot, argmin=best["pair"] + ([best["pos"]] if best.get("pos") else []))
    return out


def members(arch: str, test: Callable[[str, str], bool], kinds: Sequence[str] = ("R",),
            cls: str = "raw", fl: Optional[Floors] = None, what: str = "member pairs") -> dict:
    """NVIDIA's minimum over every pair of a class whose ``test(producer,
    consumer)`` holds: over position-tier reads for raw, else over strict and
    mined keys. Shaped like over() without ``members``."""
    fl = fl or floors(arch)
    cand: List[dict] = []
    if cls == "raw" and fl.positions:
        # the position tier: the floors' pooled keys carry pairing artifacts (FHADD -> FFMA mined 1)
        seen = set()
        for key, v in fl.positions.items():
            p, k, c, pd, cr = key.split("|")
            if k in kinds and test(p, c):
                seen.add((p, k, c))
                cand.append({"value": int(v[0]), "source": "position", "samples": v[1],
                             "samples_at_value": v[2], "pair": [p, k, c, [pd, cr]]})
        if cand:
            best = min(cand, key=lambda r: (r["value"], r["pair"][:3], r["pair"][3]))
            out = {k: best[k] for k in ("value", "source", "samples", "samples_at_value")}
            out.update(pairs=len(seen), argmin=best["pair"][:3] + [best["pair"][3]])
            return out
    if cls == "raw":
        for (p, k, c) in fl.strict["raw"]:
            if k in kinds and test(p, c):
                cand.append(pair(arch, p, c, k, cls, fl))
        for (p, k, c), m in fl.mined["raw"].items():
            if k in kinds and k not in ROLE_KINDS and test(p, c):
                cand.append({"value": int(m[0]), "source": "floors", "floor_tier": "mined", "samples": m[1] or 0,
                             "samples_at_value": None, "pair": [p, k, c]})
    else:
        for (p, c) in fl.strict[cls]:
            if test(p, c):
                cand.append(pair(arch, p, c, "R", cls, fl))
        for (p, c), m in fl.mined[cls].items():
            if test(p, c):
                cand.append({"value": int(m[0]), "source": "floors", "floor_tier": "mined", "samples": m[1] or 0,
                             "samples_at_value": None, "pair": [p, c]})
    cand = [r for r in cand if r["value"] is not None]
    if not cand:
        return _none("no NVIDIA %s sample for any %s" % (arch, what))
    best = min(cand, key=lambda r: (r["value"], r["pair"]))
    out = {k: best.get(k) for k in ("value", "source", "floor_tier", "samples", "samples_at_value")}
    out.update(pairs=len(cand), argmin=best["pair"])
    return out


#: arches whose law entries carry contracts
LAW_ARCHS = ("sm_120a",)

SEMANTICS = (
    "Two numbers per fixed-latency dependency spacing. CONTRACT: NVIDIA's "
    "tightest spacing for the pair, from NVIDIA's own code only: the smallest spacing (a sum of encoded "
    "stalls, not issue cycles) its sm_120a corpus ever gives the exact pair (full opcode tokens, predicate "
    "role) with the read at the entry's operand positions, over every RAW read of a fixed-latency result "
    "on every CFG path (branch targets, guarded fall-throughs, loop back edges, WARPSYNC / NANOSLEEP / "
    "YIELD, past a guarded writer; never across BAR, a read under the guarded writer's own guard, or one "
    "waiting on its scoreboard); waits and yield points count (timing/contract.py, contract_positions.json, "
    "mine_contract_positions.py). "
    "A value rests on at least 30 NVIDIA reads: a thinner exact key backs off "
    "to its sig keys at the position, then the pair / its sig keys / the producer into the consumer's root / "
    "into any consumer at any position (`source` names the pool, `samples` its reads, `thin` when none had "
    "30). The scheduler's floors stand only where NVIDIA never reads the producer; never a silicon_rules "
    "entry, a cap or an estimate; null with a reason when there is nothing. A class key's contract is "
    "NVIDIA's minimum over its member reads with their pair count and the argmin: informational, never a "
    "per-edge default (an edge's contract is contract.pair() with its operand position; without one, "
    "pair() is the STRONG value, the producer into the consumer's root at any position). OBSERVED: the "
    "entry's `value`, our silicon's largest flip over every shape, noise shapes included. A flip is a "
    "LOWER bound on the spacing a pair needs, never a safe value: the needed spacing depends on SMSP state "
    "no shape covers. CONFIRMED means reproduced (two rounds, a noise round, controls), not safe. Defaults "
    "and every correctness check use the contract; a spacing below it is an explicit opt-in unsafe mode. "
    "Where an entry is an object with a value the contract sits in it (`contract`); any other item's sits "
    "in its section's `_contract` map under its dotted path. Generated by timing/contract.py --write "
    "(idempotent); never hand-edited.")

#: sections with no contract, and why
NO_CONTRACT = {
    "issue.per_cycle / dual_issue / gap_stall1_y0 / gap_stall1_y1 / gap_stall0":
        "how the issue stage acts on an encoded stall / yield, not a spacing between two dependent "
        "rows; no floor tier keys it",
    "issue.wait_visible_after":
        "a scoreboard setter -> waiter distance: ptxas chooses it, but PairFloors has no key for it "
        "(the scheduler's guard is our silicon rule); null in the entry",
    "release.values / read_values / fixed_values, units.xu.release / read_release / ur_source, "
    "units.fp64.bubble_release / after_release, units.*.guard_off, load_level":
        "variable latency: the consumer waits on the producer's scoreboard, so no spacing is chosen "
        "(ptxas sets a barrier, not a stall)",
    "units.*.stages / dispatch, units.tensor.dispatch, pipe_map cadence / busy / peak":
        "throughput and occupancy: the hardware holds issue on a busy pipe, no dependency spacing",
    "banks": "register-bank read conflicts: the operand collector stalls, no spacing is chosen",
    "control": "branch, reconvergence and call costs, not a producer -> consumer spacing",
    "predicate.sample_before_issue": "derived (guard - forward.same), not a pair spacing",
    "domains, silicon, calibration, fixed_overrides (release-only rows)": "not spacings",
}

_WIDE64 = frozenset({"64", "U64", "S64"})
_WIDEHI = frozenset({"WIDE", "HI"})
_UP_ROLE = {"BRA": "bra", "UISETP": "chain", "UPLOP3": "chain"}


def _root(m: str) -> str:
    return m.split(".", 1)[0]


def _mods(m: str) -> List[str]:
    return m.split(".")[1:]


class _Law:
    """Mnemonic classification by the law (pipe map, domains, fixed flags)."""

    def __init__(self, arch: str, law: dict):
        # The module's one copy of resolve.py (_resolve): a law object is scanned afresh on every
        # lookup, so no _Law can see another _Law's law through that copy's caches.
        R = self.R = _resolve()
        raw = json.dumps(law, ensure_ascii=False).encode()
        self.ref = R.law_from_bytes(raw, "law being annotated")
        self.arch = arch
        self.E = law["archs"][arch]
        dm = self.E.get("domains") or {}
        self.alu = frozenset(dm.get("alu") or ())
        self.fma = frozenset(dm.get("fma") or ())
        self.class_b = frozenset(dm.get("class_b") or ())
        self.fo = (self.E.get("fixed_overrides") or {}).get("values") or {}
        self._m: Dict[str, Tuple[Optional[str], bool]] = {}

    def unit(self, m: str) -> Tuple[Optional[str], bool]:
        hit = self._m.get(m)
        if hit is None:
            try:
                r = self.R.resolve(self.arch, m, path=self.ref)
                u = (r.get("pipe") or {}).get("value") if isinstance(r.get("pipe"), dict) else None
                hit = (u, bool(r.get("fixed")))
            except Exception:
                hit = (None, False)
            self._m[m] = hit
        return hit

    def override(self, m: str) -> Optional[str]:
        return self.R._lookup_kv(self.fo, m)[0] if self.fo else None

    def vec_fixed(self, m: str) -> bool:
        u, fx = self.unit(m)
        return fx and u in ("alu", "fma", "fmaheavy") and _root(m) not in self.R.MMA_ROOTS \
            and self.override(m) is None

    def uni_fixed(self, m: str) -> bool:
        u, fx = self.unit(m)
        return fx and u == "uniform" and self.override(m) is None

    def pred_fixed(self, m: str) -> bool:
        u, fx = self.unit(m)
        return fx and u in ("alu", "fma", "fmaheavy") and _root(m) not in self.R.MMA_ROOTS

    def dom(self, m: str) -> Optional[str]:
        r = _root(m)
        if r in self.class_b or r in self.fma:
            return "fma"
        if r in self.alu:
            return "alu"
        u, _fx = self.unit(m)
        return {"alu": "alu", "fma": "fma", "fmaheavy": "fma", "uniform": "uniform"}.get(u)

    def on_fixed(self, m: str) -> bool:
        return self.unit(m)[0] in ("alu", "fma", "fmaheavy", "uniform")

    def known_unit(self, m: str) -> bool:
        return self.unit(m)[0] is not None

    def form(self, f: str, m: str) -> bool:
        return self.R._form_match(f, _root(m), _mods(m))

    def best_form(self, forms: Iterable[str], m: str) -> Optional[str]:
        hit = [f for f in forms if self.form(f, m)]
        return max(hit, key=lambda f: (len(f.split(".")), f)) if hit else None

    def mma(self, m: str) -> bool:
        return _root(m) in self.R.MMA_ROOTS

    def d_type(self, m: str) -> Optional[str]:
        return self.R.mma_d_type(m)


def _obj(c: dict) -> dict:
    keys = ("value", "source", "floor_tier", "samples", "samples_at_value", "pair", "pos", "pairs", "members",
            "argmin", "strong", "exact",
            "positions", "thin", "from", "floor", "note", "reason")
    return {k: c[k] for k in keys if c.get(k) is not None or k == "value"}


def _spellings(e: dict) -> Tuple[List[str], List[str]]:
    sp = e.get("spellings") or {}
    return list(sp.get("producer") or ()), list(sp.get("consumer") or ())


def _pair_kind(m: str) -> str:
    r = _root(m)
    return "UR" if r.startswith("U") or r == "R2UR" else "R"


_LSU_ROLE = {"address": "A0h0", "address_hi": "A0h1", "address_ur_hi": "A0h1", "data": "D1h0"}


def _lsu_pos(key: str, p: str, c: str) -> Optional[Tuple[str, str]]:
    """The census position of an lsu_pairs slot (resolve._pair_candidates' mapping)."""
    slot = key.split("|", 2)[2] if key.count("|") >= 2 else ""
    base, _, u = slot.partition("|")
    if _root(c) == "SHFL":
        cr = {"data": "D0h0", "lane": "D1h0"}.get(base)
    elif base == "data":
        cr = "D1h%d" % (int(u[1:]) if u.startswith("u") and u[1:].isdigit() else 0)
    else:
        cr = _LSU_ROLE.get(base)
    if cr is None:
        return None
    wide = bool((_WIDE64 | {"WIDE"}) & set(_mods(p)))
    return ("d0h%s" % cr[-1] if wide else "d0h0", cr)


def _entry(arch: str, groups: List[List[tuple]], fl: Floors) -> dict:
    """A per-pair entry's contract: the largest over its positions of NVIDIA's
    minimum over the timed spellings."""
    best = None
    for g in groups:
        c = pair(arch, g[0][0], g[0][1], g[0][2], fl=fl, pos=g[0][3]) if len(g) == 1 else \
            over(arch, g, fl=fl, what="timed spellings")
        if best is None or (c["value"] is not None and (best["value"] is None or c["value"] > best["value"])):
            best = c
    if len(groups) > 1 and best is not None:
        best = dict(best, positions=len(groups))
    return best


def contracts(law: dict, arch: str, fl: Optional[Floors] = None) -> List[Tuple[Tuple[str, ...], object, dict]]:
    """[(path, observed, contract)] for every dependency spacing of ``arch``'s law."""
    fl = fl or floors(arch)
    X = _Law(arch, law)
    E = X.E
    out: List[Tuple[Tuple[str, ...], object, dict]] = []

    def add(path, observed, c):
        out.append((tuple(path), observed, _obj(c)))

    def cls_(test, kinds=("R",), what="member pairs", cls="raw"):
        return members(arch, test, kinds, cls, fl, what)

    # ---- forward: the class values, then the per-pair tables
    fw = E.get("forward") or {}
    nw = lambda m: not (_WIDE64 | _WIDEHI) & set(_mods(m))           # noqa: E731
    cb = lambda m: _root(m) in X.class_b                             # noqa: E731
    if "same" in fw:
        add(("forward", "same"), fw["same"], cls_(
            lambda p, c: X.vec_fixed(p) and X.vec_fixed(c) and X.dom(p) == X.dom(c)
            and not cb(p) and not cb(c) and nw(p) and nw(c), what="same-domain fixed pairs"))
    if "cross" in fw:
        add(("forward", "cross"), fw["cross"], cls_(
            lambda p, c: X.vec_fixed(p) and X.vec_fixed(c) and X.dom(p) != X.dom(c)
            and not cb(p) and not cb(c) and nw(p) and nw(c), what="cross-domain fixed pairs"))
    xu_c = lambda m: X.unit(m)[0] == "xu"                            # noqa: E731
    for k in ("to_xu",):
        if isinstance(fw.get(k), dict):
            add(("forward", k), fw[k].get("value"), cls_(
                lambda p, c: X.vec_fixed(p) and not cb(p) and nw(p) and xu_c(c),
                what="fixed producer -> XU consumer pairs"))
    if isinstance(fw.get("class_b_bound"), dict):
        add(("forward", "class_b_bound"), fw["class_b_bound"].get("value"), cls_(
            lambda p, c: X.vec_fixed(p) and X.vec_fixed(c) and (cb(p) or cb(c))
            and not (_WIDE64 & (set(_mods(p)) | set(_mods(c)))), what="pairs with a class-B end"))
    if isinstance(fw.get("wide_bound"), dict):
        add(("forward", "wide_bound"), fw["wide_bound"].get("value"), cls_(
            lambda p, c: X.vec_fixed(p) and X.vec_fixed(c)
            and bool(_WIDE64 & (set(_mods(p)) | set(_mods(c)))), what="pairs with a 64-bit end"))
    for tb in ("lsu_pairs", "half_pairs", "class_b_pairs"):
        for key, e in (fw.get(tb) or {}).items():
            if key.startswith("_") or not isinstance(e, dict):
                continue
            ps, cs = _spellings(e)
            if not ps or not cs:
                add(("forward", tb, key), e.get("value"), _none("the entry names no timed spellings"))
                continue
            if tb == "lsu_pairs":
                pos = {p: [_lsu_pos(key, p, q) for q in cs] for p in ps}
                mem = lambda i: [(p, q, _pair_kind(p), pos[p][j]) for p in ps  # noqa: E731
                                 for j, q in enumerate(cs)]
                add(("forward", tb, key), e.get("value"), _entry(arch, [mem(0)], fl))
            else:
                where = [(d, r) for d in (e.get("pdest") or ["d0h0"]) for r in (e.get("roles") or ())] or [None]
                add(("forward", tb, key), e.get("value"), _entry(
                    arch, [[(p, q, "R", w) for p in ps for q in cs] for w in where], fl))
    dm = fw.get("to_dmma")
    if isinstance(dm, dict):
        prods = list(dm.get("producers") or ())
        c = cls_(lambda p, q: _root(q) == "DMMA" and any(X.form(f, p) and sig(f) == sig(p) for f in prods),
                 what="measured producer -> DMMA pairs")
        for s, v in (dm.get("per_source") or {}).items():
            add(("forward", "to_dmma", "per_source", s), v, c)

    # ---- predicate: guard / data, per consumer, per producer and consumer
    pr = E.get("predicate") or {}
    if pr:
        readers = frozenset(pr.get("guard_readers") or ())
        w64 = lambda m: bool(_WIDE64 & set(_mods(m)))              # noqa: E731

        def guard_test(wide):
            return lambda p, c: X.pred_fixed(p) and w64(p) == wide

        for k, wide in (("guard", False), ("guard64", True)):
            if k in pr:
                g = members(arch, guard_test(wide), ("P.G",), fl=fl, what="@P guard reads")
                o = members(arch, lambda p, c, w=wide: X.pred_fixed(p) and w64(p) == w and _root(c) in readers,
                            ("P.D",), fl=fl, what="guard-reader operand reads")
                c = min([x for x in (g, o) if x["value"] is not None],
                        key=lambda x: (x["value"], x["argmin"]), default=None)
                if c is not None:
                    c = dict(c, pairs=(g.get("pairs") or 0) + (o.get("pairs") or 0))
                else:
                    c = _none("no NVIDIA %s sample for any %s-bit fixed producer -> guard read"
                              % (arch, "64" if wide else "32"))
                add(("predicate", k), pr[k], c)
        for k, wide in (("data", False), ("data64", True)):
            if k in pr:
                add(("predicate", k), pr[k], members(
                    arch, lambda p, c, w=wide: X.pred_fixed(p) and w64(p) == w and _root(c) not in readers,
                    ("P.D",), fl=fl, what="predicate operand reads"))
        dp = pr.get("data_pairs") or {}
        for form, vals in dp.items():
            if form.startswith("_") or not isinstance(vals, list):
                continue
            for i, wide in enumerate((False, True)[:len(vals)]):
                add(("predicate", "data_pairs", form, str(i)), vals[i], members(
                    arch, lambda p, c, w=wide, f=form: X.pred_fixed(p) and w64(p) == w
                    and X.best_form(dp, c) == f, ("P.D",), fl=fl,
                    what="%s-bit producer -> %s operand reads" % ("64" if wide else "32", form)))
        dpp = pr.get("data_producer_pairs") or {}
        def governs(p: str, c: str) -> Optional[str]:
            # the key resolve answers this read from (resolve.producer_pairs): a producer's spelled
            # key, else its root's, so a root group never counts a spelling that has its own key
            keys = X.R.producer_pairs(pr, p)[1]
            f = X.best_form(keys, c)
            return keys.get(f) if f else None

        for key, v in dpp.items():
            if key.startswith("_") or "|" not in key:
                continue
            add(("predicate", "data_producer_pairs", key), v, members(
                arch, lambda p, c, key=key: not w64(p) and governs(p, c) == key, ("P.D",), fl=fl,
                what="%s operand reads" % key))

    # ---- uniform predicates
    up = E.get("upredicate")
    if isinstance(up, dict):
        def up_test(read, voteu):
            def t(p, c):
                if (_root(p) == "VOTEU") != voteu:
                    return False
                return read == "guard" or _UP_ROLE.get(_root(c), "data") == read
            return t
        for read in ("data", "chain", "bra", "guard"):
            kinds = ("UP.G",) if read == "guard" else ("UP.D",)
            if read in up:
                add(("upredicate", read), up[read], members(
                    arch, up_test(read, False), kinds, fl=fl, what="uniform-predicate %s reads" % read))
            vt = up.get("voteu") if isinstance(up.get("voteu"), dict) else {}
            if read in vt:
                add(("upredicate", "voteu", read), vt[read], members(
                    arch, up_test(read, True), kinds, fl=fl, what="VOTEU %s reads" % read))

    # ---- the uniform datapath and the XU
    un = (E.get("units") or {}).get("uniform") or {}
    for k, test, what in (
            ("to_uniform", lambda p, c: X.uni_fixed(p) and X.unit(c)[0] == "uniform", "UR -> uniform op"),
            ("to_vector", lambda p, c: X.uni_fixed(p) and X.vec_fixed(c), "UR -> vector fixed op"),
            ("to_far", lambda p, c: X.uni_fixed(p) and X.known_unit(c) and not X.on_fixed(c),
             "UR -> a consumer on no fixed pipe")):
        if k in un:
            add(("units", "uniform", k), un[k], members(arch, test, ("UR",), fl=fl, what=what + " pairs"))
    tu = un.get("to_umov")
    if isinstance(tu, dict):
        # UMOV reading a uniform ALU result (resolve._umov_candidate): its own reader route
        cons_ = list(tu.get("consumers") or ())
        add(("units", "uniform", "to_umov"), tu.get("value"), members(
            arch, lambda p, c: X.uni_fixed(p) and any(X.form(f, c) for f in cons_), ("UR",), fl=fl,
            what="UR -> UMOV pairs"))
    xu = (E.get("units") or {}).get("xu") or {}
    if "fixed_to_xu" in xu:
        add(("units", "xu", "fixed_to_xu"), xu["fixed_to_xu"], members(
            arch, lambda p, c: X.vec_fixed(p) and not cb(p) and nw(p) and xu_c(c), ("R",), fl=fl,
            what="fixed producer -> XU consumer pairs"))

    # ---- per-op overrides (a fixed result with its own latencies)
    fo = (E.get("fixed_overrides") or {}).get("values") or {}
    for op, row in fo.items():
        if op.startswith("_") or not isinstance(row, dict):
            continue
        kind = "UR" if (row.get("dest") == "UR" or _root(op).startswith("U") or _root(op) == "R2UR") else "R"
        mine = lambda p, op=op: X.override(p) == op                 # noqa: E731
        if kind == "UR":
            tests = {"lat": lambda p, c: mine(p) and X.unit(c)[0] == "uniform",
                     "latx": lambda p, c: mine(p) and X.vec_fixed(c),
                     "latf": lambda p, c: mine(p) and X.known_unit(c) and not X.on_fixed(c)}
        else:
            tests = {"lat": lambda p, c: mine(p) and X.on_fixed(c) and X.dom(c) == X.dom(p),
                     "latx": lambda p, c: mine(p) and X.on_fixed(c) and X.dom(c) != X.dom(p),
                     "latf": lambda p, c: mine(p) and X.known_unit(c) and not X.on_fixed(c)}
        for f in ("lat", "latx", "latf"):
            if f in row:
                v = row[f].get("value") if isinstance(row[f], dict) else row[f]
                add(("fixed_overrides", "values", op, f), v, members(
                    arch, tests[f], (kind,), fl=fl, what="%s %s pairs" % (op, f)))

    # ---- the warp MMA: result row-halves, the accumulate chain, source reads, WAR
    t = (E.get("units") or {}).get("tensor") or {}
    if t:
        nonmma = lambda c: not X.mma(c) and _root(c) != "DMMA"      # noqa: E731
        f16 = lambda p: X.d_type(p) == "F16"                         # noqa: E731
        groups = {
            "d_lo": lambda p, c: X.mma(p) and _root(p) != "IMMA" and not f16(p) and nonmma(c),
            "d_hi": lambda p, c: X.mma(p) and _root(p) != "IMMA" and not f16(p) and nonmma(c),
            "imma_lo": lambda p, c: _root(p) == "IMMA" and nonmma(c),
            "imma_hi": lambda p, c: _root(p) == "IMMA" and nonmma(c),
            "f16_d": lambda p, c: X.mma(p) and f16(p) and nonmma(c),
            "acc": lambda p, c: X.mma(p) and not f16(p) and X.mma(c),
            "acc_f16": lambda p, c: X.mma(p) and f16(p) and X.mma(c),
        }
        for k, test in groups.items():
            v = t.get(k)
            if v is None:
                continue
            # a known unknown keeps its contract beside it, observed None
            add(("units", "tensor", k), v.get("value") if isinstance(v, dict) else v,
                members(arch, test, ("R",), fl=fl, what="MMA %s pairs" % k))
        rows = (t.get("forms") or {}).get("value") if isinstance(t.get("forms"), dict) else None
        for form, row in (rows or {}).items():
            if not isinstance(row, dict):
                continue
            for k in ("d_lo", "d_hi", "acc"):
                if isinstance(row.get(k), (int, float)):
                    test = (lambda p, c, f=form: p == f and X.mma(c)) if k == "acc" else \
                        (lambda p, c, f=form: p == f and nonmma(c))
                    add(("units", "tensor", "forms", "value", form, k), row[k],
                        members(arch, test, ("R",), fl=fl, what="%s %s pairs" % (form, k)))
        ri = t.get("raw_in")
        if isinstance(ri, dict):
            allp = list(ri.get("producers") or ())
            for k, e in ri.items():
                if not isinstance(e, dict) or not isinstance(e.get("value"), (int, float)):
                    continue
                prods = list(e.get("producers") or allp)
                add(("units", "tensor", "raw_in", k), e["value"], members(
                    arch, lambda p, c, ps=prods: X.mma(c) and any(X.form(f, p) and sig(f) == sig(p) for f in ps),
                    ("R",), fl=fl, what="measured producer -> warp-MMA operand reads"))
            if isinstance(ri.get("value"), (int, float)):
                add(("units", "tensor", "raw_in", "value"), ri["value"], members(
                    arch, lambda p, c: X.mma(c) and X.vec_fixed(p), ("R",), fl=fl,
                    what="fixed producer -> warp-MMA operand reads"))
        war = t.get("war")
        if isinstance(war, dict):
            c = members(arch, lambda p, c: X.mma(p) and X.vec_fixed(c), cls="war", fl=fl,
                        what="warp-MMA source -> later fixed-latency writer (WAR) pairs")
            for s, v in war.items():
                if not s.startswith("_") and isinstance(v, (int, float)):
                    add(("units", "tensor", "war", s), v, c)

    # ---- a spacing ptxas chooses with no floor tier
    iss = E.get("issue") or {}
    if isinstance(iss.get("wait_visible_after"), dict):
        add(("issue", "wait_visible_after"), iss["wait_visible_after"].get("value"), _none(
            "no PairFloors tier keys a scoreboard setter -> waiter distance (the scheduler's "
            "guard is our silicon rule)"))
    return out


_SECTIONS = (("units", "tensor"), ("units", "uniform"), ("units", "xu"), ("forward",), ("predicate",),
             ("upredicate",), ("fixed_overrides",), ("issue",))


def _get(o, path):
    for k in path:
        o = o[k]
    return o


def _place(E: dict, path: Tuple[str, ...], c: dict) -> None:
    """Write one contract into an item with a ``value``, else into its section's
    ``_contract`` map under the rest of its path."""
    item = _get(E, path) if path[-1] != "0" and path[-1] != "1" else None
    if isinstance(item, dict) and "value" in item:
        item["contract"] = c
        return
    sec = next(s for s in _SECTIONS if path[:len(s)] == s)
    _get(E, sec).setdefault("_contract", {})[".".join(path[len(sec):])] = c


def strip(law: dict) -> dict:
    def walk(o):
        if isinstance(o, dict):
            return {k: walk(v) for k, v in o.items() if k not in ("contract", "_contract")}
        if isinstance(o, list):
            return [walk(v) for v in o]
        return o
    return walk(law)


def annotate(law: dict, archs: Sequence[str] = LAW_ARCHS) -> dict:
    """The law with every contract object rewritten for ``archs`` (a fixed point)."""
    out = strip(law)
    for arch in archs:
        E = out["archs"].get(arch)
        if not E:
            continue
        fl = floors(arch, pressed=False, clean=False)  # the law keeps the mined values, whatever the switches
        base = strip(law)                 # classify against the contract-free law
        rows = contracts(base, arch, fl)
        for path, _obs, c in rows:
            _place(E, path, c)
        E["_contract"] = {"semantics": SEMANTICS,
                          "source": {"tiers": list(TIERS), "floors": fl.ident,
                                     "builder": "sass-isa/timing/contract.py"},
                          "no_contract": NO_CONTRACT}
    return out


def dumps(law: dict) -> str:
    return json.dumps(law, indent=1, ensure_ascii=False) + "\n"


def audit(law: dict, arch: str = "sm_120a") -> List[dict]:
    """One row per spacing: path, observed, contract, and below / equal / above / none."""
    rows = []
    for path, obs, c in contracts(strip(law), arch):
        v = c.get("value")
        if v is None or not isinstance(obs, (int, float)):
            rel = "none"
        else:
            rel = "below" if obs < v else "equal" if obs == v else "above"
        rows.append({"path": ".".join(path), "observed": obs, "contract": c, "rel": rel})
    return rows


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="write / check the timing law's contract objects")
    ap.add_argument("--law", default=os.path.join(HERE, "law.json"))
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true", help="rewrite the law with its contracts")
    g.add_argument("--check", action="store_true", help="exit 1 when the law is not its own rebuild")
    g.add_argument("--audit", action="store_true", help="print observed vs contract as JSON lines")
    a = ap.parse_args(argv)
    with open(a.law, encoding="utf-8") as f:
        raw = f.read()
    law = json.loads(raw)
    if a.audit:
        for r in audit(law):
            print(json.dumps(r, ensure_ascii=False))
        return 0
    new = dumps(annotate(law))
    if a.check:
        if new != raw:
            print("contract: %s is not its own rebuild (run contract.py --write)" % a.law)
            return 1
        return 0
    if new != raw:
        with open(a.law, "w", encoding="utf-8") as f:
            f.write(new)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
