"""NVIDIA's contract first, the silicon law beside it: the one timing source of ``kbox sass lookup``,
MCP ``sass_lookup`` and ``sass_analyze``. Defaults and
every correctness check use only the contract; a silicon value below it is an observed bound for an
opt-in unsafe mode. Each spacing row carries ``spacing``, ``observed`` and ``floor``; the July tables
answer only as a labelled fallback, never over a contract value or a TOMBSTONES value."""
from __future__ import annotations

import importlib.util
import marshal
import math
import os
import re
from typing import Optional, Sequence

from rsi_core import identity as _identity
from kerneltools.sassedit import session as _session

__all__ = ["SCHEMA", "SPACING_FIELDS", "MEANING", "STATUSES", "UNSAFE_NOTE", "UNKNOWN_NOTE",
           "FALLBACK_LABEL", "TOMBSTONES", "STRONG_MIN_N", "resolver", "contract_module",
           "law_arches", "has_contract", "law_roots", "record", "compact", "mma_cycles", "pair_need",
           "pair_contract", "contract_ident", "edge_contracts", "edge_window", "merge_safe_stall", "throughput",
           "throughput_stall", "ContractFloorsUnavailable", "MEASURED_STATUSES"]

# the record format (additive; a field's meaning never changes under this name)
SCHEMA = "kbox-timing@1"
# fewer NVIDIA reads than this behind a contract value: ``thin`` (contract.py STRONG_MIN_N; a gate test
# holds them equal)
STRONG_MIN_N = 30

# resolve()'s fields that are a fixed-latency dependency spacing (resolve._SPACINGS)
SPACING_FIELDS = ("raw_same", "raw_cross", "raw_far", "raw_d0", "raw_d1", "raw_acc",
                  "pred_data", "pred_guard")

MEANING = {
    "raw_same": "a reader in the producer's forwarding domain",
    "raw_cross": "a reader in the other forwarding domain",
    "raw_far": "a far reader: an XU op, or a variable-latency op (the law's `far` rule)",
    "raw_d0": "an ordinary reader of a warp MMA's D0/D1 (rows 0-7)",
    "raw_d1": "an ordinary reader of a warp MMA's D2/D3 (rows 8-15)",
    "raw_acc": "the next warp MMA reading D as its C (the accumulate chain)",
    "pred_data": "a predicate read as data (SEL, PLOP3, IADD3.X)",
    "pred_guard": "a predicate read as a guard (@P, BRA, VOTE)",
    "pred_data_pair": "a predicate read as data by this consumer (predicate.data_pairs)",
    "pred_data_producer_pair": "a predicate read as data by this producer and consumer "
                               "(predicate.data_producer_pairs)",
    "to_umov": "UMOV reading a uniform ALU result (units.uniform.to_umov)",
    "wide_bound": "a 64-bit end (forward.wide_bound)",
    "class_b_bound": "a class-B end (forward.class_b_bound)",
    "lsu_pairs": "an LSU op reading it (forward.lsu_pairs, largest entry for this producer)",
    "half_pairs": "a 64-bit half read (forward.half_pairs, largest entry for this producer)",
    "class_b_pairs": "a class-B reader (forward.class_b_pairs, largest entry for this producer)",
    "raw_in": "a warp MMA reading it as a source (units.tensor.raw_in, largest position)",
    "to_dmma": "a DMMA reading it (forward.to_dmma, largest source)",
    "to_mma": "the next warp MMA reading D as A or B (NVIDIA's exact pair: contract.pair)",
}

STATUSES = frozenset({
    "contract",  # the worst consumer's floor stands on NVIDIA's contract
    "contract-unknown",  # the law observed a spacing; NVIDIA's contract is unknown: no safety claim
    "fixed-over-15",  # a fixed result longer than the stall field (a warp MMA)
    "variable",  # not fixed latency: a dependent read waits on a scoreboard
    "unknown",  # the law covers the arch and names no spacing or release for the form
    "no-law",  # no timing law for the arch, or no sass-isa checkout: tables only
})

# what each status tells the reader to do: the status word names the case, not the next step
STATUS_NOTES = {
    "contract": "spacing is NVIDIA's contract: keep at least that many cycles between this row "
                "and a reader (more for the readers in exceptions)",
    "contract-unknown": "silicon observed these spacings, but NVIDIA's contract for them is "
                        "unknown on this arch: treat observed as a minimum, not proof of safety, "
                        "and leave the stall to the scheduler of record (insert without a span) "
                        "rather than pin it",
    "fixed-over-15": "fixed latency longer than one stall field (S15): the stalls between this "
                     "row and a reader must sum to the row's spacing; no scoreboard covers it",
    "variable": "variable latency: no stall count is safe; a row that reads its result waits "
                "on the write scoreboard it sets (W<n> here, B<n> there), and a row that "
                "overwrites its sources on its read scoreboard (R<n> here, B<n> there)",
    "unknown": "the timing law names no spacing for this form on this arch: no safety claim; "
               "leave its stall to the scheduler of record",
    "no-law": "no timing law answers here (an arch it does not time, or no sass-isa checkout): "
              "only the July tables do, labelled fallback",
}

UNSAFE_NOTE = "lower bound, unsafe mode only: silicon read fresh this early, below NVIDIA's contract"
UNKNOWN_NOTE = ("silicon observation; NVIDIA's contract is unknown here, so it is a need, "
                "not proof of safety")
FALLBACK_LABEL = ("kerneltools/data July 2026 tables (stall_table, latency_table, pair_floors): "
                  "the timing law has no contract-backed value here")

# stale claims that must not come back (SASS_ENCYCLOPEDIA_PLAN.md §6); throughput() refuses T18's value
TOMBSTONES = (
    {"id": "T18", "claim": "sass_lookup throughput stall 15 for STG / ATOMG / MEMBAR",
     "lives": "kerneltools/data/stall_table.json",
     "why": "a same-address NCU pacing hint, not a hazard floor or an issue interval "
            "(K3 S11); the law's cadence is ATOMG 8, MEMBAR unknown",
     "roots": ("STG", "ATOMG", "MEMBAR"), "field": "throughput_stall", "value": 15},
    {"id": "T26", "claim": "pipes.json latency_cy presented as a latency (SHFL 6, LDS 6, MUFU 4)",
     "lives": "sass-isa/schemas/<arch>/pipes.json",
     "why": "the tightest ptxas spacing, not a latency (K5 #3): SHFL 24, LDS 20-23; "
            "kernelbox never reads it", "field": "latency_cy"},
    {"id": "T31", "claim": "ISETP -> @P read at distance 1 with stall 1-3 is exact on every arch",
     "lives": "kernelbox sassedit/analyze.py control_advisories",
     "why": "measured on sm_100a only; sm_103a is monotone (wiki103 R0005) and the sm_120a law's "
            "guard read is 13 with no window (K1 §2)", "roots": ("ISETP",), "arches": ("sm_100a",)},
)

_FIXED_R_UNITS = frozenset({"alu", "fma", "fmaheavy"})
_ON_FIXED = frozenset({"alu", "fma", "fmaheavy", "uniform"})
_WIDE = frozenset({"64", "U64", "S64"})
_PAIR_TABLES = ("lsu_pairs", "half_pairs", "class_b_pairs")
_GUARD_PREFIX = re.compile(r"^\s*@!?U?P\w+\s+", re.I)
# a register name in an operand list, case-insensitive, so `iadd.64 r2, p0, r4, r6` reads its carry-out
_REG_TOKEN = re.compile(r"(?<![\w.])(U?[RP](?:\d+|Z|T)|SR_\w+)(?![\w])", re.I)
_PRED_REG = re.compile(r"^P[0-6]$")
# one cap for every timing_memo user (analyze's pair needs and merged records too)
_MEMO_CAP = 65536


def _root() -> Optional[str]:
    """The sass-isa root (rsi_core.paths: the override, else the monorepo walk-up), or None. An override
    that does not prove itself raises rsi_core.paths.Unresolved (root CLAUDE.md rule 2)."""
    try:
        from rsi_core import paths
    except ImportError:
        return None
    memo = _session.current().pipe_roots
    env = tuple(os.environ.get(n) for n in paths.UNITS["sass-isa"].env)
    if env not in memo:
        try:
            memo[env] = paths.unit_root("sass-isa")
        except paths.Unresolved:
            if any(env):
                raise
            memo[env] = None
    return memo[env]


def _load(fname: str, modname: str):
    root = _root()
    if root is None:
        return None
    path = os.path.join(root, "timing", fname)
    cache = _session.current().timing_resolvers
    mod = cache.get(path)
    if mod is None:
        if not os.path.exists(path):
            return None
        spec = importlib.util.spec_from_file_location(modname, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        cache[path] = mod
    return mod


def resolver():
    """sass-isa ``timing/resolve.py`` (the module analyze._timing_resolver loads), or None."""
    return _load("resolve.py", "kbox_sass_isa_timing_resolve")


def contract_module():
    """sass-isa ``timing/contract.py`` (NVIDIA's contract per exact pair), or None."""
    return _load("contract.py", "kbox_sass_isa_timing_contract")


def _memo() -> dict:
    return _session.current().timing_memo


# per-arch indexes live apart from the per-form memo, whose cap would evict them first
_INDEX_CAP = 32


def _index_memo() -> dict:
    return _session.current().timing_index


def _digest(R) -> str:
    return R.law_digest()


def law_arches() -> frozenset:
    """The arches the timing law covers (empty without a resolver)."""
    R = resolver()
    return frozenset(R.archs()) if R is not None else frozenset()


def _entry(R, arch: str) -> dict:
    key = ("entry", _digest(R), arch)
    m = _index_memo()
    if key not in m:
        _session.memo_put(m, key, R.entry(arch) or {}, cap=_INDEX_CAP)
    return m[key]


def _resolve(R, arch: str, mnemonic: str, text: Optional[str]) -> dict:
    """R.resolve, memoized per (law digest, arch, mnemonic, text). The dict is shared: read it only."""
    key = ("resolve", _digest(R), arch, mnemonic, text)
    m = _memo()
    if key not in m:
        _session.memo_put(m, key, R.resolve(arch, mnemonic, text), cap=_MEMO_CAP)
    return m[key]


class ContractFloorsUnavailable(RuntimeError):
    """The law gives the arch NVIDIA's contract, but contract.py or the floors it reads (the
    scheduler bundle: SASS_SCHED_DATA, else sass-isa/tools/stall/bundle_artifacts) are not
    there. Without them every edge contract is gone and a read's need could fall below
    NVIDIA's contract (CS2R -> STG 13 to 7), so lookup and analyze refuse."""


def _floor_paths(C) -> Optional[tuple]:
    """(floors_full, floors_strict) for contract.py: ``$SASS_SCHED_DATA``'s where both exist, else the
    tracked md5-pinned copies in tools/stall/bundle_artifacts (the cpu test tier points
    SASS_SCHED_DATA at an empty dir), else None."""
    if C is None:
        return None
    try:
        for ps in (tuple(C.paths()),
                   tuple(os.path.join(C.TRACKED, n) for n in (C.FLOORS_FULL, C.FLOORS_STRICT))):
            if all(os.path.isfile(p) for p in ps):
                return ps
    except Exception:                                   # noqa: BLE001 - no paths: no floors
        pass
    return None


def _floors(C, arch: str):
    return C.floors(arch, *_floor_paths(C))


def _floors_loadable(C, arch: str) -> bool:
    """Whether the floors load with the arch's position census: an unreadable file or a missing
    contract_positions.json refuses like a missing file, else the builders read no edge at all."""
    if _floor_paths(C) is None:
        return False
    key = ("floors_ok", _floors_ident(C), arch)
    m = _index_memo()
    if key not in m:
        try:
            ok = bool(_floors(C, arch).positions)
        except Exception:                               # noqa: BLE001 - unreadable floors: not there
            ok = False
        _session.memo_put(m, key, ok, cap=_INDEX_CAP)
    return m[key]


def _require_floors(arch: str) -> None:
    C = contract_module()
    if not _floors_loadable(C, arch):
        paths = None
        try:
            paths = C.paths() if C is not None else None
        except Exception:                               # noqa: BLE001 - only for the message
            pass
        raise ContractFloorsUnavailable(
            "%s: the timing law carries NVIDIA's contract but its floors are unavailable "
            "(timing/contract.py %s; floors %s): set SASS_SCHED_DATA to the scheduler bundle or "
            "restore sass-isa/tools/stall/bundle_artifacts" % (arch, "found" if C else "missing", paths))


def has_contract(arch: str) -> bool:
    """Whether the arch's law carries NVIDIA's contract objects (sm_120a today)."""
    R = resolver()
    if R is None or arch not in law_arches():
        return False
    return isinstance(_entry(R, arch).get("_contract"), dict)


def law_roots(arch: str) -> list:
    """The opcode roots of the arch's pipe catalog: every form the law answers for."""
    R = resolver()
    cat = R.catalog(arch) if R is not None else None
    return sorted({k.split(".")[0] for k in (cat or {})})


def _num(x) -> Optional[int]:
    if isinstance(x, bool) or not isinstance(x, (int, float)) or x < 0:
        return None
    return int(x) if float(x).is_integer() else x


def _row(name: str, f, has_c: bool, arch: str) -> Optional[dict]:
    if not isinstance(f, dict):
        return None
    v = _num(f.get("value"))
    c = _num(f.get("contract")) if has_c else None
    if v is None and c is None:
        return None
    if has_c:
        cs = f.get("contract_source") if isinstance(f.get("contract_source"), dict) else {}
        src = {k: cs[k] for k in ("law", "tier", "samples", "samples_at_value", "reason") if k in cs}
        if c is None and "reason" not in src:
            src["reason"] = "the law holds no contract for this item"
        if c is not None and isinstance(src.get("samples"), int):
            src["thin"] = src["samples"] < STRONG_MIN_N
    else:
        src = {"reason": "no NVIDIA contract in the timing law for %s" % arch}
    observed = None
    if v is not None:
        s = f.get("source")
        rec = s.get("record") if isinstance(s, dict) else s
        observed = {"value": v, "status": f.get("status") or "unknown", "record": rec,
                    "unsafe": c is not None and v < c}
        if observed["unsafe"]:
            observed["note"] = UNSAFE_NOTE
        elif c is None:
            observed["note"] = UNKNOWN_NOTE
    return {"field": name, "meaning": MEANING.get(name.split(":")[0]), "spacing": c,
            "spacing_source": src, "observed": observed,
            "floor": max(x for x in (c, v) if x is not None),
            "status": "contract" if c is not None else "contract-unknown"}


def _law_item(R, E: dict, path: tuple, obj, sec_prov: Optional[dict] = None) -> dict:
    """A resolve()-shaped field for a law item resolve() does not return per form (a forward bound, a
    pair-table entry, a raw_in position)."""
    obj = obj if isinstance(obj, dict) else {"value": obj}
    prov = sec_prov or {}
    f = {"value": obj.get("value"), "status": obj.get("status") or prov.get("status"),
         "source": obj.get("source") or prov.get("source")}
    f.update(R.contract_fields(E, path))
    return f


def _max_row(rows) -> Optional[dict]:
    rows = [r for r in rows if r is not None]
    if not rows:
        return None
    return max(rows, key=lambda r: (r["floor"], r["spacing"] is not None))


def _combine(rows) -> Optional[dict]:
    """Rows one read needs at once: the largest floor, contract and silicon value; ``field`` names the
    row that sets the floor."""
    rows = [r for r in rows if r is not None]
    if not rows:
        return None
    top = _max_row(rows)
    out = dict(top)
    sp = [r["spacing"] for r in rows if r["spacing"] is not None]
    if sp and max(sp) > (top["spacing"] if top["spacing"] is not None else -1):
        src = max((r for r in rows if r["spacing"] is not None), key=lambda r: r["spacing"])
        out["spacing"], out["spacing_source"] = src["spacing"], src["spacing_source"]
    obs = [r["observed"] for r in rows if r["observed"] is not None]
    if obs:
        out["observed"] = dict(max(obs, key=lambda o: o["value"]))
        out["observed"]["unsafe"] = out["spacing"] is not None and out["observed"]["value"] < out["spacing"]
    out["floor"] = max(r["floor"] for r in rows)
    out["status"] = "contract" if out["spacing"] is not None else "contract-unknown"
    out["parts"] = [r["field"] for r in rows]
    return out


def _clean(opcode: str) -> str:
    t = _GUARD_PREFIX.sub("", str(opcode or ""), count=1)
    t = t.split(";")[0].strip()
    parts = t.split(None, 1)
    if not parts:
        return ""
    return parts[0].upper() + (" " + _REG_TOKEN.sub(lambda m: m.group(1).upper(), parts[1].strip())
                               if len(parts) > 1 else "")


def _units(P: dict) -> list:
    u = P.get("timing_units") or (P.get("units") or {}).get("value") or []
    return list(u) if isinstance(u, (list, tuple)) else [u]


def _writes_pred(R, text: str) -> bool:
    try:
        writes = R.operand_roles(text)[1]
    except Exception:  # unparsable: it may write one
        return True
    return any(_PRED_REG.match(w) for w in writes)


def _pair_key(mnemonic: str, keep) -> str:
    """A pair-table key part: the root and the modifiers in ``keep`` (resolve.pair_key)."""
    p = mnemonic.split(".")
    ks = set(keep or ())
    return ".".join([p[0]] + [x for x in p[1:] if x in ks])


def _form_match(form: str, root: str, mods) -> bool:
    fp = form.split(".")
    it = iter(mods)
    return fp[0] == root and all(any(m == w for m in it) for w in fp[1:])


def _extras(R, E: dict, arch: str, mn: str, P: dict, has_c: bool) -> tuple:
    """(bounds, consumers) beyond the form's own fields for a fixed register producer: forward bounds any
    unknown reader may fall under count toward safe_stall; the largest per-consumer table entry above
    safe_stall is an ``exception``."""
    bounds, consumers = {}, {}
    fw = E.get("forward") or {}
    fprov = fw.get("_prov") or {}
    root, mods = mn.split(".")[0], mn.split(".")[1:]
    units = set(_units(P))
    r_result = _num((P.get("raw_same") or {}).get("value")) is not None or \
        _num((P.get("raw_cross") or {}).get("value")) is not None
    if not r_result:
        return bounds, consumers
    r_producer = bool(units) and units <= _FIXED_R_UNITS
    if r_producer:
        for b in ("wide_bound", "class_b_bound"):
            if fw.get(b) is not None:
                r = _row(b, _law_item(R, E, ("forward", b), fw[b], fprov), has_c, arch)
                if r:
                    bounds[b] = r
    for t in _PAIR_TABLES:
        tb = fw.get(t)
        if not isinstance(tb, dict):
            continue
        pk = _pair_key(mn, (tb.get("_key") or {}).get("producer_mods"))
        rows = []
        for k, e in tb.items():
            if k.startswith("_") or not isinstance(e, dict) or k.split("|")[0] != pk:
                continue
            vals = [_num(e.get("value"))] + [_num(br.get("value")) for br in (e.get("by_role") or {}).values()
                                             if isinstance(br, dict)]
            vals = [v for v in vals if v is not None]
            if not vals:
                continue
            f = _law_item(R, E, ("forward", t, k), dict(e, value=max(vals)), tb.get("_prov") or fprov)
            rows.append(_row("%s:%s" % (t, k), f, has_c, arch))
        best = _max_row(rows)
        if best:
            consumers[t] = best
    if hasattr(R, "umov_read"):
        u = R.umov_read(arch, mn)
        if u is not None:
            consumers["to_umov"] = _row("to_umov:%s" % u["key"], u, has_c, arch)
    if not r_producer:
        return bounds, consumers
    ri = ((E.get("units") or {}).get("tensor") or {}).get("raw_in")
    if isinstance(ri, dict):
        rp = ri.get("_prov") or {"status": ri.get("status"), "source": ri.get("source")}
        rows = [_row("raw_in:%s" % k, _law_item(R, E, ("units", "tensor", "raw_in", k), e, rp), has_c, arch)
                for k, e in ri.items() if not k.startswith("_") and isinstance(e, dict)]
        best = _max_row(rows)
        if best:
            consumers["raw_in"] = best
    td = fw.get("to_dmma")
    if isinstance(td, dict) and any(_form_match(f, root, mods) for f in td.get("producers") or ()):
        tp = {"status": td.get("status"), "source": td.get("source")}
        rows = [_row("to_dmma:%s" % k, _law_item(R, E, ("forward", "to_dmma", "per_source", k), v, tp),
                     has_c, arch)
                for k, v in (td.get("per_source") or {}).items()]
        best = _max_row(rows)
        if best:
            consumers["to_dmma"] = best
    return bounds, consumers


def _mma_acc(mn: str) -> Optional[str]:
    parts = mn.split(".")
    for m in parts[1:]:
        if m in ("F16", "F32", "S32"):
            return m
    return "S32" if parts[0] == "IMMA" else None


def pair_contract(arch: str, producer: str, consumer: str, kind: str = "R") -> Optional[dict]:
    """contract.pair (NVIDIA's tightest spacing for the exact pair), memoized; None without contract.py
    or its floors."""
    C = contract_module()
    key = ("pair_contract", _floors_ident(C), arch, producer, consumer, kind)
    m = _memo()
    if key not in m:
        c = None
        if C is not None:
            try:
                if _floor_paths(C) is not None:
                    c = C.pair(arch, producer, consumer, kind, fl=_floors(C, arch))
            except Exception:                           # noqa: BLE001 - no exact contract, as pipemodel
                c = None
        _session.memo_put(m, key, c, cap=_MEMO_CAP)
    return marshal.loads(marshal.dumps(m[key]))  # a private copy, as record()


def contract_ident() -> Optional[tuple]:
    """The identity of the contract floors this process reads: memos of pair_need or record() key on it."""
    return _floors_ident(contract_module())


def _floors_ident(C) -> Optional[tuple]:
    """The identity of the floors contract.py reads (each path with its full stat, whose ctime moves
    with any write), its rule switches, the law digest and the positions file's content digest, so a
    memo follows a rebuilt, rewritten or re-pointed bundle."""
    if C is None:
        return None
    try:
        ps = list(_floor_paths(C) or C.paths()) + [getattr(C, "POSITIONS", None)]
    except Exception:                                   # noqa: BLE001 - no bundle path: no identity
        return None
    out = [(p, _identity.file_sig(p) if isinstance(p, (str, os.PathLike)) else None) for p in ps]
    # the rule switches pick the values contract.floors serves, the law digest decides whether it serves
    # them at all, the positions file names them
    pr = getattr(C, "rules", None)
    out.append(("contract_rules", pr() if pr is not None else None))
    ls = getattr(C, "law_sha", None)
    try:
        out.append(("law_sha", ls() if ls is not None else None))
    except Exception as e:                              # noqa: BLE001 - an unreadable law: its own key
        out.append(("law_sha", repr(e)))
    out.append(("positions_sha256", _file_digest(getattr(C, "POSITIONS", None))))
    return tuple(out)


def _file_digest(path) -> Optional[str]:
    """A file's sha256 (rsi_core.identity.digest, memoized by its full stat), or None when unreadable."""
    try:
        return _identity.digest(path)
    except (OSError, TypeError, ValueError):
        return None


def _edge_index(arch: str, producer: str) -> tuple:
    """(root pools, producer pools) of ``producer``'s sig key with at least STRONG_MIN_N reads, built
    once per arch and floors identity; ([], {}) without the contract module, floors or a parsable
    spelling."""
    t = _clean(producer)
    mn = t.split(None, 1)[0] if t else ""
    C = contract_module()
    if C is None or not mn:
        return [], {}
    key = ("edge_index", _floors_ident(C), arch)
    m = _index_memo()
    if key not in m:
        idx, pidx = {}, {}
        try:
            if _floor_paths(C) is not None:
                fl = _floors(C, arch)
                worst = {}
                for rk, (v, n) in _role_pools(arch).items():
                    if n >= STRONG_MIN_N and v > worst.get(rk[:3], (-1,))[0]:
                        worst[rk[:3]] = (v, list(rk[3:]))
                for (s, k, c), pe in fl.pos_root.items():
                    if pe[1] >= STRONG_MIN_N:
                        e = {"consumer": c, "kind": k, "spacing": int(pe[0]), "samples": pe[1]}
                        w = worst.get((s, k, c))
                        if w is not None and w[0] > e["spacing"]:
                            e.update(spacing=w[0], pos=w[1])
                        idx.setdefault(s, []).append(e)
                for (s, k), pe in fl.pos_prod.items():
                    if pe[1] >= STRONG_MIN_N:
                        pidx.setdefault(s, {})[k] = int(pe[0])
        except Exception as e:  # fail closed, never fewer edges
            raise ContractFloorsUnavailable("%s: the contract floors did not index (%s: %s)"
                                            % (arch, type(e).__name__, e)) from e
        for v in idx.values():
            v.sort(key=lambda e: (-e["spacing"], e["consumer"], e["kind"]))
        _session.memo_put(m, key, (idx, pidx), cap=_INDEX_CAP)
    idx, pidx = m[key]
    try:
        s = C.sig(C.opcode(mn))
    except Exception:  # an unparsable spelling
        return [], {}
    return idx.get(s) or [], pidx.get(s) or {}


def _role_pools(arch: str) -> dict:
    """NVIDIA's reads of each producer sig key into each consumer root at one position, pooled over the
    consumer's spellings. contract.pair's any-position pool hides a slow position under a fast one
    (IMAD -> IMAD at 2 is a WIDE addend's high half; every A read waits 4); this keeps them apart
    without the sparse exact-spelling pools."""
    C = contract_module()
    if C is None:
        return {}
    key = ("role_pools", _floors_ident(C), arch)
    m = _index_memo()
    if key not in m:
        out = {}
        try:
            if _floor_paths(C) is not None:
                for k, pe in _floors(C, arch).positions.items():
                    p, kd, c, pd, cr = k.split("|")
                    rk = (C.sig(p), kd, c.split(".", 1)[0], pd, cr)
                    v, n = out.get(rk, (int(pe[0]), 0))
                    out[rk] = (min(v, int(pe[0])), n + pe[1])
        except Exception as e:  # fail closed, never fewer pools
            raise ContractFloorsUnavailable("%s: the position census did not index (%s: %s)"
                                            % (arch, type(e).__name__, e)) from e
        _session.memo_put(m, key, out, cap=_INDEX_CAP)
    return m[key]


def edge_contracts(arch: str, producer: str) -> list:
    """NVIDIA's STRONG edge contracts from ``producer``'s sig key into each consumer root (any-position
    pools raised to the slowest STRONG position, ``pos``), over R, UR, P.D, UP.D, largest first; []
    without the contract module or floors."""
    return [dict(e) for e in _edge_index(arch, producer)[0] if e["kind"] in _EDGE_KINDS]


# a guard read's need combines the law's guard row with contract.pair's P.G / UP.G pool
_GUARD_KINDS = frozenset({"P.G", "UP.G"})


def edge_window(arch: str, producer: str, guard: bool = False) -> Optional[int]:
    """The largest STRONG contract pair_need can answer for a read of ``producer``, or None; ``guard``
    adds the @-guard kinds. A need can exceed every row of the record (CS2R.32 -> STG 13 over a worst
    row of 7), so find_hazards and control_advisories scan at least this far."""
    kinds = _EDGE_KINDS | _GUARD_KINDS if guard else _EDGE_KINDS
    roots, prods = _edge_index(arch, producer)
    vals = [e["spacing"] for e in roots if e["kind"] in kinds]
    vals += [v for k, v in prods.items() if k in kinds]
    return max(vals) if vals else None


def _pair_contract_row(arch: str, name: str, producer: str, consumer: str, kind: str,
                       positions: Optional[Sequence[tuple]] = None) -> Optional[dict]:
    """NVIDIA's STRONG contract for the edge as a row, or None. ``positions``: a STRONG pool at one of
    the read's positions raises contract.pair's value; [] means the slowest STRONG position."""
    c = pair_contract(arch, producer, consumer, kind)
    v = _num((c or {}).get("value"))
    if v is None or not c.get("strong"):
        return None
    src = {"pair": list(c.get("pair") or ()), "tier": c.get("source"), "samples": c.get("samples"),
           "samples_at_value": c.get("samples_at_value"), "thin": False}
    if positions is not None and c.get("source") == "root_any_position":
        C = contract_module()
        try:
            s, kr = C.sig(C.opcode(producer)), C.opcode(consumer).split(".", 1)[0]
        except Exception:  # unparsable: any position
            s = kr = None
        rp = _role_pools(arch)
        cands = [(rp.get((s, kind, kr) + tuple(p)), list(p)) for p in positions]
        if not positions:
            cands = [((e["spacing"], e["samples"]), e.get("pos")) for e in _edge_index(arch, producer)[0]
                     if e["kind"] == kind and e["consumer"] == kr and e.get("pos")]
        for pe, pos in cands:
            if pe is not None and pe[1] >= STRONG_MIN_N and pe[0] > v:
                v = pe[0]
                src = {"pair": list(c.get("pair") or ()), "tier": "root_position", "pos": pos,
                       "samples": pe[1], "thin": False}
    return {"field": name, "meaning": MEANING.get(name), "spacing": v, "spacing_source": src,
            "observed": None, "floor": v, "status": "contract"}


def record(arch: str, opcode: str) -> dict:
    """The contract-first timing record of one form (a mnemonic or a SASS line; guard and ';' ignored),
    a private copy."""
    text = _clean(opcode)
    R = resolver()
    # the edge exceptions read the contract floors: a re-pointed artifact is a new record
    key = ("record", _digest(R) if R is not None else None, contract_ident(), arch, text)
    m = _memo()
    if key not in m:
        _session.memo_put(m, key, _record(R, arch, text), cap=_MEMO_CAP)
    return marshal.loads(marshal.dumps(m[key]))


def _record(R, arch: str, text: str) -> dict:
    mn = text.split(None, 1)[0] if text else ""
    out = {"schema": SCHEMA, "arch": arch, "mnemonic": mn, "source": None, "contract": False,
           "fixed": None, "cadence": None, "rows": {}, "bounds": {}, "consumers": {}, "worst": None,
           "spacing": None, "observed": None, "exceptions": [], "uncontracted": [], "safe_stall": None,
           "release": None, "read_release": None, "status": "no-law", "fallback": FALLBACK_LABEL}
    if R is None or not mn or arch not in law_arches():
        return out
    E = _entry(R, arch)
    has_c = isinstance(E.get("_contract"), dict)
    if has_c:
        _require_floors(arch)
    has_ops = " " in text
    P = _resolve(R, arch, mn, text if has_ops else None)
    root, mods = mn.split(".")[0], mn.split(".")[1:]
    cad = P.get("cadence") or {}
    out.update(source="sass-isa/timing/law.json@%s %s" % (_digest(R), arch), contract=has_c,
               fixed=P.get("fixed"), fallback=None,
               cadence=({"value": _num(cad.get("value")), "unit": cad.get("unit"),
                         "status": cad.get("status") or "unknown"}
                        if _num(cad.get("value")) is not None else None))
    for name in ("release", "read_release"):
        r = _row(name, P.get(name), False, arch)
        out[name] = ({"value": r["observed"]["value"], "status": r["observed"]["status"],
                      "record": r["observed"]["record"]} if r else None)
    if not E.get("pipe_map") and not (out["release"] or out["read_release"]):
        out.update(status="no-law", source=None, fallback=FALLBACK_LABEL)
        return out
    if not P.get("fixed"):
        # "variable" only where the law times the form as variable; resolve() starts every form unfixed,
        # so "nothing here" is "unknown" and the July latency stays as the labelled fallback
        out["status"] = "variable" if (out["release"] or out["read_release"]) else "unknown"
        return out
    rows = {}
    for name in SPACING_FIELDS:
        r = _row(name, P.get(name), has_c, arch)
        if r:
            rows[name] = r
    if "pred_guard" not in rows and "pred_data" not in rows and (
            (has_ops and _writes_pred(R, text))
            or (not has_ops and root == "IADD" and _WIDE & set(mods))):
        # a carry-out is read like any predicate; an IADD.64 named without operands may write one
        pq = R.pred_result(arch, mn)
        for name in ("pred_data", "pred_guard"):
            r = _row(name, pq.get(name), has_c, arch)
            if r:
                rows[name] = r
    bounds, consumers = _extras(R, E, arch, mn, P, has_c)
    if root in R.MMA_ROOTS and has_c:
        r = _pair_contract_row(arch, "to_mma", mn, mn, "R")
        if r:
            consumers["to_mma"] = r
    out.update(rows=rows, bounds=bounds, consumers=consumers)
    generic = list(rows.values()) + list(bounds.values())
    every = generic + list(consumers.values())
    out["uncontracted"] = sorted(r["field"] for r in every if r["spacing"] is None)
    if not generic:
        out["status"] = "unknown"
        return out
    worst = _max_row(generic)
    sp = [r["spacing"] for r in generic if r["spacing"] is not None]
    obs = [dict(r["observed"], field=r["field"]) for r in generic if r["observed"] is not None]
    out["worst"] = {"field": worst["field"], "floor": worst["floor"], "spacing": worst["spacing"],
                    "observed": (worst["observed"] or {}).get("value")}
    out["spacing"] = max(sp) if sp else None
    out["observed"] = max(obs, key=lambda o: o["value"]) if obs else None
    if worst["floor"] > 15:
        out["status"] = "fixed-over-15"
    elif worst["spacing"] is not None:
        out["status"] = "contract"
        out["safe_stall"] = max(worst["floor"], throughput_stall(out) or 0, 1)
    else:
        out["status"] = "contract-unknown"
    bar = out["safe_stall"] if out["safe_stall"] is not None else worst["floor"]
    out["exceptions"] = [{"field": r["field"], "floor": r["floor"], "spacing": r["spacing"],
                          "observed": (r["observed"] or {}).get("value")}
                         for r in sorted(consumers.values(), key=lambda r: -r["floor"]) if r["floor"] > bar]
    if has_c:
        # a STRONG edge contract above the bar is an exception too, so safe_stall keeps its
        # worst-consumer meaning (CS2R -> STG 13; ISETP -> @P0 POPC 26)
        out["exceptions"] += [{"field": "edge:%s:%s" % (e["kind"], e["consumer"]), "floor": e["spacing"],
                               "spacing": e["spacing"], "observed": None, "samples": e["samples"]}
                              for e in _edge_index(arch, mn)[0]
                              if e["kind"] in _EDGE_KINDS | _GUARD_KINDS and e["spacing"] > bar]
        # a STRONG pool over every consumer of a kind (RPCMOV -> any R reader 14) is an exception too
        out["exceptions"] += [{"field": "edge:%s:*" % k, "floor": v, "spacing": v, "observed": None,
                               "samples": None}
                              for k, v in sorted(_edge_index(arch, mn)[1].items())
                              if k in _EDGE_KINDS | _GUARD_KINDS and v > bar]
        out["exceptions"].sort(key=lambda e: -e["floor"])  # stable: the law's rows first on a tie
    return out


def _compact_row(r: dict) -> dict:
    o = r.get("observed") or {}
    ss = r.get("spacing_source") or {}
    if r.get("spacing") is not None:
        where = ss.get("law") or "/".join(str(x) for x in ss.get("pair") or ())
        c = " ".join(str(x) for x in (where, ss.get("tier"),
                                      "n=%s" % ss["samples"] if ss.get("samples") is not None else None,
                                      "thin" if ss.get("thin") else None) if x)
    else:
        c = ss.get("reason")
    return {"spacing": r.get("spacing"), "observed": o.get("value"), "observed_status": o.get("status"),
            "floor": r["floor"], "unsafe": bool(o.get("unsafe")), "contract": c}


def compact(rec: dict) -> dict:
    """The record as lookup output carries it (``timing``)."""
    obs = rec.get("observed")
    rows = {n: _compact_row(r) for n, r in list((rec.get("rows") or {}).items())
            + list((rec.get("bounds") or {}).items())}
    out = {k: rec.get(k) for k in ("schema", "source", "status", "safe_stall", "spacing", "cadence",
                                   "release", "read_release", "exceptions", "uncontracted")}
    out["observed"] = ({"value": obs["value"], "status": obs["status"], "field": obs.get("field"),
                        "unsafe": rec.get("spacing") is not None and obs["value"] < rec["spacing"]}
                       if obs else None)
    out["rows"] = rows
    out["unsafe_note"] = UNSAFE_NOTE if any(r["unsafe"] for r in rows.values()) else None
    out["status_note"] = STATUS_NOTES.get(rec.get("status"))
    return out


def mma_cycles(rec: dict) -> Optional[dict]:
    """A warp MMA record's contract-first cycles (``mma_result_cycles``): rows_0_7 / rows_8_15 before an
    ordinary reader, chain before the next MMA reads D as C, to_mma_ab as A or B; ``observed`` the
    silicon values. A row the contract does not cover is None. None for another form."""
    if rec.get("mnemonic", "").split(".")[0] not in ("HMMA", "IMMA", "QMMA", "OMMA", "BMMA"):
        return None
    rows = rec.get("rows") or {}

    def fl(n):
        return rows[n]["floor"] if n in rows and rows[n]["spacing"] is not None else None

    def ob(n):
        return (rows[n]["observed"] or {}).get("value") if n in rows else None
    to = (rec.get("consumers") or {}).get("to_mma")
    acc = _mma_acc(rec["mnemonic"])
    # an untyped spelling (HMMA) covers forms whose chain contracts differ (27 vs 29): no accumulator, no
    # chain answer
    return {"rows_0_7": fl("raw_d0"), "rows_8_15": fl("raw_d1"),
            "chain": fl("raw_acc") if acc is not None else None,
            "to_mma_ab": to["floor"] if to else None, "accumulator": acc,
            "observed": {"rows_0_7": ob("raw_d0"), "rows_8_15": ob("raw_d1"), "chain": ob("raw_acc")}}


def _domain(E: dict, root: str, unit: Optional[str]) -> str:
    """KernelScope pipemodel._domain's rule (a form's forwarding domain)."""
    if unit == "uniform":
        return "uniform"
    dm = E.get("domains") or {}
    if root in (dm.get("class_b") or ()) or root in (dm.get("fma") or ()):
        return "fma"
    if root in (dm.get("alu") or ()):
        return "alu"
    if unit == "alu":
        return "alu"
    if unit in ("fma", "fmaheavy"):
        return "fma"
    return "none"


def _kind(reg: Optional[str]) -> Optional[str]:
    if not reg:
        return None
    r = reg.upper()
    return "UP" if r.startswith("UP") else "UR" if r.startswith("UR") else "P" if r.startswith("P") else "R"


def _dest_kind(R, text: str, root: str, P: dict) -> str:
    """The register kind a producer writes when the caller names none: the first destination, else by
    form."""
    if " " in text:
        try:
            writes = list(R.operand_roles(text)[1])
        except Exception:  # unparsable: by form
            writes = []
        if writes:
            return _kind(writes[0])
    if any(_num((P.get(n) or {}).get("value")) is not None for n in ("pred_data", "pred_guard")):
        return "P"
    return "UR" if root.startswith("U") or root in ("R2UR", "S2UR") else "R"


def pair_need(arch: str, producer: str, consumer: str, reg: Optional[str] = None,
              as_guard: bool = False, exact: bool = True) -> Optional[dict]:
    """The spacing one read needs: ``producer`` writes ``reg`` and ``consumer`` reads it (``as_guard``:
    as its @-guard). The pair tables' value where they name the read, else the law's domain row with the
    class-B, 64-bit and wide bounds; ``spacing`` is the largest contract that applies, the exact pair's
    STRONG contract included when ``exact``. None when the law has no fixed spacing for the producer."""
    R = resolver()
    if R is None or arch not in law_arches():
        return None
    pt, ct = _clean(producer), _clean(consumer)
    pm, cm = (pt.split(None, 1) or [""])[0], (ct.split(None, 1) or [""])[0]
    if not pm or not cm:
        return None
    P = _resolve(R, arch, pm, pt if " " in pt else None)
    proot, croot = pm.split(".")[0], cm.split(".")[0]
    if not P.get("fixed") or proot in R.MMA_ROOTS:
        return None
    E = _entry(R, arch)
    has_c = isinstance(E.get("_contract"), dict)
    if has_c and exact:
        _require_floors(arch)
    fw = E.get("forward") or {}
    pmods, cmods = set(pm.split(".")[1:]), set(cm.split(".")[1:])
    kind = _kind(reg) or _dest_kind(R, pt, proot, P)
    rows, ckind = [], kind
    if kind == "P":
        guard = as_guard or croot in ((E.get("predicate") or {}).get("guard_readers") or ())
        ckind = "P.G" if guard else "P.D"
        pq = R.pred_result(arch, pm)
        g = R.guard_read(arch, cm, pm) if guard and not as_guard else None
        rows.append(_row("pred_guard" if guard else "pred_data",
                         g or pq.get("pred_guard" if guard else "pred_data"), has_c, arch))
        if not guard and reg:
            # the law's pair tables name this data read (sm_100a's IMAD carry into IADD3.X is 5
            # where its predicate.data is 4): a row beside the producer's, so the floor only rises.
            # The tables key on spellings, so a bare mnemonic pair is looked up too
            try:
                rr = R.raw_ready(arch, pt, ct, reg)
            except Exception:  # an unparsable pair: the producer's row stands
                rr = None
            if isinstance(rr, dict) and rr.get("rule") in ("pred_data_pair", "pred_data_producer_pair"):
                rows.append(_row(rr["rule"], rr, has_c, arch))
    elif kind == "UP":
        ckind = "UP.G" if as_guard else "UP.D"
        uq = R.upred_result(arch, pm)
        rows.append(_row("upred_guard" if as_guard else "upred_data",
                         uq.get("guard" if as_guard else "data"), has_c, arch))
    else:
        pr = None
        if reg and " " in pt and " " in ct:
            try:
                pr = R.pair_readiness(arch, pt, ct, reg)
            except Exception:  # an unparsable pair: the domain rule
                pr = None
        if isinstance(pr, dict) and _num(pr.get("value")) is not None:
            rows.append(_row("%s:%s" % (pr.get("table"), pr.get("key")), pr, has_c, arch))
        else:
            C = _resolve(R, arch, cm, ct if " " in ct else None)
            cu = set(_units(C))
            far = P.get("far") or {}
            far_read = bool(far) and ((far.get("when") == "xu" and "xu" in cu)
                                      or (far.get("when") == "variable" and not (cu & _ON_FIXED)))
            if far_read:
                rel = "raw_far"
            elif kind == "UR":
                rel = "raw_same" if "uniform" in cu else "raw_cross"
            else:
                pu, cu0 = (_units(P) or [None])[0], (_units(C) or [None])[0]
                dp, dc = _domain(E, proot, pu), _domain(E, croot, cu0)
                rel = "raw_same" if dp == dc and dp != "none" else "raw_cross"
            r = _row(rel, P.get(rel), has_c, arch)
            if r is None:  # the relation's value is unknown: the larger known
                r = _max_row([_row(n, P.get(n), has_c, arch) for n in ("raw_same", "raw_cross")])
            rows.append(r)
            if kind == "R":
                if {"WIDE", "HI"} & pmods:  # IMAD.WIDE / .HI: the high half's value
                    rows += [_row(n, P.get(n), has_c, arch) for n in ("raw_same", "raw_cross")]
                cb = set((E.get("domains") or {}).get("class_b") or ())
                if (proot in cb or croot in cb) and fw.get("class_b_bound") is not None:
                    rows.append(_row("class_b_bound", _law_item(R, E, ("forward", "class_b_bound"),
                                                                fw["class_b_bound"], fw.get("_prov")),
                                     has_c, arch))
                if (_WIDE & (pmods | cmods)) and fw.get("wide_bound") is not None:
                    rows.append(_row("wide_bound", _law_item(R, E, ("forward", "wide_bound"),
                                                             fw["wide_bound"], fw.get("_prov")),
                                     has_c, arch))
            if kind == "UR" and " " not in pt and hasattr(R, "umov_read"):
                # UMOV reads a uniform ALU result later than a uniform reader (units.uniform.to_umov);
                # pair_readiness answers that from full words, so a mnemonic pair asks for it here
                u = R.umov_read(arch, pm, cm)
                if u is not None:
                    rows.append(_row("to_umov:%s" % u["key"], u, has_c, arch))
    pos = _read_positions(R, pt, ct, reg) if ckind in _EDGE_KINDS else None
    ex = _pair_contract_row(arch, "pair_contract", pm, cm, ckind, pos) if exact and has_c else None
    if ex is not None and ckind in _EDGE_KINDS and ex["spacing_source"].get("tier") in _EDGE_TIERS:
        return _edge_contract(ex, rows)
    rows.append(ex)
    return _combine(rows)


# contract.pair sources that name the edge; producer_any_position pools every consumer, so it does not
_EDGE_TIERS = frozenset({"root_any_position", "root_position"})


def _read_positions(R, producer: str, consumer: str, reg: Optional[str]) -> list:
    """The census positions of one register read, one per consumer operand reading ``reg``; [] when
    unknown."""
    if not reg or " " not in producer or " " not in consumer:
        return []
    try:
        off = R.dest_offset(producer, reg)
        roles = R.src_roles(consumer, reg)
        slot = (R.operand_roles(producer)[1].get(reg) or (0,))[0]
    except Exception:  # unparsable: unknown position
        return []
    if off is None or not roles:
        return []
    return list(dict.fromkeys(("d%dh%d" % (slot, off), "%s%dh%d" % tuple(r)) for r in roles))
# the reads the edge's contract answers; a guard read keeps the law's guard row beside it (the
# predicate window is not monotone on every arch)
_EDGE_KINDS = frozenset({"R", "UR", "P.D", "UP.D"})
# pair-table rows: silicon measured on this producer, consumer and position
_PAIR_ROWS = frozenset(_PAIR_TABLES + ("raw_in", "to_dmma", "to_umov", "pred_data_pair",
                                       "pred_data_producer_pair"))


def _edge_contract(ex: dict, rows: list) -> dict:
    """A read with NVIDIA's STRONG edge contract: that value is the contract. The law's class keys are
    NVIDIA's minimum over a class, informational only; a pair-table row's silicon value, measured on
    the edge, still sets the floor above the contract (the IMAD.WIDE high half). Set-aside rows stay
    under ``superseded``."""
    keep, drop = [ex], []
    for r in rows:
        if r is None:
            continue
        o = (r.get("observed") or {}).get("value")
        if r["field"].split(":")[0] in _PAIR_ROWS and o is not None:
            keep.append(dict(r, spacing=None, spacing_source={"reason": "a class key's contract; "
                                                              "the edge's is pair_contract"},
                             floor=o, status="contract-unknown"))
        drop.append({"field": r["field"], "spacing": r["spacing"], "observed": o})
    out = _combine(keep)
    out["superseded"] = drop
    return out


def merge_safe_stall(rec: dict, table_value: Optional[int], table_basis: Optional[str]) -> dict:
    """The one rule for ``safe_stall``: ``{safe_stall, safe_stall_basis, safe_stall_source, fallback}``
    from a record and the July tables' answer; idempotent. contract: the record's number; fixed-over-15
    / variable: None; contract-unknown: the larger of the table latency and the law's worst floor
    (labelled fallback), else None; unknown / no-law: the table's answer, labelled."""
    st = rec.get("status")
    out = {"safe_stall": None, "safe_stall_basis": table_basis, "safe_stall_source": None, "fallback": None}
    if table_basis == "control" and st in ("variable", "unknown", "no-law"):
        return out
    if st == "contract":
        return dict(out, safe_stall=rec["safe_stall"], safe_stall_basis="latency", safe_stall_source="contract")
    if st == "fixed-over-15":
        return dict(out, safe_stall_basis="fixed-over-15",
                    safe_stall_source="contract" if rec.get("spacing") is not None else "law")
    if st == "variable":
        if table_basis == "no-data" and rec.get("release") is None and rec.get("read_release") is None:
            return out  # no result the law times (MEMBAR): no scoreboard claim either
        return dict(out, safe_stall_basis="scoreboard", safe_stall_source="law")
    if st == "contract-unknown":
        if table_value is not None and table_basis == "latency":
            return dict(out, safe_stall=max(table_value, (rec.get("worst") or {}).get("floor") or 0),
                        safe_stall_basis="latency", safe_stall_source="law+tables", fallback=FALLBACK_LABEL)
        if table_basis == "scoreboard":
            return dict(out, safe_stall_source="tables", fallback=FALLBACK_LABEL)
        return dict(out, safe_stall_basis="contract-unknown", safe_stall_source="law")
    if table_value is not None:
        return dict(out, safe_stall=table_value, safe_stall_source="tables", fallback=FALLBACK_LABEL)
    return out


def _tombstoned(rec: dict, field: str, value) -> Optional[str]:
    root = (rec.get("mnemonic") or "").split(".")[0]
    for t in TOMBSTONES:
        if t.get("field") == field and root in (t.get("roots") or ()) and t.get("value") == value:
            return t["id"]
    return None


# a cadence status a default may rest on (measured on the arch)
MEASURED_STATUSES = frozenset({"CONFIRMED", "measured"})


def throughput(rec: dict, table_stall: Optional[int] = None) -> dict:
    """``{throughput_stall, throughput_source, fallback, law_unapplied}``: the law's cadence as a stall,
    else the July table's (labelled, never a tombstoned value), else None. An unmeasured cadence never
    lowers the table's stall (owner's rule 2026-10-01); it rides in ``law_unapplied``."""
    cad = rec.get("cadence") or {}
    v = _num(cad.get("value"))
    table_ok = table_stall is not None and _tombstoned(rec, "throughput_stall", table_stall) is None
    if v is not None:
        # a shared per-SM unit serves four SMSPs: each SMSP's warp waits 4x the cadence
        law = min(15, max(1, math.ceil(v * (4 if cad.get("unit") == "cy/op/SM" else 1))))
        # a cadence measured on one warp alone is not the rate under occupancy: it never lowers a default
        one_warp = "one warp" in str(cad.get("unit") or "")
        measured = cad.get("status") in MEASURED_STATUSES and not one_warp
        if one_warp:
            # never the default: the table's stall when it stands, else unknown; the cadence is
            # information
            status = f"{cad.get('status') or 'unknown'} on one warp; the rate under occupancy is not measured"
            return {"throughput_stall": table_stall if table_ok else None,
                    "throughput_source": "tables" if table_ok else None,
                    "fallback": FALLBACK_LABEL if table_ok else None,
                    "law_unapplied": {"throughput_stall": law, "status": status}}
        if not (table_ok and law < table_stall and not measured):
            return {"throughput_stall": law, "throughput_source": "law", "fallback": None,
                    "law_unapplied": None}
        status = cad.get("status") or "unknown"
        return {"throughput_stall": table_stall, "throughput_source": "tables", "fallback": FALLBACK_LABEL,
                "law_unapplied": {"throughput_stall": law, "status": status}}
    if table_ok:
        return {"throughput_stall": table_stall, "throughput_source": "tables", "fallback": FALLBACK_LABEL,
                "law_unapplied": None}
    return {"throughput_stall": None, "throughput_source": None, "fallback": None, "law_unapplied": None}


def throughput_stall(rec: dict, table_stall: Optional[int] = None) -> Optional[int]:
    """throughput()'s stall alone."""
    return throughput(rec, table_stall)["throughput_stall"]
