"""The SM timing law's resolver: the one place the ISA atlas, KernelScope's
pipeline view and the SASS footer get an instruction's pipe, issue cadence,
peak rate and latencies (``law.json``, ``sass-isa/timing_law@1``;
docs/PUBLIC_API.md).

    import resolve                      # sass-isa/timing/resolve.py
    r = resolve.resolve("sm_120a", "IADD3")
    r["raw_same"]  -> {"value": 4, "unit": "cy", "status": "CONFIRMED",
                       "source": {"gpu": ..., "record": ..., "method": ..., "date": ...}, "note": ...}

Every number is a field object with unit and provenance; an unmeasured number
is ``{"status": "unknown"}``, never a guess. The law is curated from silicon
records; the pipe catalog (``schemas/<arch>/pipes.json``) fills the pipe and
peak for forms the law's pipe map does not name, with its own status. Pure
stdlib with no sass-isa imports, so any consumer can load this file alone.
"""
from __future__ import annotations

import collections
import copy
import hashlib
import json
import marshal
import os
import re
import sys
import threading
import time
from collections import OrderedDict
from typing import Dict, List, Optional, Sequence, Tuple, Union

try:
    from rsi_core import identity as _rsi_identity
except ImportError:     # loaded alone where rsi_core is not importable: no read set can be open
    _rsi_identity = None
try:
    from rsi_core import forksafe as _forksafe
except ImportError:     # loaded alone where rsi_core is not importable: plain locks, since such a process is no
    _forksafe = None    # serve's zygote forking op children


def _lock():
    """A lock that is free in every forked child (rsi_core.forksafe.fresh). A serve's zygote keeps this module loaded
    and forks a child per op, which keeps the parsed law and the memos, and so must never inherit a lock another
    thread of the parent held at the fork. What such a lock guarded may be part way through an update in the
    child, and each step of every update is one dict operation, so the child holds fewer cached parses or memoised
    lookups than its parent did (_memo scans afresh a table _SHARED does not list), never a wrong one."""
    return _forksafe.fresh(threading.Lock()) if _forksafe else threading.Lock()


# a file changed this recently may change again in the same clock tick without a new stat
_RACY_NS = getattr(_rsi_identity, "RACY_NS", 100_000_000)

HERE = os.path.dirname(os.path.abspath(__file__))
LAW_PATH = os.path.join(HERE, "law.json")
SCHEMA = "sass-isa/timing_law@1"

UNITS = ("fmaheavy", "fma", "alu", "uniform", "xu", "fp64", "tensor", "lsu",
         "adu", "cbu", "tex", "misc", "control")
#: NCU attributes no pipe to the op (pipes.json `pipe_control`): drawn, never held, no rate
NO_PIPE_UNITS = frozenset({"control"})
FIXED_UNITS = frozenset({"fmaheavy", "fma", "alu", "uniform"})
MMA_ROOTS = frozenset({"HMMA", "IMMA", "QMMA", "OMMA", "BMMA"})
#: fixed-latency roots whose result is a predicate: pred_data / pred_guard
PRED_ROOTS = frozenset({"ISETP", "FSETP", "HSETP2", "PLOP3", "R2P"})
#: uniform-predicate roots (nothing measured for a UP result)
UPRED_ROOTS = frozenset({"UISETP", "UFSETP", "UPLOP3", "UR2UP", "VOTEU"})
_WIDE = frozenset({"64", "U64", "S64"})
_PIPE_UNIT = {"pipe_" + u: u for u in UNITS}
#: an immediate, UR or RZ source (DFMA's operand bubble)
BUBBLE_SRC = re.compile(r",\s*(?:-?\|?)?(?:RZ|UR\d+|URZ|-?0x[0-9a-fA-F]+|-?[0-9.]+(?:e[+-]?\d+)?)\b")

_LOCK = _lock()
_CACHE: Dict[str, Tuple[tuple, dict]] = {}
#: path -> forget() count: a read that started before a forget() does not publish
_GEN: Dict[str, int] = {}
CACHE_MAX = 8
#: id -> dict for every dict inside the parses _CACHE holds. Only these tables have their lookups
#: memoised (_memo): every caller shares those parses, so none may edit them, while a law object a
#: caller built (law_from_bytes) is its own to edit and is scanned afresh each time.
_SHARED: Dict[int, dict] = {}
#: (id(table), mnemonic, scan) -> (table, (key, value)) for tables in _SHARED; each entry holds its
#: table, so no other table can take its id
_LOOKUPS: Dict[tuple, tuple] = {}
LOOKUPS_MAX = 1 << 16
#: resolve()'s answers: (arch, mnemonic, text) + _resolve_inputs -> the answer as marshal bytes.
#: A key holds a row's text, so a request that keeps nothing uses its batch's own memo
#: (_memo_store).
_RESOLVE_MEMO: "OrderedDict[tuple, bytes]" = OrderedDict()
_RESOLVE_MEMO_MAX = 8192
_RESOLVE_LOCK = _lock()


class LawObject(dict):
    """A parsed law; ``_sha`` names its bytes (pipes.json and rw_annotations.json are still read by path)."""


#: a law file's path, a law object (law_from_bytes), or None for this tree's law.json
LawRef = Optional[Union[str, LawObject]]


class LawError(ValueError):
    """The law file is unusable."""


def law_from_bytes(raw: bytes, origin: str = "law bytes") -> LawObject:
    """A law object from law-file bytes, accepted wherever a law ``path`` is."""
    if not isinstance(raw, (bytes, bytearray)):
        raise LawError(f"{origin}: law bytes, not {type(raw).__name__}")
    try:
        data = json.loads(raw)
    except ValueError as e:
        raise LawError(f"{origin} is not JSON: {e}") from None
    if not isinstance(data, dict) or data.get("schema") != SCHEMA or not isinstance(data.get("archs"), dict):
        raise LawError(f"{origin} is not a {SCHEMA} file")
    out = LawObject(data)
    out["_sha"] = hashlib.sha256(bytes(raw)).hexdigest()[:16]
    return out


def _identity(path: str) -> tuple:
    """ctime catches an in-place write keeping mtime and size; the inode an atomic replace. Each
    call is also a read of the file for any rsi_core.identity read set open around it (a cached
    view of a law catalog serves the file's content, so a memo hit is a read too)."""
    try:
        st = os.stat(path)
    except (FileNotFoundError, NotADirectoryError):
        if _rsi_identity is not None:
            _rsi_identity.note_absent(path)
        raise
    if _rsi_identity is not None:
        _rsi_identity.note(path)
    return _key(st)


def _key(st: os.stat_result) -> tuple:
    return st.st_mtime_ns, st.st_size, st.st_ino, st.st_ctime_ns


def law(path=None) -> dict:
    """The parsed law with ``_sha``: from a file (re-parsed when its identity
    changes, CACHE_MAX kept), this tree's law.json (None), or a law object."""
    if isinstance(path, dict):
        if not isinstance(path, LawObject):
            raise LawError("a law is passed as a path or a law object from law_from_bytes, not a plain dict")
        return path
    path = path or LAW_PATH
    ident = _identity(path)
    with _LOCK:
        hit = _CACHE.get(path)
        if hit and hit[0] == ident:
            _CACHE[path] = _CACHE.pop(path)          # most recently used last
            return hit[1]
        gen = _GEN.get(path, 0)
    start = time.time_ns()
    with open(path, "rb") as f:
        raw = f.read()
        st = os.fstat(f.fileno())
    data = law_from_bytes(raw, path)
    # kept only when the file read is the one the identity names (the open file, and the path
    # again after the read: a link moved away and back between the stat and the open reads
    # another file), it was read whole, and it last changed more than a clock tick ago: a write
    # of the same size in the tick of the stat leaves the stat as it was, so a parse kept then
    # would be served for the new bytes. Its age is taken when the read starts, since a
    # write after that comes a tick later and moves the stat, and the ctime alone dates the
    # change, because an mtime can be set ahead of the clock (a tar from a fast one)
    held = _key(st) == ident == _key(os.stat(path)) and len(raw) == st.st_size and \
        start - st.st_ctime_ns >= _RACY_NS
    with _LOCK:
        if held and _GEN.get(path, 0) == gen:         # no forget() since this read began
            _CACHE.pop(path, None)
            _CACHE[path] = (ident, data)
            while len(_CACHE) > CACHE_MAX:
                _CACHE.pop(next(iter(_CACHE)))
            _share()
    return data


def _share() -> None:
    """Point _SHARED at the dicts of the parses _CACHE now holds, and drop every memoised lookup
    and the timing digests of the parses it no longer holds (under _LOCK)."""
    _SHARED.clear()
    _LOOKUPS.clear()
    held = {id(data) for _ident, data in _CACHE.values()}
    for k in [k for k in _TIMING if k not in held]:
        del _TIMING[k]
    stack = [data for _ident, data in _CACHE.values()]
    while stack:
        o = stack.pop()
        if isinstance(o, dict):
            _SHARED[id(o)] = o
            stack.extend(o.values())
        elif isinstance(o, list):
            stack.extend(o)


def forget(path: "LawRef" = None) -> None:
    """Drop one law file's parsed copy; a read in flight does not put it back."""
    path = path or LAW_PATH
    with _LOCK:
        _CACHE.pop(path, None)
        _GEN[path] = _GEN.get(path, 0) + 1
        _share()
    with _RESOLVE_LOCK:
        _RESOLVE_MEMO.clear()
    if _NATIVE_LIB_CACHE[0] is not None:
        # a path no UTF-8 holds never reached libtiming (its calls refuse it), and it still clears its memos
        pb = str(path).encode("utf-8", "surrogateescape")
        with _native_mod().CALL_LOCK:  # libtiming's store mutex, which a fork must never copy held
            _NATIVE_LIB_CACHE[0].timing_forget(pb, len(pb))


def law_digest(path: "LawRef" = None) -> str:
    """The law file's digest: its bytes, NVIDIA's contract objects included. Whatever shows or
    serves the whole law, or keeps resolve()'s full answers, keys on it ("none" when the law is
    unreadable)."""
    try:
        return law(path)["_sha"]
    except (OSError, ValueError):
        return "none"


#: the keys of NVIDIA's contract layer in law.json: an item's ``contract`` object, a section's
#: ``_contract`` map and the arch's own ``_contract``. timing/contract.py --write writes every one
#: from the scheduler's pinned floor tables, and its strip() removes exactly these.
CONTRACT_KEYS = frozenset({"contract", "_contract"})
#: the fields contract_fields adds to an answer: NVIDIA's contract beside a spacing
ANSWER_CONTRACT_KEYS = frozenset({"contract", "contract_source"})
#: id(parse) -> (parse, timing digest) for the parses _CACHE holds (_share drops the others), so it
#: keeps no parse alive the cache let go, and no other parse can take an id while it is here
_TIMING: Dict[int, tuple] = {}


def _without(o, keys: frozenset):
    """A copy of JSON data ``o`` without the dict keys in ``keys``, at any depth."""
    if isinstance(o, dict):
        return {k: _without(v, keys) for k, v in o.items() if k not in keys}
    if isinstance(o, list):
        return [_without(v, keys) for v in o]
    if isinstance(o, tuple):
        return tuple(_without(v, keys) for v in o)
    return o


def _timing_sha(data: dict) -> str:
    # key order kept: a lookup that takes the first match in a table could answer otherwise after
    # a reorder, so a reorder is another law
    body = _without({k: v for k, v in data.items() if k != "_sha"}, CONTRACT_KEYS)
    raw = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()[:16]


def timing_digest(path: "LawRef" = None) -> str:
    """The digest of the timing law: law.json without NVIDIA's contract objects (CONTRACT_KEYS),
    which timing/contract.py --write rewrites whenever the scheduler's floor tables are re-pinned.
    Every timing answer (a field's value, unit, status and provenance, raw_ready, the read
    descriptions and law_form keys) reads only this part, so a record of timing answers made in
    another process (the position census, law_class_floors) carries it and survives a contract
    rewrite. It is not the identity of resolve()'s full answers, which carry the contracts
    beside the spacings (law_digest). A law object is digested as it is now, never memoized, since
    its caller may edit it; "none" when the law is unreadable."""
    try:
        data = law(path)
    except (OSError, ValueError):
        return "none"
    if isinstance(path, LawObject):
        return _timing_sha(data)
    with _LOCK:
        hit = _TIMING.get(id(data))
        if hit is not None and hit[0] is data:
            return hit[1]
    out = _timing_sha(data)
    with _LOCK:
        if any(held is data for _ident, held in _CACHE.values()):
            _TIMING[id(data)] = (data, out)
    return out


def archs(path: "LawRef" = None) -> List[str]:
    try:
        return sorted(law(path)["archs"])
    except (OSError, ValueError):
        return []


def _copy(obj):
    """Deep copy of law data: marshal is 10x faster than deepcopy for JSON types
    (deepcopy was 95% of pipemodel.analyze); deepcopy for anything else."""
    try:
        return marshal.loads(marshal.dumps(obj))
    except ValueError:
        return copy.deepcopy(obj)


def entry(arch: str, path: "LawRef" = None) -> Optional[dict]:
    """The arch's raw law entry (a copy), or None."""
    e = law(path)["archs"].get(arch)
    return _copy(e) if e is not None else None


def _prov(sec: Optional[dict], own: Optional[dict] = None) -> dict:
    """A section's provenance, overridden by an item's own status / note."""
    p = dict((sec or {}).get("_prov") or {})
    if own:
        for k in ("status", "note"):
            if own.get(k) is not None:
                p[k] = own[k]
        if own.get("source"):
            p["source"] = own["source"] if isinstance(own["source"], dict) \
                else dict(p.get("source") or {}, record=own["source"])
    return p


def field(value, unit: str, prov: dict) -> dict:
    """A number with its unit and provenance; None is unknown."""
    if value is None or (isinstance(value, (int, float)) and value < 0):
        out = {"status": "unknown", "unit": unit}
        if prov.get("known"):
            # a per-op entry that says so: nothing may stand in for it
            out["known"] = True
            if prov.get("note"):
                out["note"] = prov["note"]
        return out
    out = {"value": value, "unit": unit, "status": prov.get("status") or "unknown"}
    for k in ("source", "note", "from", "rule", "pipe_provenance"):
        if prov.get(k) is not None:
            out[k] = prov[k]
    return out


UNKNOWN = {"status": "unknown"}


#: the sections a bare number's contract sits in (``_contract``, by dotted path)
_CONTRACT_SECTIONS = (("units", "tensor"), ("units", "uniform"), ("units", "xu"), ("forward",),
                      ("predicate",), ("upredicate",), ("fixed_overrides",), ("issue",))


def contract_of(E: dict, path: Sequence[str]) -> Optional[dict]:
    """The contract object for the item at ``path``: in the item, else in its
    section's ``_contract`` map."""
    o = E
    for k in path:
        o = o.get(k) if isinstance(o, dict) else (o[int(k)] if isinstance(o, list) and str(k).isdigit()
                                                  and int(k) < len(o) else None)
        if o is None:
            break
    if isinstance(o, dict) and isinstance(o.get("contract"), dict):
        return o["contract"]
    path = tuple(path)
    for sec in _CONTRACT_SECTIONS:
        if path[:len(sec)] == sec:
            m = E
            for k in sec:
                m = (m or {}).get(k)
            c = ((m or {}).get("_contract") or {}).get(".".join(path[len(sec):]))
            return c if isinstance(c, dict) else None
    return None


def contract_fields(E: dict, path: Optional[Sequence[str]]) -> dict:
    """{contract, contract_source} for the law item at ``path`` ({} when the arch has no contracts)."""
    if not isinstance(E.get("_contract"), dict):
        return {}
    if path is None:
        return {"contract": None, "contract_source": {"reason": "not a law spacing (no contract)"}}
    c = contract_of(E, path)
    law_path = ".".join(str(x) for x in path)
    if c is None:
        return {"contract": None, "contract_source": {"law": law_path, "reason": "the law holds no contract "
                                                                                 "for this item"}}
    src = {"law": law_path, "tier": c.get("source")}
    for k, v in c.items():
        if k not in ("value", "source") and v is not None:
            src[k] = v                   # every field the contract object carries (timing/contract.py _obj)
    return {"contract": c.get("value"), "contract_source": src}


def _max_contract(cs: Sequence[dict]) -> dict:
    """The largest of several positions' contracts (a read at every one of them)."""
    known = [c for c in cs if c and c.get("contract") is not None]
    if known:
        return max(known, key=lambda c: c["contract"])
    return next((c for c in cs if c), {})


def _in_order(want: Sequence[str], mods: Sequence[str]) -> bool:
    """``want`` is an ordered subsequence of ``mods`` (F2F.F64.F32 is not F2F.F32.F64)."""
    it = iter(mods)
    return all(any(m == w for m in it) for w in want)


def _form_match(form: str, root: str, mods: Sequence[str]) -> bool:
    if form.endswith("*"):
        return root.startswith(form[:-1])
    fp = form.split(".")
    return fp[0] == root and _in_order(fp[1:], mods)


def rule_for(arch_entry: Optional[dict], mnemonic: str) -> Tuple[int, Optional[dict]]:
    """The first pipe-map rule of ``arch_entry`` whose forms match."""
    pm = (arch_entry or {}).get("pipe_map") or {}
    parts = mnemonic.split(".")
    root, mods = parts[0], parts[1:]
    for k, r in enumerate(pm.get("rules") or ()):
        if any(_form_match(f, root, mods) for f in r.get("forms") or ()):
            return k, r
    return -1, None


#: a convert's type modifiers ARE the op (F2F.F64.F32 is not F2F.F64.F64)
CONVERT_ROOTS = frozenset({"F2F", "F2I", "I2F", "FRND", "I2I", "F2IP", "I2FP", "F2FP"})
TYPE_MODS = frozenset({"F16", "BF16", "F32", "F64", "TF32", "E4M3", "E5M2", "E2M1", "E3M2",
                       "E2M3", "UE8M0", "S8", "U8", "S16", "U16", "S32", "U32", "S64", "U64"})


def _types(mods: Sequence[str]) -> List[str]:
    return [m for m in mods if m in TYPE_MODS]


#: An atomic's operation and type are the op: ATOMG.ADD holds only for ADD of
#: that type; a key naming none (ATOMG.STRONG.GPU) is the root's drawn value.
ATOMIC_ROOTS = frozenset({"ATOM", "ATOMG", "ATOMS", "RED", "REDG", "REDS"})
ATOMIC_OPS = frozenset({"ADD", "EXCH", "MIN", "MAX", "AND", "OR", "XOR", "INC", "DEC", "CAS", "CAST",
                        "SAFEADD", "POPC", "ARRIVE"})
_ATOMIC_TYPES = TYPE_MODS | {"F16x2", "BF16x2", "F16X2", "BF16X2"}


def _atom_sig(mods: Sequence[str]) -> List[str]:
    return sorted(m for m in mods if m in ATOMIC_OPS or m in _ATOMIC_TYPES)


def _same_timing(a, b) -> bool:
    return json.dumps(_without(a, CONTRACT_KEYS), sort_keys=True) == \
        json.dumps(_without(b, CONTRACT_KEYS), sort_keys=True)


def _scan_kv(table: dict, mnemonic: str):
    """(key, value) of the most specific key whose modifiers appear in order (a
    convert must name exactly its types). Disagreeing equal keys (LDG.64 40,
    LDG.NA 376 for LDG.E.64.NA): a known unknown wins, else the larger, inferred."""
    parts = mnemonic.split(".")
    best, hits = -1, []
    conv = parts[0] in CONVERT_ROOTS
    atom = parts[0] in ATOMIC_ROOTS
    for k, v in (table or {}).items():
        if k.startswith("_"):
            continue
        kp = k.split(".")
        if conv and _types(kp[1:]) != _types(parts[1:]):
            continue
        if atom and set(kp[1:]) & ATOMIC_OPS and _atom_sig(kp[1:]) != _atom_sig(parts[1:]):
            continue
        if kp[0] == parts[0] and _in_order(kp[1:], parts[1:]):
            if len(kp) > best:
                best, hits = len(kp), [(k, v)]
            elif len(kp) == best:
                hits.append((k, v))
    if not hits:
        return None, None
    # keys that agree but for NVIDIA's contract objects are one timing answer: no timing answer
    # reads a contract (timing_digest)
    if len(hits) == 1 or all(_same_timing(v, hits[0][1]) for _k, v in hits):
        return hits[0]
    def num(v):
        return v if isinstance(v, (int, float)) else (v.get("value") if isinstance(v, dict) else None)
    for k, v in hits:
        if isinstance(v, dict) and "value" not in v and v.get("status") == "unknown":
            return k, v
    vals = [(num(v), k) for k, v in hits]
    if all(isinstance(x, (int, float)) for x, _k in vals):
        top, tk = max(vals)
        return tk, {"value": top, "status": "inferred",
                    "note": "keys %s match equally: the larger is drawn (no cell timed this form)"
                            % " / ".join(k for _x, k in vals)}
    return hits[0]


def _scan_pol(table: dict, mnemonic: str):
    """_scan_kv, then again with policy modifiers set aside on both sides
    (_policy_prov marks that value drawn)."""
    k, v = _scan_kv(table, mnemonic)
    if k is not None or not table:
        return k, v
    strip = lambda x: ".".join(p for p in x.split(".") if p not in POLICY_MODS)  # noqa: E731
    back: Dict[str, List[str]] = {}
    for k_ in table:
        if not k_.startswith("_"):
            back.setdefault(strip(k_), []).append(k_)
    k2, _v = _scan_kv({s_: s_ for s_ in back}, strip(mnemonic))
    if k2 is None:
        return None, None
    ks = back[k2]
    if len(ks) == 1:
        return ks[0], table[ks[0]]
    # several scopes' keys (LD.STRONG.GPU, LD.STRONG.SYS) tie as _scan_kv's do
    tk, tv = _scan_kv({"%s.%s" % (k2, i): table[k_] for i, k_ in enumerate(ks)},
                      k2 + "".join(".%d" % i for i in range(len(ks))))
    if isinstance(tv, dict) and "match equally" in str(tv.get("note")):
        tv = dict(tv, note="keys %s match equally: the larger is drawn (no cell timed this form)"
                  % " / ".join(ks))
    return (ks[int(tk.rsplit(".", 1)[1])] if tk else None), tv


def _memo(scan, table: dict, mnemonic: str):
    # a solve resolves thousands of text pairs over a few hundred mnemonics, and each
    # scan splits every key of the table (the law clamp made this the solve's cost)
    if _SHARED.get(id(table)) is not table:
        return scan(table, mnemonic)
    key = (id(table), mnemonic, scan)
    hit = _LOOKUPS.get(key)
    if hit is not None and hit[0] is table:
        return hit[1]
    out = scan(table, mnemonic)
    if len(_LOOKUPS) >= LOOKUPS_MAX:
        _LOOKUPS.clear()
    _LOOKUPS[key] = (table, out)
    return out


def _lookup_kv(table: dict, mnemonic: str):
    return _memo(_scan_kv, table, mnemonic)


def _lookup(table: dict, mnemonic: str):
    return _lookup_kv(table, mnemonic)[1]


def _lookup_pol(table: dict, mnemonic: str):
    return _memo(_scan_pol, table, mnemonic)


def _forms_cap(forms, root: str, mods: Sequence[str]):
    """(cap, form) for a class value measured with ``forms`` (a list, or {form:
    status}): None when unlisted forms are not capped, "inferred" when not listed."""
    if forms is None:
        return None, None
    names = [f for f in forms if not f.startswith("_")]
    if isinstance(forms, dict) and forms.get("_exact"):
        # the spellings the records timed, exactly (UIADD3 is not UIADD3.64 or UIADD3.X)
        mn = ".".join([root] + list(mods))
        return (forms[mn], mn) if mn in names else ("inferred", None)
    hit = [f for f in names if _form_match(f, root, mods)]
    if not hit:
        return "inferred", None                  # an empty list: none measured
    top = max((not x.endswith("*"), len(x.split("."))) for x in hit)
    best = [x for x in hit if (not x.endswith("*"), len(x.split("."))) == top]
    if not isinstance(forms, dict):
        return None, best[0]
    # equally specific entries: the weaker evidence holds
    f = min(best, key=lambda x: _ST_RANK.get(forms[x], 0))
    return forms[f], f


def _capped(prov: dict, cap: Optional[str], note: str) -> dict:
    """``prov`` at most ``cap`` (statuses only go down)."""
    if cap and _ST_RANK.get(prov.get("status"), 0) > _ST_RANK.get(cap, 0):
        return dict(prov, status=cap, note=note)
    return prov


#: policy modifiers: a value timed without them does not hold for a form with them
POLICY_MODS = frozenset({"STRONG", "GPU", "SYS", "NA", "EL", "EF", "EU", "LU", "MMIO", "BYPASS", "ZFILL",
                         "CONSTANT", "LTC64B", "LTC128B", "LTC256B", "PRIVATE"})


#: modifiers changing operation or width: a value timed without one does not stand for a form with it
SIG_MODS = frozenset({"256", "ENL2", "CAS", "CAST", "SPIN", "64", "128", "F64", "U64", "S64"})


def _sig_missing(key: Optional[str], mnemonic: str) -> set:
    return (set(mnemonic.split(".")[1:]) & SIG_MODS) - set((key or "").split(".")[1:])


def _policy_prov(key: Optional[str], mnemonic: str, prov: dict, what: str) -> dict:
    """``prov`` inferred when the mnemonic carries a policy modifier the key lacks."""
    if not key:
        return prov
    mm, km = set(mnemonic.split(".")[1:]), set(key.split(".")[1:])
    # a policy modifier on one side only; a bare root (the atlas family row) takes the timed spelling
    miss = ((mm - km if "." not in mnemonic else mm ^ km) & POLICY_MODS) | _sig_missing(key, mnemonic)
    if not miss or prov.get("status") in (None, "unknown", "inferred"):
        return prov
    return dict(prov, status="inferred", note="%s timed for %s, not with %s: its value is drawn"
                % (what, key, ".".join(sorted(miss))))


def mma_d_type(mnemonic: str) -> Optional[str]:
    """The D type of a warp MMA: the first type modifier after the shape."""
    for m in mnemonic.split(".")[1:]:
        if m in ("F16", "F32", "S32", "BF16", "F64"):
            return m
    return None


_CAT: Dict[str, Tuple[int, dict]] = {}


def catalog(arch: str, root: Optional[str] = None) -> Optional[dict]:
    """``{key: entry}`` (variants folded in), or None without a catalog. Every caller gets the
    one parse held for the file, and resolve() keeps answers read from it, so copy before you edit."""
    base = root or os.path.dirname(HERE)
    path = os.path.join(base, "schemas", arch, "pipes.json")
    try:
        mt = _identity(path)
    except OSError:
        with _LOCK:
            _CAT.pop(path, None)        # a file that comes back is parsed again (_resolve_inputs)
        return None
    with _LOCK:
        hit = _CAT.get(path)
        if hit and hit[0] == mt:
            return hit[1]
    with open(path) as f:
        raw = json.load(f)
        named = _still_names(path, mt, f)
    idx: Dict[str, dict] = {}
    for k, v in raw.items():
        if isinstance(v, dict):
            idx[k] = v
            for var in v.get("variants") or ():
                idx.setdefault(var, v)
    with _LOCK:
        if named:
            _CAT[path] = (mt, idx)
        else:
            _CAT.pop(path, None)        # this caller got another parse than the held one (below)
    return idx


def _still_names(path: str, ident: tuple, f) -> bool:
    """``ident``, taken from ``path`` before it was opened as ``f``, names the file that was read,
    and the path still names it. A link moved away and back between the stat and the open reads
    another file, whose parse must not be held under this identity (law() checks the same).

    catalog() and identical() keep one rule that resolve()'s memo rests on: a call that returns
    either returns the parse that is held, or leaves another one held, or leaves none. So a parse
    that is still the held one after an answer was worked out is the parse every read in between
    was given. A call that raises gives no parse, and resolve() lets it through, so nothing is
    kept then: do not catch one while an answer is worked out. law() is not held to the rule (it
    returns a parse it does not hold and leaves the old one), because the answer reads the law
    from the parse object the key names, never through the path."""
    try:
        return _key(os.fstat(f.fileno())) == ident == _key(os.stat(path))
    except OSError:
        return False


def catalog_entry(cat: Optional[dict], mnemonic: str) -> Optional[dict]:
    """A form's catalog entry: its own key, else the longest key whose modifiers
    it carries, preferring the form's modifier order."""
    if not cat:
        return None
    if isinstance(cat.get(mnemonic), dict):
        return cat[mnemonic]
    ent = _catalog_entry_by_mods(cat, mnemonic)
    sup = ent.get("superset") if isinstance(ent, dict) else None
    if isinstance(sup, dict):
        # an exact-spelling correction (step 7a): a longer spelling reads the replaced label, unconfirmed
        ent = dict(ent, pipe=sup.get("pipe"), pipe_raw=sup.get("pipe_raw"),
                   pipe_label=sup.get("pipe_label"),
                   status=sup.get("status"), pipe_evidence=sup.get("pipe_evidence"),
                   pipe_provenance=dict(ent.get("pipe_provenance") or {}, basis="undecided",
                                        assumed=True, text=sup.get("note")))
        for k_ in ("pipe_corrected", "law_label", "superset", "pipe_port", "subpipe",
                   "subpipe_detail", "subpipe_source"):
            ent.pop(k_, None)
    return ent


def _catalog_entry_by_mods(cat: dict, mnemonic: str) -> Optional[dict]:
    parts = mnemonic.split(".")
    root, mods = parts[0], parts[1:]
    have = collections.Counter(mods)
    best, bk = None, None
    for k in cat:
        kp = k.split(".")
        # count repeats: FRND.F64.F64 is not FRND.F64.TRUNC's prefix key
        if kp[0] != root or collections.Counter(kp[1:]) - have:
            continue
        rank = (len(kp), _in_order(kp[1:], mods))
        if best is None or rank > best:
            best, bk = rank, k
    return cat[bk] if bk else None


def _catalog_prov(ent: dict, arch: str, what: str) -> dict:
    """Evidence for an entry's ``pipe`` or ``peak``: measured, inherited,
    inferred or unknown (a seed-hypothesis peak is unknown)."""
    st = str(ent.get("status") or "unknown")
    ev = str(ent.get(what + "_evidence") or "none")
    detail = str(ent.get("evidence_detail") or "")
    seed = what == "peak" and "seed hypothesis" in detail   # the rate is the seed's
    if st.startswith("inherited"):
        status = "inherited"
    elif not st.startswith("measured"):
        status = "unknown"
    elif ev in ("measured", "confirmed") and not seed:
        status = "measured"
    elif ev == "bound":
        status = "inferred"
    elif what == "pipe" and ev == "none":
        status = "inferred"          # the catalog's class assignment, no pipe counter
    else:
        status = "unknown"
    return {"status": status,
            "source": {"record": f"schemas/{arch}/pipes.json (status {st}, {what}_evidence {ev})",
                       "method": detail or None},
            "note": "the pipe catalog: " + st}


def _num(x, prov: dict):
    """(value, provenance): a field object carries its own, a plain number the section's."""
    if isinstance(x, dict):
        p = dict(prov)
        for k in ("status", "note", "from", "rule"):
            if x.get(k) is not None:
                p[k] = x[k]
        if x.get("source"):
            p["source"] = dict(prov.get("source") or {}, **x["source"])
        if x.get("value") is None:
            p["known"] = True
        return x.get("value"), p
    return x, prov


CBANK_SRC = re.compile(r"\bc\[")
UR_SRC = re.compile(r",\s*-?\|?UR\d+\b")


def _bubble(rule: dict, text: Optional[str]) -> Optional[bool]:
    """An immediate / UR / RZ source where the rule times one; None for c[] (not timed)."""
    if not rule.get("bubble"):
        return False
    if not text:
        # no text: a register source, unless only the immediate form was timed (QMUL4 on B200)
        return None if rule.get("bubble_operand") == "imm" else False
    if rule.get("bubble_operand") == "imm":
        # only an immediate source was timed with the bubble (QMUL4 on B200)
        body = text.split(";")[0]
        if CBANK_SRC.search(body) or re.search(r",\s*-?\|?(?:RZ|URZ|UR\d+)\b", body):
            return None
        return bool(re.search(r",\s*-?\|?(?:0x[0-9a-fA-F]+|\d[0-9.]*(?:e[+-]?\d+)?)\b", body))
    if rule.get("bubble_operand", "any") == "c":
        ops = [o.strip() for o in text.split(";")[0].split(",")]
        if len(ops) >= 4 and CBANK_SRC.search(ops[-1]):
            return None
        return len(ops) >= 4 and bool(re.fullmatch(
            r"-?\|?(?:RZ|UR\d+|URZ|-?0x[0-9a-fA-F]+|-?[0-9.]+(?:e[+-]?\d+)?)\|?", ops[-1]))
    if CBANK_SRC.search(text.split(";")[0]):
        return None
    return bool(BUBBLE_SRC.search(text))


#: an fp64 source that is not a register: an immediate, a UR (URZ) or RZ
_FP64_IMM = re.compile(r"[+-]?(?:0x[0-9a-fA-F]+|\d[0-9.]*(?:e[+-]?\d+)?|INF|QNAN|NAN)")


def _fp64_bubble_kinds(text: Optional[str]) -> Optional[List[Tuple[str, str]]]:
    """(kind, position) of an fp64 op's non-register sources; None for c[] or unknown."""
    body = text.split(";")[0]
    if CBANK_SRC.search(body):
        return None
    out = []
    for pos, o in zip("ABC", [x.strip() for x in body.split(",")][1:]):
        # .reuse sits after the bars (-|R22|.reuse): drop it first, then the sign and the bars
        o = re.sub(r"\.reuse$", "", o).lstrip("-").strip("|")
        if re.fullmatch(r"R\d+", o):
            continue
        if o == "RZ":
            out.append(("rz", pos))
        elif o == "URZ" or re.fullmatch(r"UR\d+", o):
            out.append(("ur", pos))
        elif _FP64_IMM.fullmatch(o):
            out.append(("imm", pos))
        else:
            return None
    return out


_GO_REG = re.compile(r"-?\|?R\d+\|?(?:\.reuse)?")
_GO_IMM = r"(?:\s*\+\s*-?0x[0-9a-fA-F]+)?"
_GO_ADDR = {
    # the guard-off cells' address shapes
    "LDG": re.compile(r"desc\[UR\d+\]\[R\d+(?:\.reuse)?\.64" + _GO_IMM + r"\]"),
    "LDS": re.compile(r"\[R\d+(?:\.reuse)?" + _GO_IMM + r"\]"),
    "LDC": re.compile(r"c\[0x[0-9a-fA-F]+\]\[0x[0-9a-fA-F]+\]"),
}


def _guard_off_sources_timed(root: str, text: str, ent: dict) -> bool:
    """``text``'s sources are of the kinds the guard-off cells timed."""
    ops = [o.strip() for o in text.split(";")[0].split(",")][1:]
    if not ops:
        return False
    if root == "S2R":
        return ops[0] in (ent.get("srs") or ())
    if root in _GO_ADDR:
        return len(ops) == 1 and bool(_GO_ADDR[root].fullmatch(ops[0]))
    return all(_GO_REG.fullmatch(o) for o in ops)


def _guard_off(E: dict, mnemonic: str, units: Optional[Sequence[str]], text: Optional[str]):
    """((write, prov), (read, prov)) of a setter whose guard is off for every
    lane, from units.<u>.guard_off for the exact timed mnemonic and sources;
    anything else gets None, never a drawn value."""
    none = {"status": "unknown", "note": "no guard-off release was measured for this form"}
    for u in units or ():
        ud = (E.get("units") or {}).get(u)
        go = ud.get("guard_off") if isinstance(ud, dict) else None
        if not isinstance(go, dict) or not isinstance(go.get("value"), dict):
            continue
        ent = go["value"].get(mnemonic)
        if not isinstance(ent, dict):
            continue
        if text and not _guard_off_sources_timed(mnemonic.split(".", 1)[0], text, ent):
            n_ = dict(none, note="the guard-off release was timed with other sources (%s): not this form's"
                      % (ent.get("srs") and "special register " + " / ".join(ent["srs"])
                         or "register operands, a register address"))
            return (None, n_), (None, n_)
        p_ = _prov(ud, go)
        if ent.get("status"):
            p_["status"] = ent["status"]
        return tuple((ent.get(k), p_ if isinstance(ent.get(k), (int, float)) else none)
                     for k in ("write", "read"))
    return (None, none), (None, none)


def _fp64_bubble(br: dict, root: str, text: Optional[str]):
    """fp64 write release by source kinds (units.fp64.bubble_release) ->
    (value, status, note); untimed kinds or positions draw it, inferred."""
    if not text:
        return None, None, None
    kinds = _fp64_bubble_kinds(text)
    if kinds is None:
        return None, "inferred", ("%s with a constant-bank or unrecognised source: not timed; the register "
                                  "form's value" % root)
    if not kinds:
        return None, None, None
    timed = ((br.get("operands") or {}).get(root)) or {}
    what = " and ".join("%s in %s" % k for k in kinds)
    if len(kinds) == 1:
        if kinds[0][1] in (timed.get(kinds[0][0]) or ()):
            return br["value"][root], None, None
        return br["value"][root], "inferred", ("%s with %s: not timed (timed: %s); the value of the timed "
                                               "positions" % (root, what, "; ".join(
                                                   "%s in %s" % (k, "/".join(v)) for k, v in timed.items())))
    two = (br.get("two") or {}).get(root)
    if len(kinds) == 2 and two is not None:
        t2 = sorted(tuple(x) for x in ((br.get("two_operands") or {}).get(root) or ()))
        if sorted(kinds) == t2:
            return two, None, None
        return two, "inferred", ("%s with %s: not timed (timed: %s); the timed two-source value"
                                 % (root, what, " and ".join("%s in %s" % x for x in t2)))
    return br["value"][root], "inferred", ("%s with %s: not timed; the one-source value, an upper bound "
                                           "(each source not fetched frees the barrier earlier)" % (root, what))


def _unit_family(u: Optional[str]) -> Optional[str]:
    """A unit's pipe: the FMA sub-pipes (fmaheavy, fma, NCU's fmalite) are fma."""
    return "fma" if u in ("fma", "fmaheavy", "fmalite") else u


def pipe_label_field(ent: Optional[dict], arch: str) -> dict:
    """The catalog's ``pipe_label`` as a field object: the one pipe name every
    surface shows (step 14), with its basis as ``status``. resolve() adds
    ``law_agrees`` (sm_100a F2F.F64: catalog fp64, law xu); ``shown`` is the
    label unless the law's unit is measured and the label is not."""
    if not isinstance(ent, dict) or not isinstance(ent.get("pipe_label"), str):
        return dict(UNKNOWN)
    pv = ent.get("pipe_provenance") if isinstance(ent.get("pipe_provenance"), dict) else {}
    basis = pv.get("basis")
    if pv.get("confirmed") and basis in ("identical", "inherited", "undecided"):
        # step 16: an owner-confirmed copy is still a copy
        status = "inherited"
    elif pv and not pv.get("assumed", True):
        status = "measured"
    elif basis in ("inherited", "undecided"):
        status = basis
    elif basis == "identical":
        # step 15: the donor's label on an unchanged instruction (docs/ARCH_IDENTITY.md)
        status = "inherited"
    else:
        status = "assumed"
    pipe = str(ent.get("pipe") or "")
    out = {"value": ent["pipe_label"], "unit": "label", "status": status,
           "shown": ent["pipe_label"],
           "pipe": pipe[len("pipe_"):] if pipe.startswith("pipe_") else pipe,
           "source": {"record": "schemas/%s/pipes.json (pipe %s, subpipe %s)"
                                % (arch, ent.get("pipe"), ent.get("subpipe"))}}
    if pv.get("text"):
        out["note"] = pv["text"]
    if pv:
        out["pipe_provenance"] = dict(pv)
    for k in ("subpipe", "subpipe_detail", "subpipe_source"):
        if ent.get(k):
            out[k] = ent[k]
    if isinstance(ent.get("pipe_port"), str) and ent["pipe_port"]:
        # the measured port that names a family pipe (pipes.json step 14: tma under pipe_tensor)
        out["port"] = ent["pipe_port"]
    return out


def _resolve_uncached(arch: str, mnemonic: str, text: Optional[str] = None,
                      path: "LawRef" = None, root: Optional[str] = None) -> dict:
    out = _resolve_own(arch, mnemonic, text, path, root)
    idn = identical_for(arch, mnemonic, path, root)
    if idn is None:
        return out
    donor = _resolve_own(idn["donor"], mnemonic, text, path, root)
    if _copies_an_assumed_pipe(out, donor):
        # a label the donor never verified: nothing rests on it here either
        out = _resolve_own(arch, mnemonic, text, path, root, assume_pipe=True)
    return _merge_identical(out, donor, idn)


def _resolve_py(arch: str, mnemonic: str, text: Optional[str] = None,
                path: "LawRef" = None, root: Optional[str] = None, compute=None) -> dict:
    """Field objects for one form: the arch's own, plus its donor's where it has
    none for an unchanged instruction (``timing/identical.json``).

    An answer read from files is memoized (_RESOLVE_MEMO) under the identity of every file it
    read (_resolve_inputs). A law object is answered afresh, and so is anything that function
    cannot name. A hit is a copy of its own. A miss is the answer as it was worked out, as on main,
    and can hold objects of the shared parses, so no caller may edit an answer. ``compute``, when
    given, works out a miss instead of Python (libtiming, where it answers, which reads the files
    by path), so a hit stays in Python whichever path answers; its answers are kept under keys of
    their own, and only when libtiming read the files the key names."""
    kept = None if isinstance(path, dict) else _memo_store("resolve", _RESOLVE_MEMO)
    inputs = _resolve_inputs(arch, mnemonic, path, root) if kept is not None else None
    if inputs is None:
        return compute() if compute else _resolve_uncached(arch, mnemonic, text, path, root)
    files, tables = inputs
    # libtiming's answers are kept apart from Python's, so a shadow mode's Python side, or mode 0 later in the
    # same process, never returns one of them as its own
    key = (arch, mnemonic, text) + files + (compute is not None,)
    with _RESOLVE_LOCK:
        blob = kept.get(key)
        if blob is not None:
            if isinstance(kept, OrderedDict):
                kept.move_to_end(key)
            return marshal.loads(blob)
    # the answer is read from the law parse the key names, and kept only if the catalogs and
    # identical.json are still the parses it names: a path that named another file, or none,
    # while the answer was worked out would otherwise leave that answer under this key.
    # libtiming reads the files by path itself, so its answer is kept only if the files it read are
    # the ones the key names, even where a path named another file and then this one again
    if compute:
        _SHADOW_TLS.resolve_read = None
        try:
            out = compute()
        except _Refused:
            # Python answers what libtiming refused, from the parse the key names, and that answer is kept under
            # this key too, so a repeat call is a hit and never asks libtiming again
            out = _resolve_uncached(arch, mnemonic, text, tables[0], root)
        else:
            if _SHADOW_TLS.resolve_read != _as_read(files):
                return out
    else:
        out = _resolve_uncached(arch, mnemonic, text, tables[0], root)
    again = _resolve_inputs(arch, mnemonic, path, root)
    if again is None or len(again[1]) != len(tables) or any(a is not b for a, b in zip(again[1], tables)):
        return out
    try:
        blob = marshal.dumps(out)
    except ValueError:                      # an answer marshal cannot write is not kept
        return out
    with _RESOLVE_LOCK:
        kept[key] = blob
        if isinstance(kept, OrderedDict):
            while len(kept) > _RESOLVE_MEMO_MAX:
                kept.popitem(last=False)
    return out


def resolve(arch: str, mnemonic: str, text: Optional[str] = None,
            path: "LawRef" = None, root: Optional[str] = None) -> dict:
    """Field objects for one form: the arch's own, plus its donor's where it has
    none for an unchanged instruction (``timing/identical.json``)."""
    return _dispatch(
        "resolve",
        lambda: _resolve_py(arch, mnemonic, text, path, root),
        lambda lib: _native_resolve(lib, arch, mnemonic, text, path, root),
        path,
        memo=lambda native: _resolve_py(arch, mnemonic, text, path, root, compute=native),
    )


def _resolve_inputs(arch: str, mnemonic: str, path: Optional[str],
                    root: Optional[str]) -> Optional[tuple]:
    """What resolve() reads for one form besides its text: ``(files, tables)``. ``files`` is part
    of a memo key: the path and file identity of the law, of the arch's catalog, of identical.json
    and, for a form the arch takes from a donor, of the donor's catalog. ``tables`` are those
    parses themselves, the law first. None when one of them is not the parse this module holds for
    its file's identity: a file that is not there (every shipped arch has all of them), a parse
    too fresh to hold, or a stand-in for law, catalog or identical. Nothing is kept then. A held
    parse is one object for as long as its path holds that file, and a path that held another file
    or none in between gets a new one (catalog), which is how resolve() sees a file that changed
    while it worked. The held parses are shared by every caller and none may edit them, as with
    _SHARED."""
    law_path = path or LAW_PATH
    base = root or os.path.dirname(HERE)
    paths = [law_path, os.path.join(base, "schemas", arch, "pipes.json"), identical_path(root)]
    try:
        tables = [law(path), catalog(arch, root), identical(root)]
        donor = identical_for(arch, mnemonic, tables[0], root)      # from the law parse just taken
        if donor is not None:
            paths.append(os.path.join(base, "schemas", donor["donor"], "pipes.json"))
            tables.append(catalog(donor["donor"], root))
    except Exception:                       # a missing or malformed file: the answer itself raises it
        return None
    with _LOCK:
        held = [_CACHE.get(paths[0]), _CAT.get(paths[1]), _IDN.get(paths[2])] + [
            _CAT.get(p) for p in paths[3:]]
    if any(h is None or h[1] is not t for h, t in zip(held, tables)):
        return None
    files = (law_path, held[0][0], tables[0].get("_sha")) + tuple(
        x for p, h in zip(paths[1:], held[1:]) for x in (p, h[0]))
    return files, tuple(tables)


def pair_floor(arch: str, producer: str, consumer: str, field: str,
               path: "LawRef" = None) -> Optional[dict]:
    """The law's exact-pair floor ``pair_floors["P>C:field"]`` with its NVIDIA
    ``contract``, or None (no fallback); read only by the unsafe_measured tier."""
    pf = ((law(path).get("archs") or {}).get(arch) or {}).get("pair_floors") or {}
    e = pf.get("%s>%s:%s" % (producer, consumer, field))
    if not isinstance(e, dict) or not isinstance(e.get("value"), int):
        return None
    return {"value": e["value"], "unit": "cy", "status": e.get("status"),
            "source": e.get("source"), "note": e.get("note"),
            "contract": e.get("nvidia_word") if isinstance(e.get("nvidia_word"), int) else None,
            "contract_source": e.get("nvidia_word_source")}


def _copies_an_assumed_pipe(own: dict, donor: dict) -> bool:
    """The arch's pipe copies a label its donor only assumes."""
    op, dp = own.get("pipe") or {}, donor.get("pipe") or {}
    if (own.get("rule") is not None or op.get("status") != "inherited"
            or any(isinstance(own.get(f), dict) and own[f].get("status") in MEASURED
                   for f in RATE_FIELDS)):
        return False
    shown = dp.get("status") == "assumed" and op.get("value") == dp.get("value")
    timing = (own.get("timing_holds") is True and donor.get("timing_holds") is False
              and own.get("timing_units") == donor.get("timing_units"))
    return shown or timing


def _resolve_own(arch: str, mnemonic: str, text: Optional[str] = None,
                 path: "LawRef" = None, root: Optional[str] = None,
                 assume_pipe: bool = False) -> dict:
    """Field objects for one form (``text`` settles DFMA's operand bubble and
    S2R's special register): pipe, units, mode, busy, cadence, slots, peak, the
    raw_* latencies, pred_data / pred_guard, release, read_release, far, fixed,
    rule, calibration. ``busy`` is how long the op holds each sub-pipe,
    ``cadence`` its back-to-back issue rate on one warp (cy/op/SMSP). ``pipe``
    is the law unit keying the class latency law; surfaces show ``pipe_label``."""
    E = (law(path)["archs"].get(arch)) or {}
    parts = mnemonic.split(".")
    root_ = parts[0]
    out: Dict[str, object] = {"calibration": E.get("calibration", "uncalibrated"),
                              "rule": None, "fixed": False}
    k, r = rule_for(E, mnemonic)
    cat = catalog(arch, root)
    cent = catalog_entry(cat, mnemonic)
    pm = E.get("pipe_map")
    if r is not None:
        pv = _prov(pm, r)
        units = list(r.get("units") or ())
        if root_ == "S2R" and text and any(s in text for s in r.get("adu_srs") or ()):
            units = ["adu"]
        cad = r.get("cadence")
        bub = _bubble(r, text)
        if bub:
            cad = r["bubble"]
        elif bub is None:
            cad = None                     # a c[] source: not timed
        scope = r.get("scope", "SMSP")
        mode = r.get("mode", "one")
        per = "cy/op/SM" if scope == "SM" else "cy/op/SMSP"
        eff = (cad / len(units) if mode == "one" and units else cad) if cad else None
        if isinstance(eff, float) and eff.is_integer():
            eff = int(eff)
        share = eff                        # the per-SM / per-SMSP share: the peak's
        wk, wc = _lookup_pol(r.get("warp_cadence") or {}, mnemonic) \
            if isinstance(r.get("warp_cadence"), dict) else (None, None)
        pc = pv
        wp = pv
        if isinstance(wc, dict):
            # a field object: a drawn interval (an op no cell timed) or a tie of scopes
            wc, wp = _num(wc, pv)
        if isinstance(wc, (int, float)) and wc > 0 and bub is not None:
            # a per-SM unit the lanes timed for one warp alone: the walk (one warp) holds it that long
            cad = eff = wc
            per = "cy/op (one warp)"
            pc = _policy_prov(wk, mnemonic, wp, "the one-warp interval was")
            if _sig_missing(wk, mnemonic) - {"64", "128"}:
                # an operation / data type the rate cells did not time (LDG.E.ENL2.256): no rate
                cad = eff = share = None
        pu = pv
        if r.get("units_status"):
            # where the view draws it, not a measured pipe (LDCU: no counter moves)
            pu = dict(pv, status=r["units_status"], note=r.get("units_note") or pv.get("note"))
        # a class rule measured with a few forms: unlisted forms take it as a bound
        mf = r.get("measured_forms")
        rf = r.get("rate_forms") if r.get("rate_forms") is not None else mf
        for key_, forms_ in (("measured_forms", mf), ("rate_forms", rf)):
            cap_, hit_ = _forms_cap(forms_, root_, parts[1:])
            if cap_ is None:
                continue
            what_ = "pipe" if key_ == "measured_forms" else "rate"
            if hit_ is None:
                note_ = ("the %s rule (%s) was measured with %s: its %s is drawn for this form"
                         % (r.get("class"), " / ".join(r.get("forms") or ()), " / ".join(forms_), what_))
            else:
                note_ = ("the %s rule's %s for %s rests on %s evidence (%s)"
                         % (r.get("class"), what_, hit_, cap_, r.get("forms_note") or "rule note"))
            if key_ == "measured_forms":
                pu, pv = _capped(pu, cap_, note_), _capped(pv, cap_, note_)
            else:
                pc = _capped(pc, cap_, note_)
        ownr_ = OWN_EXACT_RATE_FORMS.get(arch, {}).get(r.get("class"))
        if ownr_ is not None and mnemonic not in ownr_:
            # a spelling the census did not time: the rate fills or raises only
            pc = _capped(pc, "inferred", "the %s rule's rate is measured on %s, not on %s" % (
                r.get("class"), " / ".join(sorted(ownr_)), mnemonic))
        out.update(rule=r.get("class"), rule_index=k,
                   units=field(units, "units", pu),
                   pipe=field(units[0] if units else None, "unit", pu),
                   mode=field(mode, "mode", pu),
                   busy=field(cad if cad else None, per, pc),
                   cadence=field(eff, per, pc),
                   slots=field(r.get("slots", 1), "slots", pv),
                   subpipe=r.get("subpipe"), steered_class_b=bool(r.get("steered_class_b")),
                   holds_unit=r.get("holds", True))
        if share:
            dp = dict(pc, status="inferred", **{
                "from": ["cadence"],
                "rule": "peak = 4 SMSPs x one op per cadence (1 / cadence for a per-SM unit); "
                        "the aggregate across SMSPs is not itself measured"})
            out["peak"] = field(round((1.0 if scope == "SM" else 4.0) / share, 4), "inst/SM/cy", dp)
        if isinstance(r.get("steer"), dict) and mode == "one" and len(units) > 1:
            # steering: the first free sub-pipe in this order, else the soonest free
            sv, sp = _num(r["steer"], pv)
            mf_ = r["steer"].get("measured_forms")
            if isinstance(mf_, list) and root_ not in mf_ and sp.get("status") in MEASURED:
                # a form of the rule no steering cell timed: the class's order, drawn for it
                sp = dict(sp, status="inferred", **{
                    "from": ["steer"], "rule": "the %s rule's order, measured with %s" % (
                        r.get("class"), " / ".join(mf_))})
            out["steer"] = field(list(sv) if isinstance(sv, list) else sv, "units", sp)
        se = _lookup(r.get("stall_extra") or {}, mnemonic) if isinstance(r.get("stall_extra"), dict) else None
        if se is not None:
            # the row holds the next one until its stall + this (e2e lane: IMAD.WIDE + 2)
            sv, sp = _num(se, pv)
            out["stall_extra"] = field(sv, "cy", sp)
    elif cent is not None:
        pp = _catalog_prov(cent, arch, "pipe")
        kp = _catalog_prov(cent, arch, "peak")
        u = _PIPE_UNIT.get(cent.get("pipe") or "")
        if pp["status"] == "unknown" and cent.get("pipe") and \
                str(cent.get("status") or "").startswith("measured"):
            pp["status"] = "unknown"
        cprov = cent.get("pipe_provenance") if isinstance(cent.get("pipe_provenance"), dict) else {}
        timing = None
        if u in NO_PIPE_UNITS and "scheduling_pipe" in cent:
            # timing stays the pre-control label's (step 13's scheduling_pipe)
            tu = _PIPE_UNIT.get(cent.get("scheduling_pipe") or "")
            tst = pp["status"]
            t_assumed = bool(tu) and (tst == "unknown" or assume_pipe)
            t_shown = tu if (tst in ("measured", "inherited", "inferred") or t_assumed) else None
            timing = {"units": [t_shown] if t_shown else [],
                      "holds": not t_assumed,
                      "class_unit": None if t_assumed else t_shown}
        if u in NO_PIPE_UNITS and cprov.get("basis") in ("no-issue", "inherited"):
            # NCU attributed no pipe, here (measured) or on the source arch (inherited)
            pp["status"] = "measured" if cprov["basis"] == "no-issue" else "inherited"
            pp["note"] = cprov.get("text") or pp["note"]
        # assume_pipe on a pipe_control entry assumes its timing label (above), not "no pipe"
        assumed = bool(u) and (pp["status"] == "unknown" or (assume_pipe and u not in NO_PIPE_UNITS))
        if assumed:
            # an unverified catalog pipe: drawn as assumed, and nothing rests on it
            pp["status"] = "assumed"
            pp["note"] = (f"the pipe catalog's assignment (status {cent.get('status')}, pipe_evidence "
                          f"{cent.get('pipe_evidence')}): not verified on this arch"
                          + (", nor where it was copied from" if assume_pipe else ""))
        peak = cent.get("peak_inst_per_sm_cy")
        cad = None
        if not assumed and kp["status"] in ("measured", "inferred") and u and \
                u not in NO_PIPE_UNITS and isinstance(peak, (int, float)) and peak > 0:
            cad = max(1, int(round((1.0 if u == "fp64" else 4.0) / peak)))
        per = "cy/op/SM" if u == "fp64" else "cy/op/SMSP"
        if isinstance(cent.get("pipe_provenance"), dict):
            pp["pipe_provenance"] = dict(cent["pipe_provenance"])
        # drawn with its status; a rate only where the catalog measured it
        shown = u if pp["status"] in ("measured", "inherited", "inferred", "assumed") else None
        out.update(units=field([shown] if shown else None, "units", pp),
                   pipe=field(shown, "unit", pp),
                   mode=field("one" if shown else None, "mode", pp),
                   busy=field(cad, per, kp), cadence=field(cad, per, kp),
                   slots=field(1 if shown else None, "slots", pp))
        if assumed or u in NO_PIPE_UNITS:
            out["holds_unit"] = False
        if timing is not None:
            out["timing_units"] = timing["units"]
            out["timing_holds"] = timing["holds"]
            out["_class_unit"] = timing["class_unit"]
        out["peak"] = field(peak if cad else None, "inst/SM/cy", kp)
    else:
        out.update(units=dict(UNKNOWN), pipe=dict(UNKNOWN), mode=dict(UNKNOWN),
                   busy=dict(UNKNOWN), cadence=dict(UNKNOWN), slots=dict(UNKNOWN))
    if "peak" not in out:
        out["peak"] = dict(UNKNOWN)
    # the shown name; `pipe` is the unit the class latency law keys on
    out["pipe_label"] = pl_ = pipe_label_field(cent, arch)
    lu_ = (out.get("units") or {}).get("value") or [] if r is not None else []
    if lu_ and pl_.get("value") is not None:
        # a rule naming no unit has nothing to disagree with
        fam_ = {_unit_family(u) for u in lu_}
        pl_["law_agrees"] = (_unit_family(pl_.get("pipe")) in fam_
                             or _unit_family(pl_.get("port")) in fam_)
        lp_ = out.get("pipe") or {}
        if not pl_["law_agrees"] and lp_.get("status") in ("CONFIRMED", "measured") \
                and lp_.get("value") and pl_.get("status") != "measured":
            pl_["law_overrides"] = True
            pl_["shown"] = lp_["value"]

    # latencies: per-op law, MMA, fixed-pipe forwarding, uniform datapath, XU;
    # a per-op entry without a value stops the fall-through
    units_law = E.get("units") or {}
    # an assumed pipe (the catalog's unverified label) picks no class latency law
    unit0 = (out["pipe"] or {}).get("value") if isinstance(out.get("pipe"), dict) and \
        out["pipe"].get("status") != "assumed" else None
    if "_class_unit" in out:
        # a pipe_control entry: the class law of its pre-control label (scheduling_pipe)
        unit0 = out.pop("_class_unit")
    fo, rel = E.get("fixed_overrides") or {}, E.get("release") or {}
    ov = _lookup(fo.get("values") or {}, mnemonic)
    if isinstance(ov, dict) and ov.get("dest") and _dest_kind(text) != ov["dest"]:
        # an override for one destination kind (VOTEU's UR result, not its UP one)
        ov = None
    vk, v = _lookup_pol(rel.get("values") or {}, mnemonic)
    rk, rr = _lookup_pol(rel.get("read_values") or {}, mnemonic)
    empty = {}
    CP: Dict[str, Optional[tuple]] = {}      # the law item each spacing came from (its contract)
    F = {"raw_same": (None, empty), "raw_cross": (None, empty), "raw_far": (None, empty),
         "raw_d0": (None, empty), "raw_d1": (None, empty), "raw_acc": (None, empty),
         "pred_data": (None, empty), "pred_guard": (None, empty),
         "release": (None, empty), "read_release": (None, empty)}

    def known(note):
        return None, {"status": "unknown", "known": True, "note": note}
    out["far"] = None
    cls_keys: List[str] = []           # values a unit's class law gave (not this form's own)
    if ov is not None:
        p0 = _prov(fo)
        F["raw_same"], F["raw_cross"] = _num(ov.get("lat"), p0), _num(ov.get("latx"), p0)
        ok_ = _lookup_kv(fo.get("values") or {}, mnemonic)[0]
        CP.update(raw_same=("fixed_overrides", "values", ok_, "lat"),
                  raw_cross=("fixed_overrides", "values", ok_, "latx"),
                  raw_far=("fixed_overrides", "values", ok_, "latf"))
        if ov.get("latf") is not None:
            # a UR result (R2UR, UMOV): its far consumers are the uniform datapath's
            F["raw_far"] = _num(ov["latf"], p0)
            un_ = units_law.get("uniform") or {}
            out["far"] = {"when": "variable", "measured": list(un_.get("far_consumers") or ()),
                          "producers": list(un_.get("far_producers") or ())}
        out["fixed"] = True
    elif v is not None or rr is not None:
        p0 = _prov(rel)
        for name_, k_, x0 in (("release", vk, v), ("read_release", rk, rr)):
            if x0 is None:
                continue
            miss = _sig_missing(k_, mnemonic)
            if miss - {"64", "128"}:
                # an operation or type the cell did not time: nothing stands in
                F[name_] = known("not timed: %s was, not with %s" % (k_, ".".join(sorted(miss))))
                continue
            x_, p_ = _num(x0, p0)
            # a wider form of a timed key: its value, inferred
            F[name_] = (x_, _policy_prov(k_, mnemonic, p_, "the " + name_.replace("_", " ") + " was"))
        br_ = (units_law.get("fp64") or {}).get("bubble_release")
        if isinstance(br_, dict) and root_ in (br_.get("value") or {}) and F["release"][0] is not None:
            # a non-register source frees the write barrier earlier (DFMA 55 -> 49)
            bv_, bst_, bnote_ = _fp64_bubble(br_, root_, text)
            if bv_ is not None:
                v_, p_ = _num(br_, _prov(units_law["fp64"]))
                F["release"] = (bv_, dict(p_, status=_weaker_status(F["release"][1].get("status"),
                                                                     p_.get("status"))))
            if bst_ is not None:
                F["release"] = (F["release"][0], dict(F["release"][1], status=_weaker_status(
                    F["release"][1].get("status"), bst_), note=bnote_))
            if (bv_ is not None or bst_ is not None) and F["read_release"][0] is not None:
                # the read release was timed with register sources only: an upper bound here
                F["read_release"] = (F["read_release"][0], dict(F["read_release"][1], status=_weaker_status(
                    F["read_release"][1].get("status"), "inferred"), note=(
                    "%s's read release was timed with register sources; with this source list it is "
                    "not timed: the register form's value, an upper bound" % root_)))
    elif root_ in MMA_ROOTS and units_law.get("tensor") and not any(
            _form_match(f, root_, parts[1:]) for f in units_law["tensor"].get("measured_forms") or [root_]):
        F["raw_d0"] = F["raw_d1"] = F["raw_same"] = F["raw_cross"] = known(
            "this MMA form's result timing is not measured (units.tensor.measured_forms)")
    elif root_ in MMA_ROOTS and units_law.get("tensor"):
        t = units_law["tensor"]
        p0 = _prov(t)
        # the result lands by row-half, not by forwarding domain
        tu = ("units", "tensor")
        if mma_d_type(mnemonic) == "F16" and t.get("f16_d"):
            F["raw_d0"] = F["raw_d1"] = _num(t["f16_d"], p0)
            CP.update(raw_d0=tu + ("f16_d",), raw_d1=tu + ("f16_d",))
            if t.get("acc_f16") is not None:
                F["raw_acc"] = _num(t["acc_f16"], p0)
                CP["raw_acc"] = tu + ("acc_f16",)
        elif root_ == "IMMA":
            F["raw_d0"], F["raw_d1"] = _num(t.get("imma_lo"), p0), _num(t.get("imma_hi"), p0)
            CP.update(raw_d0=tu + ("imma_lo",), raw_d1=tu + ("imma_hi",))
            if t.get("acc") is not None:
                F["raw_acc"] = _num(t["acc"], p0)          # S32 accumulate chains interlock too
                CP["raw_acc"] = tu + ("acc",)
        else:
            F["raw_d0"], F["raw_d1"] = _num(t.get("d_lo"), p0), _num(t.get("d_hi"), p0)
            CP.update(raw_d0=tu + ("d_lo",), raw_d1=tu + ("d_hi",))
            if t.get("acc") is not None:
                F["raw_acc"] = _num(t["acc"], p0)
                CP["raw_acc"] = tu + ("acc",)
        # the form's tensor row caps d_lo / d_hi; acc keeps the weaker of the row's and acc's
        rows = (t.get("forms") or {}).get("value") if isinstance(t.get("forms"), dict) else None
        rows = rows if isinstance(rows, dict) else {}
        # exact spelling only: a dense row must not answer a sparse one
        row = rows.get(mnemonic)
        if isinstance(row, dict) and row.get("status"):
            rst = row["status"]
            for name_, k_ in (("raw_d0", "d_lo"), ("raw_d1", "d_hi")):
                v_, p_ = F[name_]
                if isinstance(row.get(k_), (int, float)):
                    v_ = row[k_]
                    CP[name_] = ("units", "tensor", "forms", "value", mnemonic, k_)
                if v_ is not None:          # a cap, never a raise (the rows are not noise-gated)
                    F[name_] = (v_, dict(p_, status=_weaker_status(rst, p_.get("status")) or rst))
            if isinstance(row.get("acc"), (int, float)):
                CP["raw_acc"] = ("units", "tensor", "forms", "value", mnemonic, "acc")
                a_st = (F["raw_acc"][1] or {}).get("status") if F["raw_acc"][0] is not None else None
                F["raw_acc"] = (row["acc"], dict(F["raw_acc"][1] or p0,
                                                 status=_weaker_status(rst, a_st) if a_st else rst))
        F["raw_same"] = F["raw_cross"] = known("a warp MMA: its result lands by row-half, raw_d0 / raw_d1")
        out["fixed"] = F["raw_d0"][0] is not None
    elif unit0 in FIXED_UNITS and unit0 != "uniform" and E.get("forward"):
        f = E["forward"]
        p0 = _prov(f)
        F["raw_same"], F["raw_cross"] = _num(f.get("same"), p0), _num(f.get("cross"), p0)
        CP.update(raw_same=("forward", "same"), raw_cross=("forward", "cross"))
        if f.get("to_xu") is not None:
            F["raw_far"] = _num(f["to_xu"], p0)
            CP["raw_far"] = ("forward", "to_xu")
            out["far"] = {"when": "xu", "measured": list(f.get("xu_consumers") or ()),
                          "producers": list(f.get("xu_producers") or ())}
        cls_keys += ["raw_same", "raw_cross", "raw_far", "pred_data", "pred_guard"]
        if root_ in PRED_ROOTS:
            # a predicate result: read as a guard or as data, not forwarded
            pr = E.get("predicate") or {}
            pp = _prov(pr)
            wide = bool(_WIDE & set(parts[1:]))
            F["pred_data"] = _num(pr.get("data64" if wide else "data"), pp)
            F["pred_guard"] = _num(pr.get("guard64" if wide else "guard"), pp)
            CP.update(pred_data=("predicate", "data64" if wide else "data"),
                      pred_guard=("predicate", "guard64" if wide else "guard"))
            ps_ = producer_status(pr, root_, parts[1:])
            if ps_ is not None:
                # not a measured producer: a bound; a producer measured in one round only: measured
                F["pred_data"] = (F["pred_data"][0], dict(F["pred_data"][1], status=ps_))
                F["pred_guard"] = (F["pred_guard"][0], dict(F["pred_guard"][1], status=ps_))
            if pr.get("_pairs_note") and F["pred_data"][0] is not None:
                F["pred_data"] = (F["pred_data"][0], dict(F["pred_data"][1], note=pr["_pairs_note"]))
            F["raw_same"] = F["raw_cross"] = known("a predicate result: pred_data / pred_guard")
            F["raw_far"], out["far"] = (None, empty), None
        out["fixed"] = True
    elif unit0 == "uniform" and (units_law.get("uniform") or {}).get("_prov", {}).get("status") not in (None, "unknown"):
        un = units_law["uniform"]
        p0 = _prov(un)
        F["raw_same"], F["raw_cross"] = _num(un.get("to_uniform"), p0), _num(un.get("to_vector"), p0)
        CP.update(raw_same=("units", "uniform", "to_uniform"), raw_cross=("units", "uniform", "to_vector"))
        if un.get("to_far") is not None:
            F["raw_far"] = _num(un["to_far"], p0)
            CP["raw_far"] = ("units", "uniform", "to_far")
            out["far"] = {"when": "variable", "measured": list(un.get("far_consumers") or ()),
                          "producers": list(un.get("far_producers") or ())}
        rp = un.get("raw_producers") or {}
        for name_, q_ in (("raw_same", "to_uniform"), ("raw_cross", "to_vector"), ("raw_far", "to_far")):
            prods = rp.get(q_)
            cap_, hit_ = _forms_cap(prods, root_, parts[1:])
            if cap_ is None or F[name_][0] is None:
                continue
            # uniform RAW measured with other producers: a bound unless listed
            F[name_] = (F[name_][0], _capped(F[name_][1], cap_, (
                "%s was measured with %s producers" % (q_, " / ".join(prods))) if hit_ is None else (
                "%s after %s: %s (%s)" % (q_, hit_, cap_, rp.get("_note") or "its own rounds"))))
        cls_keys += ["raw_same", "raw_cross", "raw_far"]
        if root_ in UPRED_ROOTS:
            F["raw_same"] = F["raw_cross"] = F["pred_data"] = F["pred_guard"] = known(
                "a uniform-predicate result: not measured")
            F["raw_far"], out["far"] = (None, empty), None
            if isinstance(E.get("upredicate"), dict) and root_ != "VOTEU":
                # VOTEU writes a UR or a UP: the text says which
                q = upred_result(arch, mnemonic, path)
                for k_, name_ in (("data", "pred_data"), ("guard", "pred_guard")):
                    if q[k_].get("value") is not None:
                        F[name_] = (q[k_]["value"], {x: y for x, y in q[k_].items()
                                                     if x not in ("value", "unit", "contract", "contract_source")})
                        CP[name_] = ("upredicate", k_)
        out["fixed"] = True
    elif unit0 == "xu" and (units_law.get("xu") or {}).get("release") \
            and (r or {}).get("unit_release", True):
        xu = units_law["xu"]
        p0 = _prov(xu)
        F["release"], F["read_release"] = _num(xu.get("release"), p0), _num(xu.get("read_release"), p0)
        cls_keys += ["release", "read_release"]
        us = xu.get("ur_source")
        if isinstance(us, dict) and text and UR_SRC.search(text.split(";")[0]) and any(
                _form_match(f, root_, parts[1:]) for f in us.get("forms") or ()):
            # a UR source: no register collect, both barriers 2 cycles earlier (measured forms only)
            v_, p_ = _num(us, p0)
            F["release"] = ((v_ or {}).get("release"), p_)
            F["read_release"] = ((v_ or {}).get("read_release"), p_)
    if cls_keys:
        # a class law holds only as well as the unit does: capped at the pipe's status
        pp_ = out.get("pipe") if isinstance(out.get("pipe"), dict) else {}
        pst = pp_.get("status")
        cap = pst if pst in ("CONFIRMED", "measured") else "inferred"
        why_ = ("the %s unit here is %s (%s): the unit's class value is drawn for this form"
                % (unit0, pst or "unknown", "the pipe catalog" if r is None else "its pipe-map rule"))
        rb_ = (r or {}).get("raw_bound_forms")
        if rb_ and any(_form_match(f, root_, parts[1:]) for f in rb_):
            # a form the class ruling does not cover (a two-register result): a bound
            cap, why_ = "inferred", (r.get("raw_bound_note") or "the class value is a bound for this form")
        for k_ in dict.fromkeys(cls_keys):
            val_, pv_ = F[k_]
            if val_ is not None and _ST_RANK.get(pv_.get("status"), 0) > _ST_RANK.get(cap, 0):
                F[k_] = (val_, dict(pv_, status=cap, note=why_))
    far = out.get("far")
    if far and far.get("producers") and F["raw_far"][0] is not None and not any(
            _form_match(f, root_, parts[1:]) for f in far["producers"]):
        # the far value was measured with other producers: a bound here
        F["raw_far"] = (F["raw_far"][0], dict(F["raw_far"][1], status="inferred",
                                              note="measured with " + " / ".join(far["producers"]) + " producers"))
    if out["fixed"]:
        # a fixed op that sets a scoreboard: when it frees it
        fv = _lookup(rel.get("fixed_values") or {}, mnemonic)
        if fv is not None:
            F["bar_release"] = _num(fv, dict(_prov(rel), note=rel.get("_fixed_note")))
    own_ = OWN_EXACT_FORMS.get(arch)
    if own_ is not None and mnemonic not in own_:
        # a spelling this arch did not time itself: its measured draw fills or raises only
        for k_ in _OWN_EXACT_FIELDS:
            val_, pv_ = F[k_]
            if val_ is not None and pv_.get("status") in MEASURED:
                F[k_] = (val_, dict(pv_, status="inferred", note=(
                    "drawn from a measured spelling; %s itself is not timed on %s (OWN_EXACT_FORMS)"
                    % (mnemonic, arch))))
    for key, (val, pv) in F.items():
        out[key] = field(val, "cy", pv)
        if key in _SPACINGS and CP.get(key) is not None and val is not None:
            # NVIDIA's contract beside the observed value: the law item this spacing came from
            out[key].update(contract_fields(E, CP[key]))
    out.setdefault("bar_release", dict(UNKNOWN, unit="cy"))
    # guard-off setters free their barriers early; the walk uses this only for a known-off guard
    uv_ = (out.get("units") or {}).get("value") if isinstance(out.get("units"), dict) else None
    for key, (val, pv) in zip(("off_release", "off_read_release"), _guard_off(E, mnemonic, uv_, text)):
        out[key] = field(val, "cy", pv)
    return out


IDENTICAL_SCHEMA = "sass-isa/timing-identical@1"
_IDN: Dict[str, Tuple[tuple, dict]] = {}
#: resolve()'s unit and rate fields, decided together
RATE_FIELDS = ("units", "pipe", "mode", "busy", "cadence", "slots", "peak", "stall_extra", "steer")
#: what travels with them (the pipe-map rule's walk semantics)
RATE_META = ("rule", "rule_index", "subpipe", "steered_class_b", "holds_unit",
             # a pipe_control entry's walk: the pre-control label's units (step 13)
             "timing_units", "timing_holds")
#: resolve()'s latency fields, decided one by one
LATENCY_FIELDS = ("raw_same", "raw_cross", "raw_far", "raw_d0", "raw_d1", "raw_acc",
                  "pred_data", "pred_guard", "release", "read_release", "bar_release")
MEASURED = frozenset({"CONFIRMED", "measured"})
#: Per arch, the exact spellings whose RAW latency its own silicon timed;
#: other spellings read at most "inferred" there and may only fill or
#: raise.
_E0558_FORMS = frozenset(("FADD", "FFMA", "FMUL", "HFMA2", "IADD3", "IMAD", "LEA",
                          "LOP3.LUT", "MOV", "SHF.R.U32.HI"))
OWN_EXACT_FORMS = {"sm_90a": _E0558_FORMS | frozenset(("DADD", "DMUL", "DFMA")),
                   "sm_89": _E0558_FORMS}
#: Per arch and pipe-map rule, the spellings whose rate its own census timed
#: (sm_90a fp64); other spellings read the rate at most "inferred".
OWN_EXACT_RATE_FORMS = {"sm_90a": {"fp64": frozenset(
    [r + m for r in ("DADD", "DMUL", "DFMA") for m in ("", ".RM", ".RP", ".RZ")]
    + ["DSETP.MIN.AND"])}}
_OWN_EXACT_FIELDS = ("raw_same", "raw_cross", "raw_far", "raw_d0", "raw_d1", "raw_acc",
                     "pred_data", "pred_guard")
#: strongest first; an adopted value never outranks what the donor said of it
_ADOPT_RANK = {"CONFIRMED": 6, "measured": 5, "inferred": 4, "inherited": 3, "assumed": 2, "nvidia": 1}


def identical_path(root: Optional[str] = None) -> str:
    return os.path.join(root or os.path.dirname(HERE), "timing", "identical.json")


def identical(root: Optional[str] = None) -> dict:
    """``timing/identical.json`` as {arch: {donor, provenance, unchanged}} ({} without it). Shared
    by every caller like catalog()'s parse, so copy before you edit."""
    path = identical_path(root)
    try:
        ident = _identity(path)
    except OSError:
        with _LOCK:
            _IDN.pop(path, None)        # as catalog()
        return {}
    with _LOCK:
        hit = _IDN.get(path)
        if hit and hit[0] == ident:
            return hit[1]
    with open(path) as f:
        raw = json.load(f)
        named = _still_names(path, ident, f)
    if raw.get("schema") != IDENTICAL_SCHEMA:
        raise LawError(f"{path}: schema {raw.get('schema')!r}, not {IDENTICAL_SCHEMA}")
    out = {a: {"donor": e["donor"], "provenance": e["provenance"],
               "unchanged": frozenset(e.get("unchanged") or ()),
               # a changed mnemonic's forms both schemas encode alike (sorted modifier tokens)
               "shared_forms": {k: frozenset(v) for k, v in (e.get("shared_forms") or {}).items()},
               # units whose silicon differs between the two: nothing crosses on them
               "diverged": frozenset((e.get("diverged_units") or {}).get("units") or ())}
           for a, e in (raw.get("archs") or {}).items()}
    with _LOCK:
        if named:
            _IDN[path] = (ident, out)
        else:
            _IDN.pop(path, None)        # as catalog()
    return out


def identical_inputs(arch: str, root: Optional[str] = None) -> tuple:
    """Files beyond the law and catalog that ``arch``'s answers read, with identities (for cache keys)."""
    p = identical_path(root)
    try:
        out = [(p,) + _identity(p)]
    except OSError:
        return ()
    try:
        e = identical(root).get(arch)
    except Exception as x:              # a malformed set: keyed by its identity and the reason
        return tuple(out) + (("unreadable", repr(x)),)
    if e and e.get("donor") and e["donor"] != arch:
        c = os.path.join(root or os.path.dirname(HERE), "schemas", e["donor"], "pipes.json")
        try:
            out.append((c,) + _identity(c))
        except OSError:
            out.append((c, None))
    return tuple(out)


def identical_for(arch: str, mnemonic: str, path: "LawRef" = None,
                  root: Optional[str] = None) -> Optional[dict]:
    """{donor, provenance, unchanged, ...} when ``mnemonic`` is unchanged against
    its donor (root or ``shared_forms``) and the law holds the donor; else None."""
    e = identical(root).get(arch)
    if not e or e["donor"] == arch:
        return None
    rt, *mods = mnemonic.split(".")
    if rt not in e["unchanged"]:
        if ".".join(sorted(mods)) not in e.get("shared_forms", {}).get(rt, ()):
            return None
        e = dict(e, provenance="identical to %s, form unchanged" % e["donor"])
    return e if e["donor"] in law(path)["archs"] else None


def _diverged(own: dict, donor: dict, idn: dict) -> bool:
    """Either side is on a unit whose silicon differs (identical.json diverged_units)."""
    div = idn.get("diverged") or frozenset()
    if not div:
        return False
    for x in (own, donor):
        p = (x.get("pipe") or {}).get("value") if isinstance(x.get("pipe"), dict) else None
        u = (x.get("units") or {}).get("value") if isinstance(x.get("units"), dict) else None
        if p in div or (isinstance(u, (list, tuple)) and div & set(u)):
            return True
    return False


def _has(f) -> bool:
    """A field that states a value (a value under status unknown states none)."""
    return isinstance(f, dict) and f.get("value") is not None and f.get("status") != "unknown"


def _donor_own(f) -> bool:
    """A donor field on its own word (an inherited one must not come back stronger)."""
    return _has(f) and f.get("status") != "inherited"


def _adopt(d: dict, idn: dict) -> dict:
    """Donor field ``d`` as the arch's: inherited status, identical provenance, no contract."""
    st = d.get("status")
    out = {k: v for k, v in d.items() if k not in ("contract", "contract_source", "known")}
    out["status"] = "inherited" if st in ("CONFIRMED", "measured", "inferred", "inherited") else st
    out["from"] = [idn["donor"]]
    out["rule"] = idn["provenance"]
    out["note"] = (f"{idn['provenance']}: {idn['donor']}'s value ({st} there)"
                   + (f". {d['note']}" if d.get("note") else ""))
    pp = d.get("pipe_provenance")
    if isinstance(pp, dict):
        out["pipe_provenance"] = dict(pp, basis="identical", from_arch=idn["donor"], assumed=True,
                                      text=f"{idn['provenance']}; there: {pp.get('text')}")
    return out


def _same_model(merged: dict, own: dict, donor: dict) -> bool:
    """Donor latencies apply only on the same unit and latency model (``fixed``)."""
    return ((merged.get("pipe") or {}).get("value") == (donor.get("pipe") or {}).get("value")
            and bool(own.get("fixed")) == bool(donor.get("fixed")))


def _take_latencies(out: dict, own: dict, donor: dict, idn: dict, names: Sequence[str]) -> List[str]:
    """Fill latency fields ``names`` from the donor where the arch has no
    measurement; returns the fields taken."""
    taken = []
    for f in names:
        o, d = own.get(f), donor.get(f)
        if not _donor_own(d):
            continue
        if _has(o):
            if (o.get("status") not in MEASURED and o["value"] == d["value"]
                    and _ADOPT_RANK.get(_adopt(d, idn)["status"], 0) > _ADOPT_RANK.get(o.get("status"), 0)):
                out[f] = _adopt(d, idn)
                taken.append(f)
            continue
        out[f] = _adopt(d, idn)
        taken.append(f)
    return taken


def _merge_identical(own: dict, donor: dict, idn: dict) -> dict:
    """An unchanged instruction's fields: the arch's own, the donor's where it
    has no measurement. Unit and rate decide together (the arch's own when its
    pipe map names the op or one is measured here); latencies one by
    one, only on the same unit and model."""
    out = dict(own)
    taken: List[str] = []
    if _diverged(own, donor, idn):
        # another chip on this unit (fp64, xu): the arch's own word, nothing from the donor
        out["identical"] = {"arch": idn["donor"], "provenance": idn["provenance"], "fields": [],
                            "diverged": True}
        return out
    governs = any(isinstance(own.get(f), dict) and own[f].get("status") in MEASURED
                  for f in RATE_FIELDS) or (own.get("rule") is not None and _has(own.get("pipe")))
    if not governs and _donor_own(donor.get("pipe")):
        opipe, dpipe = (own.get("pipe") or {}).get("value"), donor["pipe"]["value"]
        whole = _has(own.get("pipe")) and opipe != dpipe
        for f in RATE_FIELDS:
            d = donor.get(f)
            if _donor_own(d):
                out[f] = _adopt(d, idn)
                taken.append(f)
            elif whole or f not in own:
                if d is None:
                    out.pop(f, None)
                else:
                    out[f] = dict(d)
        for k in RATE_META:
            if k in donor:
                out[k] = donor[k]
            else:
                out.pop(k, None)
        # rule_index counts in the DONOR's pipe_map.rules, not this arch's
        if out.get("rule_index") is not None:
            out["rule_arch"] = idn["donor"]
    elif governs and own.get("rule") is None and _has(own.get("pipe")) and _donor_own(donor.get("pipe")) \
            and own["pipe"]["value"] == donor["pipe"]["value"] \
            and (own.get("units") or {}).get("value") == (donor.get("units") or {}).get("value"):
        # the donor's measured rate fills an unknown (sm_103a VIADDMNMX.U32 takes B200's 2)
        for f in ("busy", "cadence", "peak"):
            d = donor.get(f)
            if not _has(own.get(f)) and _donor_own(d) and d.get("status") in MEASURED:
                out[f] = _adopt(d, idn)
                taken.append(f)
    if _same_model(out, own, donor):
        # raw_far is the route into an XU reader, so it runs on the XU even for an ALU producer:
        # where the XU's silicon differs (diverged_units), it never crosses
        names = [f for f in LATENCY_FIELDS
                 if not (f == "raw_far" and "xu" in (idn.get("diverged") or ()))]
        taken += _take_latencies(out, own, donor, idn, names)
    if "raw_far" in taken and not out.get("far"):
        out["far"] = donor.get("far")
    # no verdict of its own: the donor's measured label, so both arches show one name
    opl, dpl = own.get("pipe_label") or {}, donor.get("pipe_label") or {}
    if opl.get("status") in ("inherited", "assumed") and dpl.get("status") == "measured" \
            and dpl.get("shown") != opl.get("shown"):
        pl = _adopt(dpl, idn)
        pl["unit"], pl["shown"] = dpl.get("unit"), dpl.get("shown")
        if "law_agrees" in opl:
            pl["law_agrees"] = opl["law_agrees"]
        pl.pop("law_overrides", None)
        out["pipe_label"] = pl
        taken.append("pipe_label")
    out["identical"] = {"arch": idn["donor"], "provenance": idn["provenance"], "fields": taken}
    return out


#: resolve()'s fields that are a fixed-latency dependency spacing (the ones with a contract)
_SPACINGS = frozenset({"raw_same", "raw_cross", "raw_far", "raw_d0", "raw_d1", "raw_acc",
                       "pred_data", "pred_guard"})


def _pred_result_py(arch: str, mnemonic: str, path: "LawRef" = None) -> dict:
    """{pred_data, pred_guard} for a fixed op's predicate result; 64-bit forms
    after a 64-bit producer."""
    out = _pred_result_own(arch, mnemonic, path)
    idn = identical_for(arch, mnemonic, path)
    if idn is None:
        return out
    own, donor = resolve(arch, mnemonic, path=path), _resolve_own(idn["donor"], mnemonic, path=path)
    if _same_model(own, own, donor) and not _diverged(own, donor, idn):
        _take_latencies(out, dict(out), _pred_result_own(idn["donor"], mnemonic, path), idn,
                        ("pred_data", "pred_guard"))
    return out


def pred_result(arch: str, mnemonic: str, path: "LawRef" = None) -> dict:
    """{pred_data, pred_guard} for a fixed op's predicate result; 64-bit forms
    after a 64-bit producer."""
    return _dispatch(
        "pred_result",
        lambda: _pred_result_py(arch, mnemonic, path),
        lambda lib: _native_pred_result(lib, arch, mnemonic, path),
        path,
    )


def _pred_result_own(arch: str, mnemonic: str, path: "LawRef" = None) -> dict:
    E = (law(path)["archs"].get(arch)) or {}
    pr = E.get("predicate") or {}
    pp = _prov(pr)
    wide = bool(_WIDE & set(mnemonic.split(".")[1:]))
    out = {}
    parts = mnemonic.split(".")
    ps_ = producer_status(pr, parts[0], parts[1:])
    # the predicate law is a class law: capped at the form's pipe status, as in resolve()
    pst = (resolve(arch, mnemonic, path=path).get("pipe") or {}).get("status")
    cap = pst if pst in ("CONFIRMED", "measured") else "inferred"
    for key, name in (("data", "pred_data"), ("guard", "pred_guard")):
        v, p = _num(pr.get(key + ("64" if wide else "")), pp)
        if key == "data" and pr.get("_pairs_note") and v is not None:
            p = dict(p, note=pr["_pairs_note"])
        if ps_ is not None and v is not None:
            p = dict(p, status=ps_)
        if v is not None:
            p = _capped(p, cap, "the form's pipe here is %s: the predicate law's value is drawn for it"
                        % (pst or "unknown"))
        out[name] = field(v, "cy", p)
        out[name].update(contract_fields(E, ("predicate", key + ("64" if wide else ""))))
    return out


def producer_pairs(pr: dict, mnemonic: str) -> Tuple[dict, dict]:
    """``predicate.data_producer_pairs`` for one producer: ({consumer form: value}, {consumer form:
    its table key}). A key names its producer by root (every form of it) or by the exact spelling a
    record timed (that spelling alone). For the same consumer form a spelling's entry wins over its
    root's; the reader then picks the consumer form that best matches, whichever key named it."""
    root = mnemonic.split(".")[0]
    vals: dict = {}
    keys: dict = {}
    for k, y in (pr.get("data_producer_pairs") or {}).items():
        kp, _sep, kc = k.partition("|")
        if kp == mnemonic or (kp == root and keys.get(kc, "").partition("|")[0] != mnemonic):
            vals[kc], keys[kc] = y, k
    return vals, keys


def producer_status(pr: dict, root: str, mods: Sequence[str]) -> Optional[str]:
    """None (section status), "inferred" (unmeasured producer), or the producer's own status."""
    mp = pr.get("measured_producers") or ()
    if not mp:
        return None
    hit = [f for f in mp if _form_match(f, root, mods)]
    if not hit:
        return "inferred"
    ist = ((pr.get("_item_status") or {}).get("measured_producers") or {})
    sts = [ist[f] for f in hit if f in ist]
    if sts and len(sts) == len(hit):
        return min(sts, key=lambda x: _ST_RANK.get(x, 0))
    return None


def _weaker_status(a: Optional[str], b: Optional[str]) -> Optional[str]:
    """The weaker of two statuses (None: no opinion)."""
    if a is None or b is None:
        return a or b
    return a if _ST_RANK.get(a, 0) <= _ST_RANK.get(b, 0) else b


def _guard_read_py(arch: str, consumer: str, producer: str, path: "LawRef" = None) -> Optional[dict]:
    """Guard distance for a predicate operand of a guard reader (VOTE, BRA /
    EXIT, DSETP chain, VOTEU, LDGSTS) after a fixed producer, capped by the
    reader's and producer's status; None for data reads, UP writers and
    variable-latency producers. Shared by pipemodel and the ISA atlas."""
    E = law(path)["archs"].get(arch) or {}
    pr = E.get("predicate") or {}
    cp, pp = consumer.split("."), producer.split(".")
    if not pr or cp[0] not in (pr.get("guard_readers") or ()):
        return None
    if pp[0].startswith("U") or not resolve(arch, producer, path=path).get("fixed"):
        return None
    wide = bool(_WIDE & set(pp[1:]))
    v, p = _num(pr.get("guard64" if wide else "guard"), _prov(pr))
    st = p.get("status")
    gs = ((pr.get("_item_status") or {}).get("guard_readers") or {}).get(cp[0])
    st = _weaker_status(st, _weaker_status(gs, "measured") if wide and gs else gs)
    reason = None
    gm = (pr.get("guard_reader_measured") or {}).get(cp[0])
    if gm:
        ps = gm.get("producers") or ()
        if not any(_form_match(f, pp[0], pp[1:]) and (not wide or bool(_WIDE & set(f.split(".")[1:])))
                   and (not isinstance(ps, dict) or consumer in ps[f]) for f in ps):
            st, reason = "inferred", "guard_reader_unmeasured"
    if st == "inferred" and reason is None:
        reason = "pred_data_pairs"
    ps_ = producer_status(pr, pp[0], pp[1:])
    if ps_ == "inferred" and v is not None and v >= 0:
        st, reason = "inferred", "pred_producer_unmeasured"
    elif ps_ is not None and reason is None:
        st = _weaker_status(st, ps_)
    out = field(v, "cy", dict(p, status=st or "unknown"))
    if reason:
        out["reason"] = reason
    out.update(contract_fields(E, ("predicate", "guard64" if wide else "guard")))
    return out


def guard_read(arch: str, consumer: str, producer: str, path: "LawRef" = None) -> Optional[dict]:
    """Guard distance for a predicate operand of a guard reader (VOTE, BRA /
    EXIT, DSETP chain, VOTEU, LDGSTS) after a fixed producer, capped by the
    reader's and producer's status; None for data reads, UP writers and
    variable-latency producers. Shared by pipemodel and the ISA atlas."""
    return _dispatch(
        "guard_read",
        lambda: _guard_read_py(arch, consumer, producer, path),
        lambda lib: _native_guard_read(lib, arch, consumer, producer, path),
        path,
    )


def _upred_result_py(arch: str, mnemonic: str, path: "LawRef" = None) -> dict:
    """{data, chain, bra, guard} for a uniform-predicate result; unmeasured
    producers get bounds."""
    E = (law(path)["archs"].get(arch)) or {}
    up = E.get("upredicate")
    out = {}
    if not isinstance(up, dict):
        return {k: field(None, "cy", {}) for k in ("data", "chain", "bra", "guard")}
    pp = _prov(up)
    parts = mnemonic.split(".")
    src = up.get("voteu") if parts[0] == "VOTEU" and isinstance(up.get("voteu"), dict) else up
    mp = up.get("measured_producers") or ()
    bound = bool(mp) and not any(_form_match(f, parts[0], parts[1:]) for f in mp)
    for k in ("data", "chain", "bra", "guard"):
        x = src.get(k)
        if x is None and src is not up:
            x = up.get(k)                   # VOTEU: a read its row does not name
            v, p = _num(x, pp)
            p = dict(p, status="inferred", note="VOTEU was not measured for this read: "
                                                  "the section's value (UISETP) is drawn")
        else:
            v, p = _num(x, pp)
        if bound and v is not None:
            p = dict(p, status="inferred", note="measured with " + " / ".join(mp) + " producers")
        out[k] = field(v, "cy", p)
        own = src is not up and src.get(k) is not None
        out[k].update(contract_fields(E, ("upredicate", "voteu", k) if own else ("upredicate", k)))
    return out


def upred_result(arch: str, mnemonic: str, path: "LawRef" = None) -> dict:
    """{data, chain, bra, guard} for a uniform-predicate result; unmeasured
    producers get bounds."""
    return _dispatch(
        "upred_result",
        lambda: _upred_result_py(arch, mnemonic, path),
        lambda lib: _native_upred_result(lib, arch, mnemonic, path),
        path,
    )


_GUARD_RE = re.compile(r"^@(!?)(U?P)(\d+|T)\s+")
_OPREG = re.compile(r"\b(UR|UP|R|P)(\d+|Z|T)\b")
#: a character that nests an operand (_split_ops splits only outside them)
_NESTS = re.compile(r"[\[\]{}()]")
#: roots whose first operand is never a destination (a bare register there is read)
NO_DEST_ROOTS = frozenset({"WARPSYNC", "BRX", "BRXU", "JMX", "JMP", "RET", "CALL", "BAR", "BRA",
                           "EXIT", "KILL", "BREAK", "BSYNC", "BSSY", "NANOSLEEP", "YIELD",
                           "ST", "STG", "STS", "STL", "RED", "REDG", "CCTL", "MEMBAR", "DEPBAR", "NOP"})
#: widest implicit span attributed to one operand (sass_rw_roles._ROLE_UNIT_MAX: LDG.256)
_ROLE_UNIT_MAX = 7
PAIR_TABLES = ("lsu_pairs", "half_pairs", "class_b_pairs")
_ST_RANK = {"CONFIRMED": 3, "measured": 2, "inferred": 1}


def _split_ops(s: str) -> List[str]:
    if not _NESTS.search(s):
        # no bracket: every comma splits
        out = [x.strip() for x in s.split(",")]
        if not out[-1]:
            out.pop()
        return out
    out, depth, cur = [], 0, []
    for ch in s:
        if ch in "[{(":
            depth += 1
        elif ch in "]})":
            depth -= 1
        if ch == "," and depth == 0:
            out.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    last = "".join(cur).strip()
    if last:
        out.append(last)
    return out


def _op_tokens(op: str) -> List[Tuple[str, str]]:
    """[(register, ctx)]: "A" address, "X" descriptor, "P" bare predicate, "D" datapath."""
    if "[" not in op:
        # no bracket, no span: the register's kind is the context
        return [(m.group(1) + m.group(2), "P" if m.group(1) in ("P", "UP") else "D")
                for m in _OPREG.finditer(op)]
    spans, depth, start = [], 0, None
    for i, ch in enumerate(op):
        if ch == "[":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0 and start is not None:
                spans.append((start, i, "X" if op[:start].endswith(("desc", "gdesc")) else "A"))
                start = None
    out = []
    for m in _OPREG.finditer(op):
        ctx = next((c for s, e, c in spans if s < m.start() < e), None)
        if ctx is None:
            ctx = "P" if m.group(1) in ("P", "UP") else "D"
        out.append((m.group(1) + m.group(2), ctx))
    return out


def _dest_kind(text: Optional[str]) -> Optional[str]:
    """The kind of the text's first destination operand (R, UR, P, UP)."""
    if not text:
        return None
    body = re.sub(r"^\s*@!?U?P\w+\s+", "", text.split(";")[0]).strip()
    ops = body.split(None, 1)
    if len(ops) < 2:
        return None
    d = ops[1].split(",")[0].strip()
    return _kind(d) if re.match(r"U?[RP]", d) else None


def _kind(reg: str) -> str:
    return "UP" if reg.startswith("UP") else "UR" if reg.startswith("UR") else reg[0]


_PLACEHOLDER = frozenset({"RZ", "URZ", "PT", "UPT"})
#: roots whose predicate right after a register destination is a carry-out / result predicate
_CARRY_ROOTS = frozenset({"IADD3", "IADD", "LEA", "IMAD", "UIADD3", "ULEA", "UIMAD", "VOTE", "VOTEU"})


def source_operands(text: str, writes: Sequence[str] = (), reads: Sequence[str] = ()) -> List[str]:
    """The source operands' texts, slot order (after the destination run)."""
    return list(_roles(text, writes, reads)[3])


def operand_roles(text: str, writes: Sequence[str] = (), reads: Sequence[str] = (),
                  _want_ops: bool = False) -> tuple:
    """(mnemonic, dests, srcs) in the census positions (sass_rw.operand_roles):
    ``dests[reg] = (index, offset)``, ``srcs[reg] = [(ctx, slot, offset)]``.
    ``writes`` / ``reads`` marks decide whether a bare later operand is a
    destination; without them the shape rules apply (SHFL.IDX PT, R26 /
    LOP3.LUT P0, R5 / carry-outs). An unnamed register belongs to the nearest
    lower named one of its kind."""
    mn, dests, srcs, rest = _operand_roles(text, frozenset(writes), frozenset(reads))
    if _want_ops:
        return mn, list(rest)
    return mn, dests, srcs


#: _roles' memo: (text, writes, reads) -> (mnemonic, dests, srcs, the source operands)
_ROLES: "OrderedDict[tuple, tuple]" = OrderedDict()
_ROLES_CAP = 16384
_ROLES_LOCK = _lock()
_SERVE_MODE = []


def _memo_store(name: str, process_memo):
    """The memo ``name`` may fill: ``process_memo``, or in a request that keeps nothing its
    batch's own (rsi_core.serve_mode.memo), or None with no batch open, because a key holds a
    user's row text. Imported on first use, since this file also loads on its own beside tools
    that have no rsi_core; such a process keeps ``process_memo``, as nothing in it can mark a
    request that keeps nothing."""
    if not _SERVE_MODE:
        try:
            from rsi_core import serve_mode
        except ImportError:
            serve_mode = None
        _SERVE_MODE.append(serve_mode)
    sm = _SERVE_MODE[0]
    return process_memo if sm is None else sm.memo(("timing.resolve", name), process_memo)


def _roles_kept():
    return _memo_store("roles", _ROLES)


def _roles(text: str, writes: Sequence[str] = (), reads: Sequence[str] = ()) -> tuple:
    """operand_roles' parse, LRU-cached."""
    key = (text, frozenset(writes), frozenset(reads))
    with _ROLES_LOCK:
        hit = _ROLES.get(key)
        if hit is not None:
            _ROLES.move_to_end(key)
            return hit
    kept = _roles_kept()
    if kept is not None and kept is not _ROLES:
        hit = kept.get(key)
        if hit is not None:
            return hit
    hit = _operand_roles(text, key[1], key[2])
    if kept is None:
        return hit
    if kept is not _ROLES:
        kept[key] = hit
        return hit
    with _ROLES_LOCK:
        _ROLES[key] = hit
        while len(_ROLES) > _ROLES_CAP:
            _ROLES.popitem(last=False)
    return hit


def _operand_roles(text: str, wr: frozenset, rd: frozenset) -> tuple:
    """operand_roles' parse: (mnemonic, dests, srcs, the source operands' texts)."""
    s = text.strip().rstrip(";").strip()
    m = _GUARD_RE.match(s)
    if m:
        s = s[m.end():]
    parts = s.split(None, 1)
    mn = parts[0] if parts else ""
    root = mn.split(".")[0]
    ops = _split_ops(parts[1].replace(".reuse", "")) if len(parts) > 1 else []
    toks = [_op_tokens(o) for o in ops]
    nd, last_kind, real_dest, r_dest = 0, None, False, False
    if root not in NO_DEST_ROOTS:
        for k, tk in enumerate(toks):
            if not tk or any(c in ("A", "X") for _, c in tk):
                break
            real = [r for r, _ in tk if r not in _PLACEHOLDER]
            if k == 0:
                is_dest = not (real and all(r in rd and r not in wr for r in real))
            elif real:
                known = [r for r in real if r in wr or r in rd]
                if known:
                    is_dest = all(r in wr and r not in rd for r in real)
                elif _kind(real[0]) in ("P", "UP"):
                    # a carry-out, IADD3's second carry-out, or a compare's second predicate
                    is_dest = (last_kind in ("R", "UR") and root in _CARRY_ROOTS) or \
                        (k == 2 and last_kind in ("P", "UP") and root in ("IADD3", "UIADD3")) or \
                        (k == 1 and ("SETP" in root or root in ("PLOP3", "UPLOP3")))
                elif k == 1 and r_dest and root in ("LDG", "LD") and "256" in mn.split(".")[1:]:
                    # LDG.E.ENL2.256's second destination holds the upper 128 bits
                    is_dest = True
                else:
                    # a register destination after the predicate ones, not a compare's source
                    is_dest = not real_dest or (not r_dest and "SETP" not in root
                                                and root not in ("PLOP3", "UPLOP3", "FCHK"))
            else:
                # only PT, and RZ after a predicate, are destination placeholders
                tok = ops[k].strip()
                is_dest = tok == "PT" or (tok == "RZ" and last_kind in ("P", "UP"))
            if not is_dest:
                break
            nd = k + 1
            last_kind = _kind(tk[0][0])
            real_dest = real_dest or bool(real) or ops[k].strip() == "RZ"
            r_dest = r_dest or any(_kind(r) in ("R", "UR") for r in real) or \
                ops[k].strip() == "RZ"          # the register destination, discarded
    dests: Dict[str, Tuple[int, int]] = {}
    srcs: Dict[str, List[Tuple[str, int, int]]] = {}
    for k in range(nd):
        for r, _c in toks[k]:
            if r not in _PLACEHOLDER:
                dests.setdefault(r, (k, 0))
    for k in range(nd, len(toks)):
        for r, c in toks[k]:
            if r not in _PLACEHOLDER and (c, k - nd, 0) not in srcs.get(r, ()):
                srcs.setdefault(r, []).append((c, k - nd, 0))
    return mn, dests, srcs, tuple(ops[nd:])


def _implicit(named: dict, reg: str):
    """(base, offset) of an unnamed register: the nearest lower named one (at most _ROLE_UNIT_MAX below)."""
    m = re.fullmatch(r"(UR|R)(\d+)", reg)
    if not m:
        return None, 0
    best = None
    for r0 in named:
        m0 = re.fullmatch(r"(UR|R)(\d+)", r0)
        if m0 and m0.group(1) == m.group(1):
            d = int(m.group(2)) - int(m0.group(2))
            if 0 < d <= _ROLE_UNIT_MAX and (best is None or d < best[1]):
                best = (r0, d)
    return best if best else (None, 0)


def dest_offset(text: str, reg: str, writes: Sequence[str] = (),
                reads: Sequence[str] = ()) -> Optional[int]:
    """The unit of its destination operand ``reg`` is (0 low / 1 high ...), or None."""
    mn, dests, _s, _o = _roles(text, writes, reads)
    if reg in dests:
        return 0
    base, off = _implicit(dests, reg)
    if base and not writes and _kind(reg) == "UR":
        # a uniform op writes its width's URs only (UIMAD.WIDE.U32 UR8, UR11: UR11 is a source)
        m_ = set(mn.split(".")[1:])
        width = 4 if "128" in m_ else 2 if m_ & {"64", "U64", "S64", "WIDE"} else 1
        if off >= width:
            return None
    return off if base else None


def src_roles(text: str, reg: str, writes: Sequence[str] = (),
              reads: Sequence[str] = ()) -> List[Tuple[str, int, int]]:
    """Every (ctx, slot, offset) at which the instruction reads ``reg``."""
    _mn, _d, srcs, _o = _roles(text, writes, reads)
    if reg in srcs:
        return list(srcs[reg])
    base, off = _implicit(srcs, reg)
    return [(c, s, off) for c, s, _o in srcs[base]] if base else []


def pair_key(mnemonic: str, keep: Sequence[str]) -> str:
    """Table key part: the root plus the ``keep`` modifiers, in order."""
    p = mnemonic.split(".")
    ks = set(keep)
    return ".".join([p[0]] + [x for x in p[1:] if x in ks])


#: modifiers that change neither datapath nor timing
HARMLESS_MODS = frozenset({"E", "LUT", "FTZ", "RN", "RZ", "RM", "RP", "SAT", "NTZ", "AND", "OR", "XOR",
                           "EX", "GT", "GE", "LT", "LE", "EQ", "NE", "GTU", "GEU", "LTU", "LEU", "EQU",
                           "NEU", "NUM", "NAN", "U32", "S32", "U16", "S16"})


def _spelled(mn: str, measured: Sequence[str], extra=frozenset()) -> bool:
    """The non-harmless modifiers are one measured spelling's."""
    if not measured:
        return True
    ign = HARMLESS_MODS | extra
    mine = {m for m in mn.split(".")[1:] if m not in ign}
    return any(m.split(".")[0] == mn.split(".")[0] and {x for x in m.split(".")[1:] if x not in ign} == mine
               for m in measured)


def lsu_slot(ctx: str, slot: int, off_c: int, kind: str, ur_with_r: bool, croot: str) -> Optional[str]:
    """The load/store table's name for the operand one read role names: "address",
    "address_hi", "address_ur_hi", "data", "data|u<N>" or "lane"; None for a role the table does
    not measure. ``kind`` is the read register's kind (``_kind``), ``ur_with_r`` whether a UR
    operand sits beside a vector register base."""
    if ctx == "A" and off_c == 0 and (kind != "UR" or ur_with_r):
        return "address"                  # a UR offset beside a register base, as measured
    if ctx == "A" and off_c == 1 and kind == "R":
        return "address_hi"               # the odd register of a 64-bit address
    if ctx == "A" and off_c == 1 and kind == "UR" and ur_with_r:
        return "address_ur_hi"            # a 64-bit UR offset's high word
    if ctx == "D" and croot == "SHFL":
        return {0: "data", 1: "lane"}.get(slot) if off_c == 0 else None
    if ctx == "D" and slot == 1:
        # the value operand right after the address (a CAS's second was not measured)
        return "data" + ("|u%d" % off_c if off_c else "")
    return None


def _pair_candidates(fw: dict, pm: str, cm: str, croot: str, reg: str, off_p: int,
                     role: Tuple[str, int, int], ur_with_r: bool = True) -> List[Tuple[int, str, str, str, dict]]:
    """[(value, status, table, key, entry)] naming one read role; other spellings give a bound."""
    ctx, slot, off_c = role
    out = []
    for name in PAIR_TABLES:
        tb = fw.get(name)
        if not isinstance(tb, dict):
            continue
        kd = tb.get("_key") or {}
        P = pair_key(pm, kd.get("producer_mods") or ())
        C = pair_key(cm, kd.get("consumer_mods") or ())
        ur_hi = False
        if name == "lsu_pairs":
            sl = lsu_slot(ctx, slot, off_c, _kind(reg), ur_with_r, croot)
            if sl == "address_ur_hi" and not isinstance(tb.get("%s|%s|address_ur_hi" % (P, C)), dict):
                # a 64-bit UR offset's high word: its own key, else the low word's, drawn
                sl, ur_hi = "address", True
            key = "%s|%s|%s" % (P, C, sl) if sl else None
            rs = None
        else:
            if _kind(reg) != "R":
                continue                  # the half / class-B lanes measured R results
            if name == "half_pairs":
                wide_p = bool(set(P.split(".")[1:]) & set(kd.get("wide_mods") or ())) or off_p == 1
                key = "%s|%s|h%d" % (P, C, off_p if wide_p else off_c)
            else:
                key = "%s|%s" % (P, C)
            rs = "%s%dh%d" % (ctx, slot, off_c)
        e = tb.get(key) if key else None
        if not isinstance(e, dict) or not isinstance(e.get("value"), (int, float)):
            continue
        if rs is not None and rs not in (e.get("roles") or ()):
            continue                      # the pair was measured in other slots
        if name == "class_b_pairs" and e.get("pdest") and "d0h%d" % off_p not in e["pdest"]:
            continue                      # measured on another register of the producer's result
        v, st = e["value"], e.get("status") or _prov(tb).get("status") or "unknown"
        br = (e.get("by_role") or {}).get(rs) if rs is not None else None
        if isinstance(br, dict) and isinstance(br.get("value"), (int, float)):
            v, st = br["value"], br.get("status") or st      # this position's own flip
        sp = e.get("spellings") or {}
        if not (_spelled(pm, sp.get("producer") or ()) and _spelled(cm, sp.get("consumer") or ())):
            st = "inferred"                   # the key's value, for a spelling nobody timed
        if ur_hi:
            st = "inferred"
        out.append((v, st, name, key, e))
    return out


def _dmma_candidate(fw: dict, pm: str, cm: str, reg: str, role: Tuple[str, int, int]):
    """forward.to_dmma for one DMMA source (slot 0 A, 1 B, 2 C)."""
    dm = fw.get("to_dmma")
    ctx, slot, off = role
    if not isinstance(dm, dict) or cm.split(".")[0] != "DMMA" or _kind(reg) != "R" or ctx != "D" \
            or slot not in (0, 1, 2):
        return None
    v = (dm.get("per_source") or {}).get("ABC"[slot] + str(off))
    pp = pm.split(".")
    ok = any(_form_match(f, pp[0], pp[1:]) and pair_key(f, _SALIENT) == pair_key(pm, _SALIENT)
             for f in dm.get("producers") or ())
    if not isinstance(v, (int, float)) or not ok:
        return None
    return (v, dm.get("status") or "unknown", "to_dmma", "ABC"[slot] + str(off), dm)


def _umov_candidate(E: dict, arch: str, pm: str, cm: str, reg: str, off_p: int,
                    P: Optional[dict], path: "LawRef"):
    """units.uniform.to_umov for a uniform register that UMOV reads. UMOV takes a uniform-unit
    ALU result later than a uniform ALU reader does (sm120-verify's bSAx, bSAy and bSA100: wrong
    at 5, clean at 6, where to_uniform is 4). A producer with its own law entry (R2UR, UMOV,
    VOTEU's UR) is not in this class, and its entry answers alone. A producer the entry does not
    list, a result register its `timed_words` do not name (``off_p``, the register's offset in
    the producer's result), or a reader spelling it does not list (UMOV.64), takes the value as
    a bound. ``P``: the producer's resolve() answer (law_form), or None for its mnemonic's."""
    un = (E.get("units") or {}).get("uniform") or {}
    tu = un.get("to_umov")
    if not isinstance(tu, dict) or not isinstance(tu.get("value"), int) or _kind(reg) != "UR":
        return None
    cp, pp = cm.split("."), pm.split(".")
    cons = list(tu.get("consumers") or ())
    hit = [c for c in cons if _form_match(c, cp[0], cp[1:])]
    if not hit:
        return None
    fo = (E.get("fixed_overrides") or {}).get("values") or {}
    if pp[0] in UPRED_ROOTS or _lookup(fo, pm) is not None:
        return None
    if P is None:
        P = resolve(arch, pm, None, path)
    if not P.get("fixed") or (P.get("pipe") or {}).get("value") != "uniform":
        return None
    st = _prov(un, tu).get("status") or "unknown"
    cap, form = _forms_cap(tu.get("producers"), pp[0], pp[1:])
    if cap:
        st = _weaker_status(st, cap)
    words = (tu.get("timed_words") or {}).get(form) if form else None
    if isinstance(words, list) and off_p not in words:
        st = "inferred"          # e.g. UIMAD.WIDE.U32's low word: only its high word was timed
    if not _spelled(cm, cons):
        st = "inferred"
    v, rs = tu["value"], _fval(P.get("raw_same"))
    if rs is not None and rs > v:
        # never below the producer's own uniform-reader value: this answer replaces that one
        v, st = rs, "inferred"
    return (v, st, "to_umov", max(hit, key=len), tu)


def _vector_result(E: dict, arch: str, pm: str, path: "LawRef") -> bool:
    """Is ``pm``'s result a 32-bit fixed-latency ALU or FMA result that forwards like an ordinary
    one (timing/cells.py's "vector" class): its raw_same and raw_cross are measured and equal the
    law's forward.same and forward.cross?"""
    root, *mods = pm.split(".")
    if _WIDE & set(mods) or {"WIDE", "HI"} & set(mods) or root in MMA_ROOTS or root == "DMMA":
        return False
    P = resolve(arch, pm, path=path)
    units = set(_units_of(P))
    if not P.get("fixed") or not units or not units <= {"alu", "fma", "fmaheavy"}:
        return False
    fw = E.get("forward") or {}
    for k, law_k in (("raw_same", "same"), ("raw_cross", "cross")):
        f, want = P.get(k), fw.get(law_k)
        want = _fval(want) if isinstance(want, dict) else want
        if not isinstance(f, dict) or f.get("status") not in ("CONFIRMED", "measured") or _fval(f) != want:
            return False
    return True


def _mma_alias_slots(E: dict, arch: str, cm: str, reg: str, sops: Sequence[str],
                     seen: Tuple[int, int]) -> List[Tuple[int, int]]:
    """The other (source slot, offset) pairs whose register range holds ``reg`` in a warp MMA
    whose raw_in table is timed register by register (form_match "exact"): A, B and C start at
    their named registers and span ``_mma_regs`` registers each. Empty for any other table."""
    ri = ((E.get("units") or {}).get("tensor") or {}).get("raw_in")
    m = re.match(r"R(\d+)$", reg or "")
    if not isinstance(ri, dict) or ri.get("form_match") != "exact" or not m:
        return []
    widths = _mma_regs(cm, arch)
    if widths is None:
        return []
    # a source may carry a sign or modifiers (-R12, |R12|, R12.reuse): find its register
    bases = [re.search(r"(?<![\w])R(\d+)\b", o) for o in sops if _R_OPND.search(o)]
    n, out = int(m.group(1)), []
    for slot in range(min(3, len(bases))):
        b = bases[slot]
        if b is not None and int(b.group(1)) <= n < int(b.group(1)) + widths[slot] \
                and (slot, n - int(b.group(1))) != tuple(seen):
            out.append((slot, n - int(b.group(1))))
    return out


def _mma_in_candidate(E: dict, pm: str, cm: str, reg: str, role: Tuple[str, int, int], arch: str,
                      path: "LawRef"):
    """units.tensor.raw_in for a warp MMA source; ``role``'s slot counts register
    operands only (0 A, 1 B, 2 C, 3 E / SA, 4 SB). Unmeasured producers take a
    bound (64-bit / WIDE: the table's largest)."""
    ri = ((E.get("units") or {}).get("tensor") or {}).get("raw_in")
    ctx, slot, off = role
    cp = cm.split(".")
    if not isinstance(ri, dict) or cp[0] not in MMA_ROOTS or _kind(reg) != "R" or ctx != "D":
        return None
    pp = pm.split(".")
    if pp[0] in MMA_ROOTS or pp[0] == "DMMA":
        return None                               # an MMA's own result: raw_acc / raw_d0 / raw_d1
    unit = (resolve(arch, pm, path=path).get("pipe") or {}).get("value")   # (cached per law)
    if unit not in FIXED_UNITS or unit == "uniform":
        return None                               # a variable-latency producer waits on its barrier
    # the read's register, and whether this form timed it
    rn = "ABC"[slot] + str(off) if slot in (0, 1, 2) else None
    key = {0: "A0" if off == 0 else "A_rest", 1: "B3" if off == 3 else "B",
           2: "C0" if off == 0 else "C_rest"}.get(slot)
    sf, sp = "SF" in cp[1:], "SP" in cp[1:]
    if key is None and slot == 3:
        # .SF.SP: one 64-bit pair, E then the A scale
        key = ("SA" if off == 1 else "E") if (sf and sp) else "E" if sp else "SA" if sf else None
    if key is None and slot == 4 and sf:
        key = "SB"                                         # the B scale
    if key in ("E", "SA", "SB"):
        rn = key + "0"
    if rn and isinstance(ri.get(rn), dict):
        # a table timed register by register (sm_100a / sm_103a HMMA) names the register itself
        key = rn
    e = ri.get(key) if key else None
    if not isinstance(e, dict) or not isinstance(e.get("value"), (int, float)):
        # a source the table does not name: its largest value, a bound
        return (ri.get("value"), "inferred", "raw_in", "value", ri) if isinstance(ri.get("value"), int) else None
    timed = (ri.get("registers") or {}).get(rn) or ()
    if ri.get("form_match") == "exact":
        # the table names each timed spelling whole: HMMA.16816.F32 does not time the BF16 form
        untimed = cm not in timed
    else:
        untimed = not any(_form_match(f, cp[0], cp[1:]) and len(f.split(".")) >= 2 for f in timed)
    if ri.get("registers") and untimed:
        # an untimed register of this form: its operand's largest value, a bound
        grp = [g for g in ri if isinstance(ri[g], dict) and g[:1] == key[0] and
               (g == key[0] or g[1:2].isdigit() or g[1:] == "_rest")] or [key]
        v = max(((ri.get(g) or {}).get("value") or 0) for g in grp)
        pp_ = pm.split(".")
        if _WIDE & set(pp_[1:]) or {"WIDE", "HI"} & set(pp_[1:]):
            v = max(v, ri.get("value") or 0)
        rc = (resolve(arch, pm, path=path).get("raw_cross") or {}).get("value")
        v = max(v, rc if isinstance(rc, (int, float)) else 0)
        return (v, "inferred", "raw_in", key, e)
    prods = e.get("producers") or ri.get("producers") or ()
    if isinstance(e.get("producers_by_form"), dict) and cm in e["producers_by_form"]:
        # a register timed on several spellings names each spelling's own producers
        prods = e["producers_by_form"][cm]
    ok = any(_form_match(f, pp[0], pp[1:]) and pair_key(f, _SALIENT) == pair_key(pm, _SALIENT)
             for f in prods)
    if ok:
        return (e["value"], e.get("status") or "unknown", "raw_in", key, e)
    if ri.get("producer_class") == "vector" and _vector_result(E, arch, pm, path):
        # every timed producer flipped alike at this register, so another 32-bit ALU or FMA
        # result that forwards like an ordinary one takes the register's value, as a class
        return (e["value"], "measured" if e.get("status") in ("CONFIRMED", "measured") else "inferred",
                "raw_in", key, e)
    # another producer: max of the source value and its cross-domain latency
    rc = (resolve(arch, pm, path=path).get("raw_cross") or {}).get("value")
    v = max(e["value"], rc if isinstance(rc, (int, float)) else 0)
    if _WIDE & set(pp[1:]) or {"WIDE", "HI"} & set(pp[1:]):
        v = max(v, ri.get("value") or 0)
    return (v, "inferred", "raw_in", key, e)


#: a register operand (R<n> / RZ; not UR / UP / an immediate)
_R_OPND = re.compile(r"(?<![\w])R(?:\d+|Z)\b")
_RW: Dict[str, Tuple[int, dict]] = {}


def rw_annotations_path(arch: str, root: Optional[str] = None) -> str:
    """The rw_annotations.json the warp MMAs' source widths come from (_schema_mma_widths), which
    a read description reads: a cache that binds what the law reads names this file too."""
    return os.path.join(root or os.path.dirname(HERE), "schemas", arch, "rw_annotations.json")


def _schema_mma_widths(arch: str, root: Optional[str] = None) -> dict:
    """{form: (A, B, C)} from rw_annotations.json for sparse / scaled warp MMAs."""
    path = rw_annotations_path(arch, root)
    try:
        mt = _identity(path)
    except OSError:
        return {}
    with _LOCK:
        hit = _RW.get(path)
        if hit and hit[0] == mt:
            return hit[1]
    with open(path) as f:
        raw = json.load(f)
    out = {}
    for var, v in raw.items():
        if not var.split("_")[0] in MMA_ROOTS or not isinstance(v, dict):
            continue
        st = v.get("states")
        st = json.loads(st) if isinstance(st, str) else st
        for form, ops in (st or {}).items():
            rs = [o[1] for o in (ops or ()) if isinstance(o, list) and o[:1] == ["R"]]
            if len(rs) >= 3:
                out[form] = tuple(rs[:3])
    with _LOCK:
        _RW[path] = (mt, out)
    return out


def _mma_regs(mnemonic: str, arch: Optional[str] = None) -> Optional[Tuple[int, int, int]]:
    """(A, B, C) register counts of a warp MMA form, or None if unreadable."""
    p = mnemonic.split(".")
    if arch:
        w = _schema_mma_widths(arch).get(mnemonic)
        if w:
            return w
    shape = next((m for m in p[1:] if m.isdigit() and m.startswith("168") and len(m) > 3), None)
    if shape is None or p[0] not in MMA_ROOTS:
        return None
    m, n, k = 16, 8, int(shape[3:])
    mods = set(p[1:])
    ab = {"HMMA": 32 if "TF32" in mods else 16, "IMMA": 4 if mods & {"S4", "U4"} else 8,
          "QMMA": 8, "OMMA": 4, "BMMA": 1}[p[0]]
    cb = 16 if mma_d_type(mnemonic) == "F16" else 32
    ka = k // 2 if "SP" in mods else k
    a, b, c = m * ka * ab, n * k * ab, m * n * cb
    if not all((a, b, c)):
        return None
    return tuple(-(-x // 1024) for x in (a, b, c))


def _mma_in_py(arch: str, mnemonic: str, path: "LawRef" = None) -> dict:
    """units.tensor.raw_in per source register of a warp MMA form ({} when unknown)."""
    E = (law(path)["archs"].get(arch)) or {}
    ri = ((E.get("units") or {}).get("tensor") or {}).get("raw_in")
    regs = _mma_regs(mnemonic, arch)
    if not isinstance(ri, dict) or regs is None:
        return {}
    mods = set(mnemonic.split(".")[1:])
    sp, sf = "SP" in mods, "SF" in mods
    pos = [("A%d" % i, (0, i)) for i in range(regs[0])] + [("B%d" % i, (1, i)) for i in range(regs[1])] \
        + [("C%d" % i, (2, i)) for i in range(regs[2])]
    if sp:
        pos.append(("E0", (3, 0)))
    if sf:
        # .SF.SP: E and the A scale are one 64-bit pair (register slot 3), then SB
        pos += [("SA0", (3, 1)), ("SB0", (4, 0))] if sp else [("SA0", (3, 0)), ("SB0", (4, 0))]
    base = {k: ri[k] for k in ("status", "note", "source") if ri.get(k) is not None}
    prod = (ri.get("producers") or ["IADD3"])[0]            # measured for every source
    out = {}
    for name, (slot, off) in pos:
        c = _mma_in_candidate(E, prod, mnemonic, "R0", ("D", slot, off), arch, path)
        if c is None:
            continue
        v, st, _t, key, e = c
        p = _num(dict(e, status=st), base)[1] if key != "value" else dict(base, status=st)
        f = field(v, "cy", p)
        f.update(key=key, producers=list((e.get("producers") if key != "value" else None)
                                         or ri.get("producers") or ()))
        f.update(contract_fields(E, ("units", "tensor", "raw_in", key)))
        out[name] = f
    return {"positions": out, "producers": list(ri.get("producers") or ()),
            "note": "Issue distance, in cycles, from a fixed-latency write by one of each source's "
                    "producers to this MMA reading it (units.tensor.raw_in). Another fixed-latency "
                    "producer takes the larger of the value and its own cross-domain latency "
                    "(inferred); a 64-bit / WIDE one also the table's largest value; a variable-"
                    "latency producer waits on its barrier instead."}


def mma_in(arch: str, mnemonic: str, path: "LawRef" = None) -> dict:
    """units.tensor.raw_in per source register of a warp MMA form ({} when unknown)."""
    return _dispatch(
        "mma_in",
        lambda: _mma_in_py(arch, mnemonic, path),
        lambda lib: _native_mma_in(lib, arch, mnemonic, path),
        path,
    )


#: the census sig key's salient modifiers (sass-isa/tools/stall/analyze_deps.SALIENT_MODS)
_SALIENT = ("WIDE", "HI", "X", "64", "128", "F64", "S64", "U64", "F16", "BF16", "F32", "E8M0",
            "E4M3", "E5M2", "S8", "U8", "MMA", "E8")


# -- read descriptions -------------------------------------------------------------------------
#
# A RAW read's answer is computed in two steps. producer_form and consumer_form describe each row
# on its own: the facts about it the answer reads, with no register number and no text (a resolve()
# answer stands in by its law_form key). raw_ready_of, pair_readiness_of and cells.read_of answer
# from the two descriptions and the register's kind alone, so equal descriptions get equal answers
# by construction, and a memo keyed by descriptions is exact. raw_ready and pair_readiness are the
# same answers asked with texts.

#: a register name with its number (R, UR, P, UP): RZ, URZ, PT, UPT and SR_* do not match
_REG_NUMBER = re.compile(r"(?<![\w.])(UR|UP|R|P)\d+\b")
#: law_form key -> the resolve() answer it names. Keys are digests of the answers, which come from
#: the law and the pipe catalogs only, so this holds no row text.
_FORMS: Dict[str, dict] = {}
#: (arch, mnemonic, text with register numbers set to 0, the law's inputs) -> law_form key
_FORM_KEYS: "OrderedDict[tuple, str]" = OrderedDict()
_FORM_KEYS_CAP = 65536
_FORM_ERROR = "!"


def _form_inputs(arch: str, path: "LawRef") -> Optional[tuple]:
    """What resolve() reads for ``arch`` besides the row: the law, the arch's pipe catalog, and
    identical.json with its donor's catalog (identical_inputs). None for a law object
    (law_from_bytes): its caller may edit it after its digest was taken, so nothing read from
    one is memoized."""
    if isinstance(path, LawObject):
        return None
    cat = os.path.join(os.path.dirname(HERE), "schemas", arch, "pipes.json")
    try:
        ident = _identity(cat)
    except OSError:
        ident = None
    return law_digest(path), ident, identical_inputs(arch)


def describe_inputs(arch: str, path: "LawRef" = None) -> Optional[tuple]:
    """What producer_form and consumer_form read for ``arch`` besides the row: resolve()'s
    inputs (_form_inputs) and the warp MMAs' source widths (rw_annotations.json, read for the
    source ranges a register aliases). A memo of descriptions keys on it; None for a law object,
    whose descriptions are not memoized. Like every memo key in this process it names the law by
    its file digest, which a contract rewrite moves too; describe_digest, which a record made in
    another process carries, names it by its timing digest."""
    f = _form_inputs(arch, path)
    if f is None:
        return None
    return f + (tuple(sorted(_schema_mma_widths(arch).items())),)


def describe_digest(arch: str, path: "LawRef" = None) -> Optional[str]:
    """sha256 of what describe_inputs names, by content rather than by file identity: the law's
    timing digest, the arch's pipe catalog, identical.json and its donor's catalog, and the warp
    MMAs' source widths. A record of read descriptions made in another process (the silicon_rules
    position census) carries it, so its reader can refuse descriptions made from other files. No
    description reads NVIDIA's contract objects (a law_form key leaves them out), so a contract
    rewrite leaves this digest as it was. None for a law object, as describe_inputs."""
    if describe_inputs(arch, path) is None:
        return None
    h = hashlib.sha256(timing_digest(path).encode())
    schemas = os.path.join(os.path.dirname(HERE), "schemas")
    files = [("catalog", os.path.join(schemas, arch, "pipes.json")),
             ("identical", identical_path())]
    try:
        e = identical().get(arch)
    except Exception as x:              # a malformed set: digested by its reason, as identical_inputs
        e, files = None, files + [("unreadable", repr(x))]
    if e and e.get("donor") and e["donor"] != arch:
        files.append(("donor catalog", os.path.join(schemas, e["donor"], "pipes.json")))
    for name, f in files:
        h.update(b"\0" + name.encode() + b"\0")
        if name == "unreadable":
            h.update(f.encode())
            continue
        try:
            with open(f, "rb") as fh:
                h.update(fh.read())
        except OSError:
            h.update(b"missing")
    h.update(b"\0mma widths\0" + json.dumps(sorted(_schema_mma_widths(arch).items())).encode())
    return h.hexdigest()


def law_form(arch: str, mnemonic: str, text: Optional[str], path: "LawRef" = None) -> str:
    """The key of resolve(arch, mnemonic, ...)'s answer for this row's form. resolve() is asked
    with the row's register numbers set to 0: it reads a row's operand kinds, immediates, constant
    banks and special registers (DFMA's bubble, S2R's register, a destination's kind, a guard-off
    setter's sources), never which register an operand names. The key is a digest of the answer
    itself without NVIDIA's contract beside its spacings (ANSWER_CONTRACT_KEYS), so two keys are
    equal exactly when the timing answers are, and form(key) gives that answer back. Nothing read
    through a key reads a contract, so the contracts can be rewritten (timing/contract.py --write)
    without moving a description. A form resolve() refuses gets an error key, which form()
    refuses in turn, so the refusal comes where the answer is first needed."""
    erased = _REG_NUMBER.sub(lambda m: m.group(1) + "0", text) if text else text
    inputs = _form_inputs(arch, path)
    key = (arch, mnemonic, erased, inputs)
    with _LOCK:
        hit = _FORM_KEYS.get(key)
        if hit is not None:
            _FORM_KEYS.move_to_end(key)
            return hit
    kept = _roles_kept()
    if kept is not None and kept is not _ROLES:
        hit = kept.get(("law_form",) + key)
        if hit is not None:
            return hit
    try:
        ans = _without(resolve(arch, mnemonic, erased, path), ANSWER_CONTRACT_KEYS)
        fk = hashlib.sha256(json.dumps(ans, sort_keys=True).encode()).hexdigest()[:32]
    except Exception as e:                  # noqa: BLE001 - refused where the answer is read
        ans, fk = None, "%s%s: %s" % (_FORM_ERROR, type(e).__name__, str(e)[:200])
    if ans is not None:
        if kept is not None and kept is not _ROLES:
            kept[("form", fk)] = ans        # which forms a request ran: its batch keeps them
        else:
            # the law's own answer for a form, no row text; a request that keeps nothing with no
            # batch open still needs it read back within its call
            with _LOCK:
                _FORMS.setdefault(fk, ans)
    if kept is None or inputs is None:
        return fk
    if kept is not _ROLES:
        kept[("law_form",) + key] = fk     # the key holds a request's row: its batch keeps it
        return fk
    with _LOCK:
        _FORM_KEYS[key] = fk
        while len(_FORM_KEYS) > _FORM_KEYS_CAP:
            _FORM_KEYS.popitem(last=False)
    return fk


def form(key: str) -> dict:
    """The resolve() answer a law_form key names, without its contract fields (law_form);
    LawError for a form resolve() refused."""
    if key.startswith(_FORM_ERROR):
        raise LawError("the timing law could not resolve this form (%s)" % key[1:])
    got = _FORMS.get(key)
    if got is None:
        kept = _roles_kept()
        got = None if kept is None or kept is _ROLES else kept.get(("form", key))
    if got is None:
        raise LawError("no resolve() answer is kept for form %s" % key)
    return got


def producer_form(arch: str, text: str, reg: str,
                  marks: Tuple[Sequence[str], Sequence[str]] = ((), ()),
                  path: "LawRef" = None) -> tuple:
    """The read description of ``text`` writing ``reg``: ("p", mnemonic, law_form key, the
    register's offset in its destination operand (dest_offset, None when it writes none), the
    number of destination registers named). ``marks``: (writes, reads) as raw_ready takes them."""
    mn, dests, _s, _o = _roles(text, marks[0], marks[1])
    if not mn:
        return ("p", mn, None, None, 0)
    return ("p", mn, law_form(arch, mn, text, path),
            dest_offset(text, reg, writes=marks[0], reads=marks[1]), len(dests))


def consumer_form(arch: str, text: str, reg: str,
                  marks: Tuple[Sequence[str], Sequence[str]] = ((), ()),
                  path: "LawRef" = None) -> tuple:
    """The read description of ``text`` reading ``reg``: ("c", mnemonic, law_form key, roles),
    one role per operand position the register is read at, the @-guard aside:
    (ctx, slot, offset, does the operand also name an R register, the slot counting register
    operands only, the other (slot, offset) MMA source ranges that hold the register). A parse
    of the roles the law refuses is ("!", why), which pair_readiness_of and cells.read_of
    refuse in turn."""
    mn = _roles(text, marks[0], marks[1])[0]
    if not mn:
        return ("c", mn, None, ())
    try:
        sops = source_operands(text, writes=marks[0], reads=marks[1])
        E = (law(path)["archs"].get(arch)) or {}
        roles = []
        for ctx, slot, off in src_roles(text, reg, writes=marks[0], reads=marks[1]):
            if ctx == "G":
                continue
            op_ = sops[slot] if 0 <= slot < len(sops) else ""
            rslot = sum(1 for o in sops[:slot] if _R_OPND.search(o))
            roles.append((ctx, slot, off, bool(re.search(r"\bR\d+", op_)), rslot,
                          tuple(_mma_alias_slots(E, arch, mn, reg, sops, (rslot, off)))))
        roles = tuple(roles)
    except Exception as e:                  # noqa: BLE001 - refused where the roles are read
        roles = (_FORM_ERROR, "%s: %s" % (type(e).__name__, str(e)[:200]))
    return ("c", mn, law_form(arch, mn, text, path), roles)


def form_roles(cf: tuple) -> tuple:
    """A consumer description's roles; LawError when the law could not parse them."""
    roles = cf[3]
    if roles and roles[0] == _FORM_ERROR:
        raise LawError("the timing law could not read the reader's operands (%s)" % roles[1])
    return roles


def _pair_readiness_py(arch: str, prod_text: str, cons_text: str, reg: str,
                       prod_marks: Tuple[Sequence[str], Sequence[str]] = ((), ()),
                       cons_marks: Tuple[Sequence[str], Sequence[str]] = ((), ()),
                       path: "LawRef" = None) -> Optional[dict]:
    """Per-pair readiness of a register read when the pair tables name every
    position it is read at: a field (issue distance, the largest and weakest
    over positions) with ``table`` / ``key`` / ``roles``; else None. The tables
    are forward's pair tables and to_dmma, units.tensor.raw_in (a warp MMA's
    sources) and units.uniform.to_umov (UMOV reading a uniform ALU result).
    ``pair_readiness_of`` answers it from the two rows' read descriptions."""
    return pair_readiness_of(arch, producer_form(arch, prod_text, reg, prod_marks, path),
                             consumer_form(arch, cons_text, reg, cons_marks, path), _kind(reg), path)


def pair_readiness(arch: str, prod_text: str, cons_text: str, reg: str,
                   prod_marks: Tuple[Sequence[str], Sequence[str]] = ((), ()),
                   cons_marks: Tuple[Sequence[str], Sequence[str]] = ((), ()),
                   path: "LawRef" = None) -> Optional[dict]:
    """Per-pair readiness of a register read when the pair tables name every
    position it is read at: a field (issue distance, the largest and weakest
    over positions) with ``table`` / ``key`` / ``roles``; else None. The tables
    are forward's pair tables and to_dmma, units.tensor.raw_in (a warp MMA's
    sources) and units.uniform.to_umov (UMOV reading a uniform ALU result).
    ``pair_readiness_of`` answers it from the two rows' read descriptions."""
    return _dispatch(
        "pair_readiness",
        lambda: _pair_readiness_py(arch, prod_text, cons_text, reg, prod_marks, cons_marks, path),
        lambda lib: _native_pair_readiness(lib, arch, prod_text, cons_text, reg, prod_marks, cons_marks, path),
        path,
    )


def pair_readiness_of(arch: str, pf: tuple, cf: tuple, kind: str,
                      path: "LawRef" = None) -> Optional[dict]:
    """pair_readiness from read descriptions (producer_form, consumer_form) and the register's
    kind: it never sees a row's text or a register's number."""
    E = (law(path)["archs"].get(arch)) or {}
    fw = E.get("forward") or {}
    if not any(isinstance(fw.get(t), dict) for t in PAIR_TABLES + ("to_dmma",)) \
            and not isinstance(((E.get("units") or {}).get("uniform") or {}).get("to_umov"), dict):
        return None
    _p, pm, pkey, off_p, _nd = pf
    if off_p is None:
        return None
    cm, roles = cf[1], form_roles(cf)
    if not roles:
        return None
    P = form(pkey)
    best, weakest, keys, cons = None, None, [], []
    for ctx, slot, off, ur_with_r, rslot, aliases in roles:
        role = (ctx, slot, off)
        # each candidate reads the register's kind only (_kind of a kind is that kind)
        cands = _pair_candidates(fw, pm, cm, cm.split(".")[0], kind, off_p, role, ur_with_r)
        dc = _dmma_candidate(fw, pm, cm, kind, role)
        if dc is not None:
            cands.append(dc)
        uc = _umov_candidate(E, arch, pm, cm, kind, off_p, P, path)
        if uc is not None:
            cands.append(uc)
        # register operands only: a UP / UR / immediate must not shift E / SA / SB
        mc = _mma_in_candidate(E, pm, cm, kind, (ctx, rslot, off), arch, path)
        if mc is not None:
            cands.append(mc)
            # a register inside two source ranges (A2 that is also B0) is read twice; the role
            # list names one, so a register-by-register table answers every range it falls in
            for alias in aliases:
                ac = _mma_in_candidate(E, pm, cm, kind, ("D",) + alias, arch, path)
                if ac is not None:
                    cands.append(ac)
        if not cands:
            return None
        v = max(c[0] for c in cands)
        tops = [c for c in cands if c[0] == v]
        # disagreeing tables, or a bound at the value: the value is a bound
        top = min(tops, key=lambda c: _ST_RANK.get(c[1], 0))
        if len({c[0] for c in cands}) > 1:
            top = (top[0], "inferred") + top[2:]
        keys.append("%s:%s" % (top[2], top[3]))
        cons.append(contract_fields(E, _PAIR_LAW.get(top[2], lambda k: None)(top[3])))
        if weakest is None or _ST_RANK.get(top[1], 0) < _ST_RANK.get(weakest, 0):
            weakest = top[1]
        if best is None or v > best[0]:
            best = top
    v, _st, tname, key, e = best
    tb = fw.get(tname) or (((E.get("units") or {}).get("tensor") or {}).get("raw_in") if tname == "raw_in" else {}) \
        or ((E.get("units") or {}).get("uniform") if tname == "to_umov" else {}) or {}
    p = _num(dict(e, status=weakest), _prov(tb))[1]
    out = field(v, "cy", p)
    out.update(table=tname, key=key, keys=sorted(set(keys)),
               roles=["%s%dh%d" % r[:3] for r in roles])
    if _ST_RANK.get(weakest, 0) < _ST_RANK.get(e.get("status"), 0):
        out["bound_why"] = "a bound here: another spelling, or tables that disagree"
    # NVIDIA's contract from the entries; an exact edge's is contract.py pair()
    out.update(_max_contract(cons))
    return out


def umov_read(arch: str, producer: str, consumer: str = "UMOV", path: "LawRef" = None) -> Optional[dict]:
    """units.uniform.to_umov for a pair named by mnemonics (a lookup with no operands): the field
    pair_readiness gives the full pair, or None where the rule does not apply. Without operands the
    result word is unknown, so a spelling whose record timed one word of its result reads as a
    bound."""
    E = (law(path)["archs"].get(arch)) or {}
    pm, cm = (producer.split(None, 1) or [""])[0], (consumer.split(None, 1) or [""])[0]
    if not pm or not cm:
        return None
    uc = _umov_candidate(E, arch, pm, cm, "UR0", None, None, path)
    if uc is None:
        return None
    v, st, tname, key, e = uc
    out = field(v, "cy", _num(dict(e, status=st), _prov((E.get("units") or {}).get("uniform") or {}))[1])
    out.update(table=tname, key=key, keys=["%s:%s" % (tname, key)], roles=[])
    out.update(_max_contract([contract_fields(E, _PAIR_LAW[tname](key))]))
    return out


_PAIR_LAW = {"lsu_pairs": lambda k: ("forward", "lsu_pairs", k),
             "half_pairs": lambda k: ("forward", "half_pairs", k),
             "class_b_pairs": lambda k: ("forward", "class_b_pairs", k),
             "to_dmma": lambda k: ("forward", "to_dmma", "per_source", k),
             "raw_in": lambda k: ("units", "tensor", "raw_in", k),
             "to_umov": lambda k: ("units", "uniform", "to_umov")}


#: global loads the load-level law times (a generic LD reads LDG's rows, inferred)
LOAD_ROOTS = frozenset({"LDG", "LD"})
LEVELS = ("L1", "L2", "DRAM")
_LOAD_WIDTH = (("256", 32), ("128", 16), ("64", 8), ("U16", 2), ("S16", 2), ("U8", 1), ("S8", 1))


def load_width(mnemonic: str) -> int:
    """Bytes one lane of a global load reads (4 unless a width modifier says)."""
    mods = set(mnemonic.split(".")[1:])
    for m, w in _LOAD_WIDTH:
        if m in mods:
            return w
    return 4


def load_width_delta(arch: str, mnemonic: str, path: "LawRef" = None) -> int:
    """Extra LDG completion cycles over a 32-bit load, from this arch's release law.

    A caller's memory latency is the scalar baseline. Only measured width rows add to it;
    absent evidence leaves that baseline alone. Address widths and cache hints are not data widths.
    """
    if mnemonic.split(".")[0] != "LDG":
        return 0
    width = load_width(mnemonic)
    if width <= 4:
        return 0
    base = resolve(arch, "LDG", path=path).get("release") or {}
    # Native 256-bit LDG uses ENL2 and two destinations. The narrower forms have no ENL2.
    form = "LDG.ENL2.256" if width == 32 else "LDG.%d" % (8 * width)
    wide = resolve(arch, form, path=path).get("release") or {}
    if base.get("value") is None or wide.get("value") is None:
        return 0
    return max(0, int(wide["value"] - base["value"]))


def load_lines0(mnemonic: str) -> int:
    """128 B lines of a coalesced request of this form (32 lanes x width, aligned)."""
    return max(1, -(-32 * load_width(mnemonic) // 128))


def load_bypasses_l1(arch: str, mnemonic: str, path: "LawRef" = None) -> Optional[bool]:
    """True when the form never hits L1, False when it may, None when unknown."""
    sec = ((law(path)["archs"].get(arch) or {}).get("load_level")) or {}
    root, mods = mnemonic.split(".")[0], mnemonic.split(".")[1:]
    if not sec or root not in LOAD_ROOTS:
        return None
    # the forms are LDG spellings; a generic LD with the same modifiers bypasses alike
    return any(_form_match(f, "LDG", mods) for f in ((sec.get("l1_bypass") or {}).get("forms") or ()))


def _interp(points, x: float) -> Optional[float]:
    pts = sorted((float(a), float(b)) for a, b in points or ())
    if not pts:
        return None
    if x <= pts[0][0]:
        return pts[0][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return pts[-1][1]


def _load_level_py(arch: str, mnemonic: str, level: str, lines: Optional[int] = None,
                   path: "LawRef" = None) -> dict:
    """Release (cy, one warp) of a global load served from ``level`` (L1 / L2 /
    DRAM) for ``lines`` 128 B lines: L1 is the form's release, L2 / DRAM the
    ``load_level`` tables (unnamed forms draw the closest row, inferred); an
    l1_bypass form at L1 is served from L2. Without a load-level law the cache
    policy is unknown, even if a form has a measured release."""
    E = law(path)["archs"].get(arch) or {}
    sec = E.get("load_level") or {}
    root, mods = mnemonic.split(".")[0], mnemonic.split(".")[1:]
    if not sec or root not in LOAD_ROOTS or level not in LEVELS:
        return dict(UNKNOWN, unit="cy")
    served, reason = level, None
    if level == "L1" and load_bypasses_l1(arch, mnemonic, path):
        served, reason = "L2", "l1_bypass"
    lines0 = load_lines0(mnemonic)
    if served == "L1":
        out = dict(resolve(arch, mnemonic, path=path).get("release") or UNKNOWN)
    else:
        key = "LDG" + mnemonic[len(root):]
        wmods = [m for m in mods if m in ("64", "128", "256", "U16", "S16", "U8", "S8")]
        if wmods and set(mods) & POLICY_MODS:
            # a wide form with a policy modifier: the width's row, inferred
            key = "LDG." + ".".join(wmods)
        k, v = _lookup_pol(sec.get(served) or {}, key)
        if v is None:
            return dict(UNKNOWN, unit="cy", level=served)
        x, p = _num(v, _prov(sec))
        p = _policy_prov(k, "LDG" + mnemonic[len(root):], p, "the %s release was" % served)
        if root != "LDG" and p.get("status") not in (None, "unknown"):
            p = dict(p, status=_weaker_status(p.get("status"), "inferred"),
                     note="a generic LD reads LDG's %s row (%s); no cell timed LD there" % (served, k))
        out = field(x, "cy", p)
    n = lines0 if lines is None else max(1, int(lines))
    if n > lines0 and out.get("value") is not None:
        lp = ((sec.get("lines") or {}).get("latency_per_line") or {}).get(served)
        per, pp = _num(lp, _prov(sec)) if lp is not None else (None, {})
        if per is None:
            out = dict(UNKNOWN, unit="cy", note="the per-line latency at %s is not measured" % served)
        else:
            out = dict(out, value=int(round(out["value"] + per * (n - lines0))),
                       status=_weaker_status(out.get("status"), pp.get("status")) or out.get("status"))
    out["level"] = served
    out["lines"] = n
    if reason:
        out["reason"] = reason
    return out


def load_level(arch: str, mnemonic: str, level: str, lines: Optional[int] = None,
               path: "LawRef" = None) -> dict:
    """Release (cy, one warp) of a global load served from ``level`` (L1 / L2 /
    DRAM) for ``lines`` 128 B lines: L1 is the form's release, L2 / DRAM the
    ``load_level`` tables (unnamed forms draw the closest row, inferred); an
    l1_bypass form at L1 is served from L2. Without a load-level law the cache
    policy is unknown, even if a form has a measured release."""
    return _dispatch(
        "load_level",
        lambda: _load_level_py(arch, mnemonic, level, lines, path),
        lambda lib: _native_load_level(lib, arch, mnemonic, level, lines, path),
        path,
    )


def _load_busy_py(arch: str, mnemonic: str, level: str, lines: Optional[int] = None,
                  path: "LawRef" = None) -> dict:
    """LSU occupancy (cy) of one global-load request at ``level``, never below the form's busy."""
    E = law(path)["archs"].get(arch) or {}
    sec = E.get("load_level") or {}
    root = mnemonic.split(".")[0]
    base = resolve(arch, mnemonic, path=path).get("busy") or UNKNOWN
    if not sec or root not in LOAD_ROOTS or level not in LEVELS or base.get("value") is None:
        return dict(base)
    lines0 = load_lines0(mnemonic)
    n = lines0 if lines is None else max(1, int(lines))
    if level == "L1" and (n <= lines0 or load_bypasses_l1(arch, mnemonic, path)):
        if not load_bypasses_l1(arch, mnemonic, path):
            return dict(base)
        level = "L2"
    bt = (((sec.get("lines") or {}).get("busy") or {}).get(level)) or {}
    if bt.get("from"):
        bt = dict((((sec.get("lines") or {}).get("busy") or {}).get(bt["from"])) or {},
                  status=bt.get("status"), note=bt.get("note"))
    y = _interp(bt.get("points"), n)
    if y is None:
        return dict(UNKNOWN, unit="cy", note="the LSU occupancy at %s is not measured" % level)
    p = _prov(sec, bt)
    st = p.get("status")
    if n not in {int(a) for a, _b in bt.get("points") or ()} or load_width(mnemonic) != 4 or root != "LDG" \
            or (level != "L1" and set(mnemonic.split(".")[1:]) & POLICY_MODS):
        # the points were timed with plain 32-bit LDG (a policy form's L2 occupancy is drawn)
        st = _weaker_status(st, "inferred")
    out = field(max(float(base["value"]), y), "cy", dict(p, status=st))
    out["value"] = int(round(out["value"]))
    out["lines"] = n
    return out


def load_busy(arch: str, mnemonic: str, level: str, lines: Optional[int] = None,
              path: "LawRef" = None) -> dict:
    """LSU occupancy (cy) of one global-load request at ``level``, never below the form's busy."""
    return _dispatch(
        "load_busy",
        lambda: _load_busy_py(arch, mnemonic, level, lines, path),
        lambda lib: _native_load_busy(lib, arch, mnemonic, level, lines, path),
        path,
    )


ARCH_SECTIONS = ("silicon", "calibration", "issue", "forward", "predicate", "upredicate", "control",
                 "banks", "domains", "units", "pipe_map", "release", "fixed_overrides", "load_level")


def arch_sections(arch: str, path: "LawRef" = None) -> dict:
    """The arch's non-per-op sections with their ``_prov``."""
    E = law(path)["archs"].get(arch) or {}
    return {k: _copy(E.get(k)) for k in ARCH_SECTIONS}


def arch_section(arch: str, name: str, path: "LawRef" = None):
    """``arch_sections(arch)[name]`` without copying the others."""
    if name not in ARCH_SECTIONS:
        raise KeyError(f"{name!r} is not an arch section ({', '.join(ARCH_SECTIONS)})")
    E = law(path)["archs"].get(arch) or {}
    return _copy(E.get(name))


def pipe_rule(arch: str, mnemonic: str, path: "LawRef" = None) -> Tuple[int, Optional[dict]]:
    """``rule_for(entry(arch), mnemonic)`` without copying the arch entry."""
    k, r = rule_for(law(path)["archs"].get(arch), mnemonic)
    return k, (_copy(r) if r is not None else None)


# ---- One read's readiness: the silicon side of a single dependency ------------------------------
#
# raw_ready() answers one question for one register read: how many cycles after a fixed-latency
# producer issues may the consumer read the register, by what the silicon was measured to need?
# It applies the law's own rules in the order KernelScope's pipeline view does
# (lineinfo_split/pipeedges.py:_Readiness.edge), so the scheduler's hardware mode, the view and
# `kbox sass lookup` give one answer. Status says how much measurement stands behind it:
# CONFIRMED and measured are this pair's class measured on silicon; inferred is a class rule or a
# bound applied to a form or reader the measurements did not include.

#: a uniform-predicate read by these roots takes its own upredicate route; any other read is "data"
_UP_READ = {"BRA": "bra", "UISETP": "chain", "UPLOP3": "chain"}
#: the units whose ops read a fixed result the way the class law times it (pipewalk._FIXED4)
_FIXED_READ_UNITS = frozenset({"alu", "fma", "fmaheavy", "uniform"})
_RANKED = {"CONFIRMED": 3, "measured": 2, "inferred": 1}


def _read_domain(E: dict, root: str, unit: Optional[str]) -> str:
    """The forwarding domain the class law keys on (KernelScope pipemodel._domain): uniform, alu,
    fma (a class-B op counts as fma; the class-B bound covers its steering), or none."""
    if unit == "uniform":
        return "uniform"
    dm = E.get("domains") or {}
    if root in (dm.get("class_b") or ()) or root in (dm.get("fma") or ()):
        return "fma"
    if root in (dm.get("alu") or ()) or unit == "alu":
        return "alu"
    return "fma" if unit in ("fma", "fmaheavy") else "none"


def _units_of(r: dict) -> List[str]:
    """The units an op's timing walks on (a pipe_control entry's pre-control label first)."""
    tu = r.get("timing_units")
    if isinstance(tu, list):
        return list(tu)
    u = (r.get("units") or {}).get("value") if isinstance(r.get("units"), dict) else None
    return list(u) if isinstance(u, (list, tuple)) else []


def _fval(f) -> Optional[int]:
    v = f.get("value") if isinstance(f, dict) else None
    return v if isinstance(v, int) and not isinstance(v, bool) else None


def _is_form_of(form: str, root: str, mods: Sequence[str]) -> bool:
    """``form`` names ``root`` and its modifiers appear in ``mods`` in order (pipemodel._is_form)."""
    fp = form.split(".")
    it = iter(mods)
    return fp[0] == root and all(any(m == w for m in it) for w in fp[1:])


def _ready(value: Optional[int], status: Optional[str], rule: str, reason: Optional[str] = None,
           prov: Optional[dict] = None, route_unmeasured: bool = False) -> Optional[dict]:
    if value is None or value < 0:
        return None
    out = field(value, "cy", dict(prov or {}, status=status or "unknown"))
    out.update(rule=rule, reason=reason, route_unmeasured=route_unmeasured)
    return out


def _raw_ready_py(arch: str, prod_text: str, cons_text: str, reg: str, guard: bool = False,
                  path: "LawRef" = None,
                  prod_marks: Tuple[Sequence[str], Sequence[str]] = ((), ()),
                  cons_marks: Tuple[Sequence[str], Sequence[str]] = ((), ())) -> Optional[dict]:
    """The silicon spacing one read needs: ``prod_text`` writes ``reg`` and ``cons_text`` reads it
    (``guard``: as its @-guard). A field ``{value, unit, status, source, note, rule, reason}`` in
    cycles from the producer's issue to the consumer's, a sum of stall fields; None when the
    producer is not fixed latency (its reader waits on a scoreboard instead) or the law names no
    value for this read.

    ``rule`` names the law item that set the value: a pair table entry ("pair:<table>:<key>",
    "pair:to_umov:UMOV" for UMOV reading a uniform ALU result), the
    forwarding class ("raw_same", "raw_cross", "raw_far"), a bound ("class_b_bound", "wide_bound",
    "wide_producer"), an MMA result half ("raw_d0", "raw_d1"), or a predicate route ("pred_data",
    "pred_guard", "guard_read", "upred_<route>"). ``reason`` says why a value is only inferred.
    ``route_unmeasured`` is True when no measurement timed this kind of reader (a later bound
    may have raised the value, but the reader's own route is still a class guess)."""
    if not reg:
        return None
    return raw_ready_of(arch, producer_form(arch, prod_text, reg, prod_marks, path),
                        consumer_form(arch, cons_text, reg, cons_marks, path), _kind(reg), guard,
                        path)


def raw_ready(arch: str, prod_text: str, cons_text: str, reg: str, guard: bool = False,
              path: "LawRef" = None,
              prod_marks: Tuple[Sequence[str], Sequence[str]] = ((), ()),
              cons_marks: Tuple[Sequence[str], Sequence[str]] = ((), ())) -> Optional[dict]:
    """The silicon spacing one read needs: ``prod_text`` writes ``reg`` and ``cons_text`` reads it
    (``guard``: as its @-guard). A field ``{value, unit, status, source, note, rule, reason}`` in
    cycles from the producer's issue to the consumer's, a sum of stall fields; None when the
    producer is not fixed latency (its reader waits on a scoreboard instead) or the law names no
    value for this read."""
    return _dispatch(
        "raw_ready",
        lambda: _raw_ready_py(arch, prod_text, cons_text, reg, guard, path, prod_marks, cons_marks),
        lambda lib: _native_raw_ready(lib, arch, prod_text, cons_text, reg, guard, path,
                                      prod_marks, cons_marks),
        path,
    )


def raw_ready_of(arch: str, pf: tuple, cf: tuple, kind: str, guard: bool = False,
                 path: "LawRef" = None) -> Optional[dict]:
    """raw_ready from the two rows' read descriptions (producer_form, consumer_form) and the
    register's kind. It never sees a row's text or a register's number, so two reads with equal
    descriptions get equal answers."""
    E = law(path)["archs"].get(arch)
    if not E:
        return None
    _p, pmn, pkey, off, ndests = pf
    cmn = cf[1]
    if not pmn or not cmn:
        return None
    proot, *pmods = pmn.split(".")
    croot, *cmods = cmn.split(".")
    P = form(pkey)
    if not P.get("fixed"):
        return None
    if kind == "UP":
        return _ready_upred(E, arch, pmn, croot, cmods, guard, path)
    if kind == "P":
        return _ready_pred(E, arch, pmn, cmn, proot, pmods, croot, cmods, guard, path)
    if proot in MMA_ROOTS:
        # a warp MMA's result lands by row-half: its upper registers come later
        if off is None:
            return None
        width = 4 if ndests <= 1 else ndests
        name_ = "raw_d1" if off >= max(1, width // 2) else "raw_d0"
        f = P.get(name_) or {}
        return _ready(_fval(f), f.get("status"), name_, None, f)
    if not guard:
        try:
            pr = pair_readiness_of(arch, pf, cf, kind, path)
        except Exception:      # an unparsable pair: the class rule decides
            pr = None
        if isinstance(pr, dict) and _fval(pr) is not None:
            st = pr.get("status")
            return _ready(pr["value"], st, "pair:%s:%s" % (pr.get("table"), pr.get("key")),
                          "pair_inferred" if st == "inferred" else None, pr)
    return _ready_fixed(E, arch, P, proot, pmods, form(cf[2]), cmn, croot, cmods, kind, guard, path)


def _ready_fixed(E, arch, P, proot, pmods, C, cmn, croot, cmods, kind, guard, path):
    """An R or UR read by the forwarding class, the far rule and the class-B / 64-bit bounds.
    ``C``: the consumer's resolve() answer (law_form)."""
    cu = set(_units_of(C))
    far = P.get("far") or {}
    on_fixed = bool(_FIXED_READ_UNITS & cu)
    far_unit = bool(far) and ((far.get("when") == "xu" and "xu" in cu) or
                              (far.get("when") == "variable" and not on_fixed))
    fw = E.get("forward") or {}
    cb_bound = _fval(fw.get("class_b_bound")) if isinstance(fw.get("class_b_bound"), dict) \
        else fw.get("class_b_bound")
    wide_bound = _fval(fw.get("wide_bound")) if isinstance(fw.get("wide_bound"), dict) \
        else fw.get("wide_bound")
    class_b = set((E.get("domains") or {}).get("class_b") or ())
    lat, latx = _fval(P.get("raw_same")), _fval(P.get("raw_cross"))
    pw, cw = set(pmods), set(cmods)
    wide = bool(_WIDE & pw)
    if far_unit:
        f = P.get("raw_far") or {}
        v = _fval(f)
        if v is None or not (cu or croot in (far.get("measured") or ())):
            return None
        prods = far.get("producers") or ()
        c_ok = croot in (far.get("measured") or ())
        p_ok = not prods or any(_is_form_of(x, proot, pmods) for x in prods)
        # an unmeasured reader is a route the measurements never timed; an unmeasured
        # producer is another member of a measured class
        rule, reason = "raw_far", (None if c_ok and p_ok else
                                   "far_consumer_unmeasured" if not c_ok else
                                   "far_producer_unmeasured")
        if kind == "R":
            if {"WIDE", "HI"} & pw:
                v, rule, reason = max(v, lat or -1, latx or -1), "wide_producer", "wide_producer"
            if (proot in class_b or croot in class_b) and isinstance(cb_bound, int):
                v, rule, reason = max(v, cb_bound), "class_b_bound", "class_b_bound"
            if (wide or _WIDE & cw) and isinstance(wide_bound, int):
                v, rule, reason = max(v, wide_bound), "wide_bound", "wide_bound"
        return _ready(v, f.get("status") if reason is None else "inferred", rule, reason, f,
                      route_unmeasured=not c_ok)
    pu = (_units_of(P) or [None])[0]
    if kind == "UR":
        same = _read_domain(E, croot, (list(cu) or [None])[0] if len(cu) == 1 else
                            ("uniform" if "uniform" in cu else next(iter(sorted(cu)), None))) == "uniform"
    else:
        dp = _read_domain(E, proot, pu)
        dc = _read_domain(E, croot, (_units_of(C) or [None])[0])
        same = dp == dc and dp != "none"
    name_ = "raw_same" if same else "raw_cross"
    f = P.get(name_) or {}
    v = _fval(f)
    if v is None:
        return None
    rule = name_
    route_unmeasured = not on_fixed or (guard and kind == "UR")
    reason = "consumer_unmeasured" if route_unmeasured else None
    if kind == "R":
        if {"WIDE", "HI"} & cw:
            reason = "wide_consumer"
        if {"WIDE", "HI"} & pw:
            v, rule, reason = max(v, lat or -1, latx or -1), "wide_producer", "wide_producer"
        if (proot in class_b or croot in class_b) and isinstance(cb_bound, int):
            v, rule, reason = max(v, cb_bound), "class_b_bound", "class_b_bound"
        if (wide or _WIDE & cw) and isinstance(wide_bound, int):
            if reason is None or wide_bound >= v:
                rule, reason = "wide_bound", "wide_bound"
            v = max(v, wide_bound)
    return _ready(v, f.get("status") if reason is None else "inferred", rule, reason, f,
                  route_unmeasured=route_unmeasured)


def _ready_pred(E, arch, pmn, cmn, proot, pmods, croot, cmods, guard, path):
    """A predicate result read as a guard (early sampling) or as data."""
    pr = E.get("predicate") or {}
    if not pr:
        return None
    wide = bool(_WIDE & set(pmods))
    as_guard = guard or croot in (pr.get("guard_readers") or ())
    if as_guard and not guard:
        # a guard reader's predicate operand (VOTE, BRA, ...): the reader's own measured row
        g = guard_read(arch, cmn, pmn, path)
        return _ready(_fval(g), (g or {}).get("status"), "guard_read", (g or {}).get("reason"), g,
                      route_unmeasured=(g or {}).get("reason") == "guard_reader_unmeasured")
    sec_st = (pr.get("_prov") or {}).get("status")
    key = ("guard" if as_guard else "data") + ("64" if wide else "")
    x = pr.get(key)
    v = x.get("value") if isinstance(x, dict) else x
    st = (x.get("status") if isinstance(x, dict) else None) or sec_st
    if not isinstance(v, int):
        return None
    rule, reason = ("pred_guard" if as_guard else "pred_data"), None
    if not as_guard:
        ist = pr.get("_item_status") or {}
        pst = (pr.get("_pairs_prov") or {}).get("status") or st
        mine, keys = producer_pairs(pr, pmn)
        mine = {} if wide else mine
        pk, pp = _best_form_of(mine, croot, cmods)
        ck, cp = _best_form_of(pr.get("data_pairs") or {}, croot, cmods)
        if pp is not None:
            v, st = pp, _weaker_status(pst, (ist.get("data_producer_pairs") or {}).get(keys[pk]))
            rule = "pred_data_producer_pair"
        elif cp is not None:
            v, st = cp[1 if wide else 0], _weaker_status(pst, (ist.get("data_pairs") or {}).get(ck))
            rule = "pred_data_pair"
        else:
            st, reason = "inferred", "pred_data_pairs"
    # a producer-specific pair was measured with this producer: its own status stands
    ps = None if rule == "pred_data_producer_pair" else producer_status(pr, proot, pmods)
    if ps == "inferred":
        st, reason = "inferred", reason or "pred_producer_unmeasured"
    elif ps is not None and reason is None:
        st = _weaker_status(st, ps)
    prov = _prov(pr)
    if rule in ("pred_data_pair", "pred_data_producer_pair") and isinstance(pr.get("_pairs_prov"), dict):
        # a pair table's answer cites the tables' records, not the section's guard rounds
        tp = pr["_pairs_prov"]
        prov = dict(prov, source=tp.get("source") or prov.get("source"),
                    note=tp.get("note") or pr.get("_pairs_note") or prov.get("note"))
    return _ready(v, st, rule, reason, prov)


def _best_form_of(table: dict, root: str, mods: Sequence[str]):
    """The table's most specific key naming ``root`` with modifiers ``mods`` (pipemodel._best_form)."""
    best, bk, bv = -1, None, None
    for k, x in (table or {}).items():
        if not k.startswith("_") and _is_form_of(k, root, mods) and len(k.split(".")) > best:
            best, bk, bv = len(k.split(".")), k, x
    return bk, bv


def _ready_upred(E, arch, pmn, croot, cmods, guard, path):
    """A uniform-predicate result read as a guard, a branch condition, a chain input or data."""
    up = E.get("upredicate")
    if not isinstance(up, dict):
        return None
    q = upred_result(arch, pmn, path)
    route = "guard" if guard else _UP_READ.get(croot, "data")
    f = q.get(route) or {}
    v, st, reason = _fval(f), f.get("status"), None
    cons = (up.get("consumers") or {}).get(route)
    unmeasured = bool(cons) and not any(_is_form_of(c, croot, cmods) for c in cons)
    if unmeasured:
        st, reason = "inferred", "upred_consumer_unmeasured"
    elif st == "inferred":
        reason = "upred_producer_unmeasured"
    return _ready(v, st, "upred_" + route, reason, f, route_unmeasured=unmeasured)


# ---- Native libtiming acceleration & shadow parity -------------------------------------------

_NATIVE_MOD_CACHE = [None]
_NATIVE_LIB_CACHE = [None]
_SHADOW_TLS = threading.local()
_ORIG_HOOKS = (catalog, _identity, identical, identical_for, law, law_from_bytes)
_ORIG_RSI_NOTE = getattr(_rsi_identity, "note", None)
_EMPTY_DONORS: Tuple[str, ...] = ()


class _Refused(Exception):
    """libtiming declined a call: an input it does not read exactly as Python does (an integer beyond 64 bits, a
    protocol-0 pickle, a malformed nested states string), or any error of its own. The call is then answered in
    Python, so a person sees Python's answer or Python's error text, never libtiming's."""


def _tls_bufs(ct):
    b = getattr(_SHADOW_TLS, "bufs", None)
    if b is None:
        dbuf = ct.create_string_buffer(64)
        dbuf2 = ct.create_string_buffer(64)
        dlen = ct.c_size_t()
        dlen2 = ct.c_size_t()
        ptr = ct.POINTER(ct.c_uint8)()
        n = ct.c_size_t()
        cap = ct.c_size_t()
        b = (
            dbuf, dlen, ct.byref(dlen),
            dbuf2, dlen2, ct.byref(dlen2),
            ptr, n, cap,
            ct.byref(ptr), ct.byref(n), ct.byref(cap),
            ct.string_at,
        )
        _SHADOW_TLS.bufs = b
    return b


class _SelfProxy:
    _ns = globals()

    def __getattr__(self, name: str):
        try:
            return globals()[name]
        except KeyError as e:
            raise AttributeError(name) from e


_SELF_MOD = _SelfProxy()


def _native_mod():
    """_timing_native.py, loaded once, or None where it is not beside this file: a copy of the timing files may leave
    it out (KernelBox's overlay does), and timing then stays on Python (_native_lib)."""
    if _NATIVE_MOD_CACHE[0] is None:
        src = os.path.join(HERE, "_timing_native.py")
        if not os.path.isfile(src):
            _NATIVE_MOD_CACHE[0] = False
        else:
            import importlib.util
            spec = importlib.util.spec_from_file_location("_sass_isa_timing_native", src)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _NATIVE_MOD_CACHE[0] = mod
    return _NATIVE_MOD_CACHE[0] or None


def native_library():
    """(libtiming, None) where the default answers with it, or (None, why it answers in Python instead). It is what
    scripts/native_libs.py checks, as every route that builds the native libraries does."""
    nt = _native_mod()
    if nt is None:
        return None, f"there is no _timing_native.py beside {__file__}"
    return nt.library(_SELF_MOD)


def _native_lib(mode_: str):
    """(_timing_native, libtiming) for one call in TIMING_NATIVE mode ``mode_`` (not "0"), or (None, None) to stay on
    Python. auto, the default, answers with libtiming wherever it loads, since a bench showed it
    faster than Python, and with Python where it does not: a copy of the timing files without
    _timing_native.py (KernelBox's overlay), a library that is missing or stale, or a patched BAKED constant. Every
    route that builds the native libraries builds libtiming too, and its check (scripts/native_libs.py) names one
    that does not load. 1 and the shadow modes refuse where it cannot load."""
    if mode_ == "auto":
        lib = native_library()[0]
        return (_native_mod(), lib) if lib is not None else (None, None)
    nt = _native_mod()
    if nt is None:
        raise RuntimeError(f"TIMING_NATIVE={mode_}: there is no _timing_native.py beside {__file__}, so libtiming "
                           "cannot load (unset TIMING_NATIVE or set it to 0 for Python)")
    if mode_ not in ("1", "shadow", "shadow-strict"):
        if nt.mode() in ("0", "auto"):  # raises Unusable, naming a bad value
            return None, None
    return nt, nt.strict_library(_SELF_MOD)


def _native_paths(path: "LawRef", root: Optional[str] = None) -> Tuple[str, str, bytes, bytes]:
    """(law path, base dir, and both as bytes) for a native call, read from LAW_PATH and HERE at call time
    as the Python routes read them, so a patched law or tree reaches libtiming too."""
    lp = path or LAW_PATH
    base = root or os.path.dirname(HERE)
    return lp, base, lp.encode("utf-8"), base.encode("utf-8")


def _native_may_keep() -> bool:
    """Whether libtiming may answer here: its store keeps every answer, row text included, for the life of the
    process, which only a process-wide memo may do (_memo_store), so a request that keeps nothing is answered
    in Python."""
    return _memo_store("resolve", _RESOLVE_MEMO) is _RESOLVE_MEMO


def _hooks_unpatched() -> bool:
    return (
        catalog is _ORIG_HOOKS[0]
        and _identity is _ORIG_HOOKS[1]
        and identical is _ORIG_HOOKS[2]
        and identical_for is _ORIG_HOOKS[3]
        and law is _ORIG_HOOKS[4]
        and law_from_bytes is _ORIG_HOOKS[5]
    )


def _note_file(p: str) -> None:
    if _rsi_identity is None:
        return
    if os.path.exists(p):
        _rsi_identity.note(p)
    else:
        _rsi_identity.note_absent(p)


def _note_native_reads(law_path: str, base: str, arch: str, donors: Sequence[str] = (),
                       need_cat: bool = True, need_idn: bool = True, need_rw: bool = False) -> None:
    # with no reading block open, note() records nothing, so the files are not even looked for: each look is a stat,
    # four of which cost more than a memoized answer does
    if _rsi_identity is None or not _rsi_identity.reading_open():
        return
    _note_file(law_path)
    if need_cat:
        _note_file(os.path.join(base, "schemas", arch, "pipes.json"))
    if need_idn:
        _note_file(os.path.join(base, "timing", "identical.json"))
    for d in donors:
        if d:
            _note_file(os.path.join(base, "schemas", d, "pipes.json"))
    if need_rw:
        _note_file(os.path.join(base, "schemas", arch, "rw_annotations.json"))


def _donor_read(dbuf, dlen) -> Tuple[str, ...]:
    """The donor a native call wrote into a donor buffer, in the form _note_native_reads takes."""
    return (dbuf.raw[:dlen.value].decode("utf-8"),) if dlen.value else _EMPTY_DONORS


def _unpack_native_call(lib, rc: int, ptr, n, cap):
    # ptr, n and cap may be this thread's buffers (_tls_bufs), which a call that panicked (rc -1) never writes, so
    # only a buffer this call wrote is read: cap is non-zero only after a write and is zeroed with n after each
    # free, so an earlier call's freed bytes are never read
    raw = b""
    if ptr and cap.value:
        try:
            raw = lib._ctypes.string_at(ptr, n.value)
        finally:
            lib.timing_free(ptr, n, cap)
            n.value = cap.value = 0
    if rc == 0:
        return marshal.loads(raw)
    if rc == 2:
        return None
    # a missing file (1), a law, JSON or I/O error (3, 4, 5) or a panic (-1): Python answers instead (_dispatch)
    raise _Refused(f"libtiming rc={rc}: {raw.decode('utf-8', errors='replace')}")


def _pack_marks(marks: Tuple[Sequence[str], Sequence[str]]) -> Tuple[bytes, bytes]:
    w = "\x00".join(marks[0]).encode("utf-8") if marks and marks[0] else b""
    r = "\x00".join(marks[1]).encode("utf-8") if marks and marks[1] else b""
    return w, r


def _native_resolve(lib, arch: str, mnemonic: str, text: Optional[str], path: "LawRef", root: Optional[str]):
    lp, base, lpb, bb = _native_paths(path, root)
    ab, mb = arch.encode("utf-8"), mnemonic.encode("utf-8")
    tb = text.encode("utf-8") if text is not None else None
    tl = len(tb) if tb is not None else 0
    dbuf, dlen, dlen_p, _, _, _, ptr, n, cap, ptr_p, n_p, cap_p, _ = _tls_bufs(lib._ctypes)
    ids = (lib._ctypes.c_int64 * 17)()
    rc = lib.timing_resolve_packed(
        lpb, len(lpb), bb, len(bb), ab, len(ab), mb, len(mb), tb, tl, int(_RACY_NS),
        dbuf, 64, dlen_p, ids, ptr_p, n_p, cap_p,
    )
    ans = _unpack_native_call(lib, rc, ptr, n, cap)
    _SHADOW_TLS.resolve_read = _resolve_read(ids)
    _note_native_reads(lp, base, arch, _donor_read(dbuf, dlen))
    return ans


def _resolve_read(ids) -> Optional[tuple]:
    """The identities (_key's mtime_ns, size, ino, ctime_ns, each as a signed 64-bit value) of the law, the arch's
    catalog, identical.json and the donor's catalog that a libtiming resolve read, written by that same call (lib.rs
    write_idents): None for a file it did not read, or None as a whole when one of them was read while it changed."""
    if ids[0] != 1:
        return None
    return tuple(None if ids[i + 1] == -1 else tuple(ids[i:i + 4]) for i in range(1, 17, 4))


def _as_read(files: tuple) -> tuple:
    """The identities a resolve memo key names (_resolve_inputs' files), in _resolve_read's form."""
    idents = [tuple(v - (1 << 64) if v >= 1 << 63 else v for v in i) for i in (files[1],) + files[4::2]]
    return tuple(idents + [None] * (4 - len(idents)))


def _native_pair_readiness(lib, arch: str, prod_text: str, cons_text: str, reg: str,
                           prod_marks, cons_marks, path: "LawRef"):
    lp, base, lpb, bb = _native_paths(path)
    pw, pr = _pack_marks(prod_marks)
    cw, cr = _pack_marks(cons_marks)
    ab = arch.encode("utf-8")
    pb, cb, rb = prod_text.encode("utf-8"), cons_text.encode("utf-8"), reg.encode("utf-8")
    dbuf, dlen, dlen_p, _, _, _, ptr, n, cap, ptr_p, n_p, cap_p, _ = _tls_bufs(lib._ctypes)
    rc = lib.timing_pair_readiness(
        lpb, len(lpb), bb, len(bb), ab, len(ab), pb, len(pb), cb, len(cb), rb, len(rb),
        pw, len(pw), pr, len(pr), cw, len(cw), cr, len(cr),
        dbuf, 64, dlen_p, ptr_p, n_p, cap_p,
    )
    ans = _unpack_native_call(lib, rc, ptr, n, cap)
    _note_native_reads(lp, base, arch, _donor_read(dbuf, dlen), need_rw=True)
    return ans


def _native_raw_ready(lib, arch: str, prod_text: str, cons_text: str, reg: str, guard: bool,
                      path: "LawRef", prod_marks, cons_marks):
    lp, base, lpb, bb = _native_paths(path)
    pw, pr = _pack_marks(prod_marks)
    cw, cr = _pack_marks(cons_marks)
    ab = arch.encode("utf-8")
    pb, cb, rb = prod_text.encode("utf-8"), cons_text.encode("utf-8"), reg.encode("utf-8")
    d1, d1l, d1l_p, d2, d2l, d2l_p, ptr, n, cap, ptr_p, n_p, cap_p, _ = _tls_bufs(lib._ctypes)
    rc = lib.timing_raw_ready_packed(
        lpb, len(lpb), bb, len(bb), ab, len(ab), pb, len(pb), cb, len(cb), rb, len(rb),
        1 if guard else 0, pw, len(pw), pr, len(pr), cw, len(cw), cr, len(cr),
        d1, 64, d1l_p, d2, 64, d2l_p, ptr_p, n_p, cap_p,
    )
    ans = _unpack_native_call(lib, rc, ptr, n, cap)
    if d1l.value or d2l.value:
        donors = (
            d1.raw[:d1l.value].decode("utf-8") if d1l.value else "",
            d2.raw[:d2l.value].decode("utf-8") if d2l.value else "",
        )
    else:
        donors = _EMPTY_DONORS
    _note_native_reads(lp, base, arch, donors, need_rw=True)
    return ans


def _native_guard_read(lib, arch: str, consumer: str, producer: str, path: "LawRef"):
    lp, base, lpb, bb = _native_paths(path)
    ab, cb, pb = arch.encode("utf-8"), consumer.encode("utf-8"), producer.encode("utf-8")
    dbuf, dlen, dlen_p, _, _, _, ptr, n, cap, ptr_p, n_p, cap_p, _ = _tls_bufs(lib._ctypes)
    rc = lib.timing_guard_read_packed(
        lpb, len(lpb), bb, len(bb), ab, len(ab), cb, len(cb), pb, len(pb), dbuf, 64, dlen_p, ptr_p, n_p, cap_p,
    )
    ans = _unpack_native_call(lib, rc, ptr, n, cap)
    _note_native_reads(lp, base, arch, _donor_read(dbuf, dlen))
    return ans


def _native_pred_result(lib, arch: str, mnemonic: str, path: "LawRef"):
    lp, base, lpb, bb = _native_paths(path)
    ab, mb = arch.encode("utf-8"), mnemonic.encode("utf-8")
    dbuf, dlen, dlen_p, _, _, _, ptr, n, cap, ptr_p, n_p, cap_p, _ = _tls_bufs(lib._ctypes)
    rc = lib.timing_pred_result_packed(
        lpb, len(lpb), bb, len(bb), ab, len(ab), mb, len(mb), dbuf, 64, dlen_p, ptr_p, n_p, cap_p,
    )
    ans = _unpack_native_call(lib, rc, ptr, n, cap)
    _note_native_reads(lp, base, arch, _donor_read(dbuf, dlen))
    return ans


def _native_upred_result(lib, arch: str, mnemonic: str, path: "LawRef"):
    lp, base, lpb, _ = _native_paths(path)
    ab, mb = arch.encode("utf-8"), mnemonic.encode("utf-8")
    _, _, _, _, _, _, ptr, n, cap, ptr_p, n_p, cap_p, _ = _tls_bufs(lib._ctypes)
    rc = lib.timing_upred_result_packed(lpb, len(lpb), ab, len(ab), mb, len(mb), ptr_p, n_p, cap_p)
    ans = _unpack_native_call(lib, rc, ptr, n, cap)
    _note_native_reads(lp, base, arch, need_cat=False, need_idn=False)
    return ans


def _native_mma_in(lib, arch: str, mnemonic: str, path: "LawRef"):
    lp, base, lpb, bb = _native_paths(path)
    ab, mb = arch.encode("utf-8"), mnemonic.encode("utf-8")
    dbuf, dlen, dlen_p, _, _, _, ptr, n, cap, ptr_p, n_p, cap_p, _ = _tls_bufs(lib._ctypes)
    rc = lib.timing_mma_in_packed(
        lpb, len(lpb), bb, len(bb), ab, len(ab), mb, len(mb), dbuf, 64, dlen_p, ptr_p, n_p, cap_p,
    )
    ans = _unpack_native_call(lib, rc, ptr, n, cap)
    _note_native_reads(lp, base, arch, _donor_read(dbuf, dlen), need_rw=True)
    return ans


def _native_load_call(lib, fn, arch: str, mnemonic: str, level: str, lines: Optional[int], path: "LawRef"):
    lp, base, lpb, bb = _native_paths(path)
    ab, mb, lvb = arch.encode("utf-8"), mnemonic.encode("utf-8"), level.encode("utf-8")
    li = -1 if lines is None else max(1, int(lines))
    if li >= 1 << 63:   # ctypes cuts an int to 64 bits without raising, so Python answers one past them
        raise _Refused(f"lines={li} does not fit 64 bits")
    dbuf, dlen, dlen_p, _, _, _, ptr, n, cap, ptr_p, n_p, cap_p, _ = _tls_bufs(lib._ctypes)
    rc = fn(
        lpb, len(lpb), bb, len(bb), ab, len(ab), mb, len(mb), lvb, len(lvb), li, dbuf, 64, dlen_p, ptr_p, n_p, cap_p,
    )
    ans = _unpack_native_call(lib, rc, ptr, n, cap)
    _note_native_reads(lp, base, arch, _donor_read(dbuf, dlen))
    return ans


def _native_load_level(lib, arch: str, mnemonic: str, level: str, lines: Optional[int], path: "LawRef"):
    return _native_load_call(lib, lib.timing_load_level_packed, arch, mnemonic, level, lines, path)


def _native_load_busy(lib, arch: str, mnemonic: str, level: str, lines: Optional[int], path: "LawRef"):
    return _native_load_call(lib, lib.timing_load_busy_packed, arch, mnemonic, level, lines, path)


def _run_py_isolated(py_fn):
    prev = getattr(_SHADOW_TLS, "in_py", False)
    _SHADOW_TLS.in_py = True
    try:
        return py_fn()
    finally:
        _SHADOW_TLS.in_py = prev


def _call_native(nt, fn):
    """fn() under libtiming's lock. Any failure on the way in or out is a refusal, so Python answers: an argument
    libtiming cannot take (a path that is not a str, a lone surrogate, a ``lines`` that is not a number or does not
    fit 64 bits, a helper that raises) as much as an answer it declined."""
    with nt.CALL_LOCK:
        try:
            return fn()
        except _Refused:
            raise
        except Exception as e:  # noqa: BLE001
            raise _Refused(f"libtiming could not be called: {e!r}") from e


def _shadow_differs(mode_: str, msg: str) -> None:
    """A difference between libtiming and Python that a shadow mode found: shadow-strict raises, shadow says it."""
    if mode_ == "shadow-strict":
        raise AssertionError(msg)
    print(msg, file=sys.stderr)


def _shadow_compare(mode_: str, site: str, nt, native, py_fn):
    """A shadow mode's call: both paths answer, and Python's answer (or error) is the one returned. libtiming
    differs when it answers otherwise, answers where Python raises, or refuses where Python answers (on the shipped
    law and catalogs it never refuses, so shadow-strict keeps proving that every call was answered natively). A
    refusal where Python raises too is no difference: outside the shadow modes the error is Python's as well."""
    nat_res, refused = None, None
    try:
        nat_res = native()
    except _Refused as e:
        refused = e
    py_res, py_err = None, None
    try:
        py_res = _run_py_isolated(py_fn)
    except Exception as e:  # noqa: BLE001
        py_err = e
    if refused is not None:
        if py_err is None:
            _shadow_differs(mode_, f"TIMING_NATIVE={mode_} ({site}): libtiming refused where Python answers: {refused}")
    elif py_err is not None:
        _shadow_differs(mode_, f"TIMING_NATIVE={mode_} ({site}): libtiming answered {nat_res!r} where Python "
                               f"raised {py_err!r}")
    elif not nt.values_equal(nat_res, py_res):
        _shadow_differs(mode_, f"TIMING_NATIVE={mode_} ({site}): value mismatch:\n  rust={nat_res!r}\n  py={py_res!r}")
    if py_err is not None:
        raise py_err
    return py_res


def _dispatch(site: str, py_fn, nat_fn, path: "LawRef", memo=None):
    """One answer from Python (py_fn) or from libtiming (nat_fn), as TIMING_NATIVE asks. A refusal from libtiming is
    answered in Python. ``memo``, for resolve, is Python's memo wrapped around a computation, so that a memo hit
    never calls into libtiming, where a ctypes round trip costs more than the hit."""
    if getattr(_SHADOW_TLS, "in_py", False) or isinstance(path, dict) or not _hooks_unpatched():
        return py_fn()
    m = (os.environ.get("TIMING_NATIVE") or "").strip().lower() or "auto"
    if m == "0":
        return py_fn()
    nt, lib = _native_lib(m)
    if lib is None or not _native_may_keep():
        return py_fn()
    _NATIVE_LIB_CACHE[0] = lib

    def native():
        return _call_native(nt, lambda: nat_fn(lib))

    if m in ("shadow", "shadow-strict"):
        return _shadow_compare(m, site, nt, native, py_fn)
    try:
        return native() if memo is None else memo(native)
    except _Refused:
        return py_fn()



_RELEASE_LEVELS = {('sm_120a', 'LDG.64'): 'L1', ('sm_120a', 'LDG.128'): 'L1', ('sm_120a', 'LDL'): 'L1', ('sm_120a', 'LDG.STRONG.GPU'): 'L2', ('sm_120a', 'LDG.STRONG.SYS'): 'L2', ('sm_120a', 'LDG.NA'): 'L2', ('sm_120a', 'LDG.128.STRONG.GPU'): 'L2', ('sm_120a', 'LDG.CONSTANT'): 'L1', ('sm_120a', 'LDG.EF'): 'L1', ('sm_120a', 'LDG.LTC128B'): 'L1', ('sm_120a', 'LDG.64.CONSTANT'): 'L1', ('sm_120a', 'ATOMG.ADD.STRONG.GPU'): 'L2', ('sm_120a', 'ATOMG.ADD.64.STRONG.GPU'): 'L2', ('sm_120a', 'ATOM.ADD.STRONG.GPU'): 'L2', ('sm_103a', 'LDG.64'): 'L1', ('sm_103a', 'LDG.128'): 'L1', ('sm_103a', 'LDG.STRONG.GPU'): 'L2'}


def release_level(arch, mnemonic):
    """Return the cache level for the same canonical key used by resolve."""
    values = ((entry(arch) or {}).get("release") or {}).get("values") or {}
    key, _ = _lookup_pol(values, mnemonic)
    return _RELEASE_LEVELS.get((arch, key))
