"""SM pipeline view model (docs/PIPELINE_VIEW.md): a columnar issue timeline for one
straight-line SASS listing. The timing law owns pipes, occupancy and releases; what it does not
know is -1, a labelled estimate or a lower bound, and the row says which."""
from __future__ import annotations

import bisect
import hashlib
import json
import math
import os
import re
import threading
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from rsi_core import forksafe
from rsi_core.ctrl import BARRIER_NONE, CTRL_FIELDS
from rsi_core.sass_text import may_fall_through

from . import pipebank, pipecells
from .sasstext import base_opcode

SCHEMA = "kernelscope/sass_pipe@1"

UNITS = ("fmaheavy", "fma", "alu", "uniform", "xu", "fp64", "tensor", "lsu",
         "adu", "cbu", "tex", "misc", "tma",
         # NCU attributes no pipe: the resolver gives it no rate, so the walk draws it and never holds it
         "control")
_UNIT_IX = {name: k for k, name in enumerate(UNITS)}

_STALL, _YIELD, _WBAR, _RBAR, _WAIT, _REUSE = (
    CTRL_FIELDS[k] for k in ("stall", "yield", "wbar", "rbar", "wait", "reuse"))
NO_BAR = BARRIER_NONE

# A per-SMSP warp-instruction busy this many cycles issues lanes 0-15, then 16-31 (NVIDIA's
# documented half-warp pair; silicon measured the occupancy, not the lane order).
HALF_BUSY = 2
HALF_UNITS = frozenset({"alu", "fma", "fmaheavy", "fp64"})
_PER_SMSP = "cy/op/SMSP"
D_NONE, D_ALU, D_FMA, D_UNIFORM = 0, 1, 2, 3
B_START, B_GAP, B_BARRIER, B_UNIT, B_BANK, B_CONTROL = 0, 1, 2, 3, 4, 5
S_NONE, S_LAW, S_TABLE, S_CATALOG, S_MEM = 0, 1, 2, 3, 4
F_INSN, F_EST, F_STALL0, F_UNKNOWN_UNIT, F_CLASSB, F_FIXED = 1, 2, 4, 8, 16, 32
F_INHERITED, F_REL_UNKNOWN, F_WAIT_UNKNOWN, F_RREL_BOUND = 64, 128, 256, 512
F_LOWER, F_T_EST, F_WAIT_UNSEEN, F_UNREACHABLE = 1024, 2048, 4096, 8192
# 16384 was F_MEM_STRIDE of the removed memory-level model; never reuse the bit, old replies carry it.
F_UNIT_CATALOG, F_BELOW_CONTRACT, F_BELOW_OBSERVED = 32768, 65536, 131072
F_SWITCH, F_GUARD_OFF, F_FIXED_CLASS = 262144, 524288, 1048576
_INDIRECT = re.compile(r"\b(?:BRX|JMX)U?\b|\bCALL\.ABS\b")
# Global loads use the request's scalar baseline; LDG also pays the law's width excess.
GLOBAL_LOADS = frozenset({"LDG", "LD"})
MEM_L1_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mem_l1_hit.json")
MEM_L1_SCHEMA = "kernelscope/mem_l1_hit@1"
MEM_STATUSES = ("CONFIRMED", "measured", "inferred", "estimated")
MEM_CYCLES_MIN, MEM_CYCLES_MAX = 1, 20000
_NO_RESULT = frozenset({"DEPBAR", "NOP", "EXIT", "BRA", "BRX", "JMP", "JMX", "BSSY", "BSYNC",
                        "WARPSYNC", "YIELD", "RET", "CALL", "BPT", "NANOSLEEP", "KILL"})
_CONV_TIMED = re.compile(r"^\s*(?:@PT\s+)?(?:BSSY|BSYNC)[\w.]*\s+B\d+\b")
_BREAK_TIMED = re.compile(r"^\s*(?:@!?P[0-6T]\s+)?BREAK[\w.]*\s+B\d+\b")
_REG_OPERAND = re.compile(r"\bR\d+\b")

_GUARD = re.compile(r"^\s*@(!?)(U?P[0-9T])\s+")


class TimingUnavailable(RuntimeError):
    pass


_RES_LOCK = forksafe.fresh(threading.Lock())
# The loaded resolver, kept by a forked child: a serve's zygote loads it once and forks a child per op, which then
# neither runs its code nor reads law.json again. The resolver's own locks are free in the child (resolve.py _lock),
# and its native library's call lock is taken by every fork (_timing_native.CALL_LOCK), whose hook the one load here
# registers once.
_RES: Dict[str, object] = {}


def timing():
    """The sass-isa timing resolver module, loaded once per path."""
    try:
        from . import _extern
        path = os.path.join(_extern.solver_root(), "timing", "resolve.py")
    except Exception as e:
        raise TimingUnavailable(f"no sass-isa checkout: {e}")
    with _RES_LOCK:
        if (mod := _RES.get(path)) is None:
            if not os.path.exists(path):
                raise TimingUnavailable(f"{path} is missing (sass-isa predates the timing law)")
            mod = _extern.load_isolated_file(path, "sass_isa_timing_resolve")
            _RES[path] = mod
    return mod


_CON_LOCK = forksafe.fresh(threading.Lock())
# The loaded contract module, kept by a forked child as _RES is: its lock is free in the child (contract.py _LOCK), and
# so are those of its own copy of the resolver, which contract.floors() loads.
_CON: Dict[str, object] = {}


def _contract_load():
    try:
        from . import _extern
        path = os.path.join(_extern.solver_root(), "timing", "contract.py")
        st = os.stat(path)
    except FileNotFoundError:
        return None, "the sass-isa checkout has no timing/contract.py"
    except Exception as e:
        return None, f"no sass-isa checkout: {e}"
    key = (path, st.st_mtime_ns, st.st_size)
    with _CON_LOCK:
        if (hit := _CON.get(key)) is None:
            try:
                hit = (_extern.load_isolated_file(path, "sass_isa_timing_contract"), None)
            except Exception as e:
                hit = (None, f"timing/contract.py does not load: {type(e).__name__}: {e}")
            _CON[key] = hit
    return hit


def contract_module():
    return _contract_load()[0]


def contract_floors(arch: str):
    C, why = _contract_load()
    if C is None:
        return None, why
    try:
        fl = C.floors(arch)
    except Exception as e:
        return None, f"NVIDIA's floors are not readable: {type(e).__name__}: {e}"
    if not (fl.mined.get("raw") or fl.strict.get("raw") or getattr(fl, "positions", None)):
        return None, f"NVIDIA's floors hold no {arch} sample"
    return fl, None


def contract_stamp() -> tuple:
    C = contract_module()
    if C is None:
        return ()
    try:
        files = tuple(C.paths()) + (getattr(C, "POSITIONS", None),)
    except Exception as e:
        return (("contract paths", repr(e)),)
    out = []
    for p in files:
        try:
            st = os.stat(p)
            out.append((p, st.st_mtime_ns, st.st_size))
        except (OSError, TypeError):
            out.append((p, None, None))
    try:
        out.append(("contract_rules", C.rules() if hasattr(C, "rules") else None))
    except Exception as e:                       # noqa: BLE001 - a bad switch value: its own key
        out.append(("contract_rules", repr(e)))
    return tuple(out)


def known_laws() -> List[str]:
    try:
        T = timing()
        return [arch for arch in T.archs() if T.entry(arch).get("pipe_map")]
    except (TimingUnavailable, OSError, ValueError):
        return []


def law_digest() -> str:
    try:
        return timing().law_digest()
    except (TimingUnavailable, OSError, ValueError):
        return "none"


def catalog_path(arch: str) -> Optional[str]:
    try:
        from . import _extern
        p = os.path.join(_extern.solver_root(), "schemas", arch, "pipes.json")
    except Exception:
        return None
    return p if os.path.exists(p) else None


def catalog_archs() -> List[str]:
    try:
        from . import _extern
        base = os.path.join(_extern.solver_root(), "schemas")
        names = os.listdir(base)
    except Exception:
        return []
    return sorted(a for a in names if os.path.isfile(os.path.join(base, a, "pipes.json")))


def shown(v) -> str:
    try:
        return json.dumps(v)
    except (TypeError, ValueError):
        return repr(v)


def no_law_warning(arch: str, catalog: bool, laws: Sequence[str]) -> str:
    base = re.sub(r"[af]$", "", arch)
    near = [a for a in laws if a != arch and re.sub(r"[af]$", "", a) == base]
    units = ("units and rates are the pipe catalog's (present), latencies the latency model's "
             "estimates" if catalog else "no pipe catalog either: every unit is unknown and the latencies "
                                         "are the latency model's estimates")
    out = (f"{arch}: no measured pipeline law; {units}. The archs with a measured law: "
           f"{', '.join(laws) or 'none (no timing law loaded)'}")
    if near:
        out += (f". Did you mean {' or '.join(repr(a) for a in near)}? Post the listing with that 'arch', "
                f"or build the artifact for it (a request by name reads the artifact's arch)")
    return out


SUBPIPE_LABEL = {"alu-steered": "alu-lite"}
_PROV_KEYS = ("basis", "from_arch", "method", "evidence", "assumed", "text")


def _pipe_provenance(arch: str, ent: dict) -> dict:
    pv = ent.get("pipe_provenance")
    if isinstance(pv, dict):
        return _prov_out(pv)
    pipe = str(ent.get("pipe") or "")
    st, ev = str(ent.get("status") or ""), str(ent.get("pipe_evidence") or "none")
    if ev == "measured":
        return {"basis": "measured", "from_arch": arch, "method": "ncu", "evidence": None,
                "assumed": False, "text": f"{pipe} measured on {arch} (its NCU pipe census agrees)"}
    if st.startswith("inherited-"):
        src = st[len("inherited-"):]
        return {"basis": "inherited", "from_arch": src, "method": None, "evidence": None,
                "assumed": True, "text": f"{pipe} inherited from {src}'s catalog; not observed on {arch}"}
    if ev == "no-issue":
        text = (f"{pipe}: {arch}'s NCU census counts no issue on any pipe (an issue-only op); "
                "the catalog's assignment")
    elif ev == "undecided":
        text = f"{pipe}: {arch}'s NCU census names another pipe; the label is not settled"
    else:
        ev = "unverified"
        text = f"{pipe}: the catalog's assignment, not verified on {arch}"
    return {"basis": ev, "from_arch": None, "method": None, "evidence": None, "assumed": True, "text": text}


def _prov_out(pv: dict) -> dict:
    out = {k: pv.get(k) for k in _PROV_KEYS}
    try:
        out.update(json.loads(json.dumps(pv)))
    except (TypeError, ValueError):
        pass
    if not isinstance(out.get("assumed"), bool):
        out["assumed"] = out.get("basis") != "measured"
    return out


def ncu_no_pipe(ent: dict) -> bool:
    return isinstance(ent, dict) and ent.get("pipe") == "pipe_control"


def pipe_label(ent: dict) -> Optional[str]:
    v = ent.get("pipe_label") if isinstance(ent, dict) else None
    if isinstance(v, dict):
        v = v.get("value")
    return v if isinstance(v, str) and v else None


def _resolved(arch: str, mnemonic: str) -> Tuple[Optional[dict], dict]:
    try:
        r = timing().resolve(arch, mnemonic)
    except Exception:
        return None, {}
    if not isinstance(r, dict):
        return None, {}
    pl = r.get("pipe_label")
    return r, (pl if isinstance(pl, dict) else {})


def _law_provenance(arch: str, r: dict, pl: dict, shown: str) -> dict:
    lf = r.get("pipe") if isinstance(r.get("pipe"), dict) else {}
    src = lf.get("source") if isinstance(lf.get("source"), dict) else {}
    st = lf.get("status")
    cat = pl.get("pipe") or "?"
    rule = r.get("rule")
    text = f"{shown}: the timing law's unit for it, {st} on {arch}"
    if rule:
        text += f" (rule '{rule}'" + (f"; {src.get('method')}" if src.get("method") else "") + ")"
    text += f"; the pipe catalog's pipe_{cat} is {pl.get('status') or 'unknown'} here"
    return {"basis": "law", "from_arch": arch, "method": "timing law",
            "evidence": src.get("record"), "assumed": st not in ("CONFIRMED", "measured"),
            "text": text, "catalog": dict(pl.get("pipe_provenance") or {})}


def catalog_pipe(arch: str, mnemonic: str) -> Optional[dict]:
    """The pipe catalog's entry for one mnemonic, with its provenance, or None."""
    T = timing()
    cat = T.catalog(arch)
    ent = T.catalog_entry(cat, mnemonic) if cat else None
    if not isinstance(ent, dict):
        return None
    pipe = ent.get("pipe")
    if pipe is None or pipe == "":
        if not isinstance(ent.get("pipe_provenance"), dict):
            return None
        word, label = ("nodata", "no pipe data") if pipe is None else ("nopipe", "no pipe")
        return {"pipe": word, "label": label, "subpipe": None, "provenance": _pipe_provenance(arch, ent)}
    if not isinstance(pipe, str):
        return None
    unit = pipe[5:] if pipe.startswith("pipe_") else pipe
    sub = ent.get("subpipe") if isinstance(ent.get("subpipe"), str) else None
    out = {"pipe": unit, "label": pipe_label(ent) or SUBPIPE_LABEL.get(sub, unit), "subpipe": sub,
           "provenance": _pipe_provenance(arch, ent)}
    if ncu_no_pipe(ent):
        out.update(pipe="control", label="control", subpipe=None, ncu_no_pipe=True)
    return _with_shown_name(arch, mnemonic, out)


def _with_shown_name(arch: str, mnemonic: str, out: dict) -> dict:
    r, pl = _resolved(arch, mnemonic)
    shown_ = pl.get("shown") if isinstance(pl.get("shown"), str) and pl.get("shown") else None
    if not shown_:
        return out
    out["label"] = shown_
    if out.get("ncu_no_pipe") and shown_ != "control":
        out.pop("ncu_no_pipe")
        out["pipe"] = shown_.split("(", 1)[0]
    if pl.get("law_overrides") and r is not None:
        out["provenance"] = _law_provenance(arch, r, pl, shown_)
        out["pipe"] = shown_.split("(", 1)[0]
    return out


def law_units(arch: str) -> Optional[Dict[str, str]]:
    """The timing law's units for an arch, unit -> its label ("FMA heavy (sub-pipe A)"), or None when
    the law does not cover the arch (sm_75, sm_80): then no form has a physical unit."""
    try:
        E = timing().entry(arch)
    except Exception:
        return None
    units = E.get("units") if isinstance(E, dict) else None
    if not isinstance(units, dict):
        return None
    return {u: str((d or {}).get("label") or u) for u, d in units.items() if isinstance(d, dict)}


def physical_unit(arch: str, mnemonic: str, borrow: bool = False) -> Optional[dict]:
    """Where a form issues on silicon, as the timing law's resolver says: {units, mode, steer, law}.
    ``mode`` "one" with one unit is that unit; "both" holds every unit at once (HFMA2.MMA, IADD.64);
    "one" with several units is steered between them, ``steer`` the measured order when the law has
    one (sm_120a's ALU class B: FMA heavy's alulite sub-pipe first, then the ALU). ``law`` is false
    when no law rule names the form and its unit is the pipe catalog's pipe read as a unit, so a
    bare pipe_fma says nothing about the FMA sub-pipe. None: the resolver names no unit.

    ``borrow`` (a form NCU gives no pipe, pipe_control): where no law rule on ``arch`` places the
    form, the first law, highest arch number first, whose rule gives it one unit, with ``from_arch``
    naming it. BRA is the CBU and UMOV the uniform datapath on every arch, not a form with no pipe."""
    own = _law_unit(arch, mnemonic)
    if not borrow or (own and own["law"]):
        return own
    for other in sorted(known_laws(), key=lambda a: int(re.sub(r"\D", "", a) or 0), reverse=True):
        got = _law_unit(other, mnemonic) if other != arch else None
        # one unit only: a steering order or a dual placement is the other arch's own
        if got and got["law"] and len(got["units"]) == 1 and got["mode"] == "one":
            return dict(got, from_arch=other)
    return own


def _law_unit(arch: str, mnemonic: str) -> Optional[dict]:
    try:
        r = timing().resolve(arch, mnemonic)
    except Exception:
        return None
    val = lambda f: f.get("value") if isinstance(f, dict) else None  # noqa: E731
    units, mode, steer = val(r.get("units")), val(r.get("mode")), val(r.get("steer"))
    if not (isinstance(units, list) and units and all(isinstance(u, str) and u for u in units)) \
            or mode not in ("one", "both"):
        return None
    steer = [s for s in steer if s in units] if isinstance(steer, list) else []
    return {"units": list(units), "mode": mode, "steer": steer or None,
            "law": r.get("rule_index") is not None}


def always_leaves(text: str) -> bool:
    mn, _g, _neg = mnemonic_of(text)
    root = mn.split("?", 1)[0].split(".", 1)[0]
    return root in ("EXIT", "BRA") and not may_fall_through(text, root)


def _field(ic: int, f: Tuple[int, int]) -> int:
    return (ic >> f[0]) & ((1 << f[1]) - 1)


def ctrl_of(ic: int) -> Tuple[int, int, int, int, int, int]:
    return (_field(ic, _STALL), _field(ic, _YIELD), _field(ic, _WBAR),
            _field(ic, _RBAR), _field(ic, _WAIT), _field(ic, _REUSE))


def mnemonic_of(text: str) -> Tuple[str, Optional[str], bool]:
    s = text.strip()
    g, neg = None, False
    if m := _GUARD.match(s):
        neg, g = m.group(1) == "!", m.group(2)
        s = s[m.end():]
    op = s.split(None, 1)[0].rstrip(";") if s else ""
    if op and base_opcode(text) == "NOP" and op.split(".", 1)[0] != "NOP":
        op = "NOP"
    if g in ("PT", "UPT") and not neg:
        g = None
    return op, g, neg


def _flat(sec: Optional[dict]) -> Optional[dict]:
    if not isinstance(sec, dict):
        return None
    out, st, notes, spell = {}, {}, {}, {}
    for k, v in sec.items():
        if k.startswith("_"):
            continue
        if not (isinstance(v, dict) and ("value" in v or "status" in v)):
            out[k] = v
            continue
        out[k] = v.get("value")
        if v.get("status"):
            st[k] = v["status"]
        if v.get("note"):
            notes[k] = v["note"]
        for fld in ("forms", "holds"):
            if isinstance(v.get(fld), list):
                spell.setdefault(fld, {})[k] = list(v[fld])
    if isinstance(sec.get("_pairs_note"), str) and "data" in out:
        notes["data"] = sec["_pairs_note"]
    for pk, key in (("_stages_prov", "stages"), ("_sample_prov", "sample_before_issue")):
        sp = sec.get(pk)
        if isinstance(sp, dict) and key in out:
            st[key] = sp.get("status")
            if sp.get("note") or sp.get("rule"):
                notes[key] = sp.get("note") or sp.get("rule")
    out.update({k: v for k, v in (("statuses", st), ("notes", notes), ("spellings", spell)) if v})
    p = sec.get("_prov") or {}
    src = p.get("source") or {}
    if isinstance(src, dict):
        src = " · ".join(str(src[k]) for k in ("record", "method", "gpu", "date") if src.get(k))
    out["status"], out["source"], out["note"] = p.get("status"), src, p.get("note")
    sp = sec.get("_sample_prov")
    if sp:
        out["sample_status"], out["sample_note"] = sp.get("status"), sp.get("note")
    return out


def _banks_out(sec: Optional[dict]) -> Optional[dict]:
    """The timing law's banks section without its reuse-law lender: bank_law.json's shared law
    decides which rules an arch's reads follow (bank_ops.resolve_bank_law), not this pointer."""
    out = _flat(sec)
    if out is not None:
        for k in [k for k in out if k.startswith("reuse_law")]:
            del out[k]
        for d in (out.get("statuses"), out.get("notes")):
            for k in [k for k in (d or {}) if k.startswith("reuse_law")]:
                del d[k]
    return out


def _domain(E: dict, root: str, unit: Optional[str]) -> int:
    if unit == "uniform":
        return D_UNIFORM
    dm = E.get("domains") or {}
    if root in (dm.get("class_b") or ()) or root in (dm.get("fma") or ()):
        return D_FMA
    if root in (dm.get("alu") or ()) or (E and unit == "alu"):
        return D_ALU
    return D_FMA if E and unit in ("fma", "fmaheavy") else D_NONE


def _val(f) -> int:
    return f["value"] if isinstance(f, dict) and isinstance(f.get("value"), (int, float)) else -1


_FIXED4 = frozenset({"alu", "fma", "fmaheavy", "uniform"})
_WIDE = frozenset({"64", "U64", "S64"})


def _is_form(form: str, root: str, mods: Sequence[str]) -> bool:
    fp = form.split(".")
    it = iter(mods)
    return fp[0] == root and all(any(m == w for m in it) for w in fp[1:])


def _pred_value(pr: dict, key: str) -> Tuple[int, Optional[str]]:
    v = pr.get(key)
    st = (pr.get("_prov") or {}).get("status")
    if isinstance(v, dict):
        return (v["value"] if isinstance(v.get("value"), (int, float)) else -1), (v.get("status") or st)
    return (v if isinstance(v, (int, float)) else -1), st


def _ctl_forms(sec: dict, key: str, root: str, field: str = "forms", default=None) -> frozenset:
    v = sec.get(key)
    fs = v.get(field) if isinstance(v, dict) else None
    if isinstance(fs, list) and all(isinstance(f, str) for f in fs):
        return frozenset(fs)
    return frozenset(default) if default is not None else frozenset((root,))


def _best_form(table: dict, root: str, mods: Sequence[str]):
    best, bk, bv = -1, None, None
    for k, x in (table or {}).items():
        if not k.startswith("_") and _is_form(k, root, mods) and len(k.split(".")) > best:
            best, bk, bv = len(k.split(".")), k, x
    return bk, bv


_RANK = {"CONFIRMED": 3, "measured": 2, "inferred": 1}


def _weaker(a: Optional[str], b: Optional[str]) -> Optional[str]:
    if a is None or b is None:
        return a or b
    return a if _RANK.get(a, 0) <= _RANK.get(b, 0) else b


def _text_sensitive(E: dict) -> set:
    units = E.get("units") or {}
    bubbles = {f.split(".")[0].rstrip("*") for r_ in ((E.get("pipe_map") or {}).get("rules") or ())
               if r_.get("bubble") for f in r_.get("forms") or ()}
    ur_source = {f.split(".")[0] for f in ((units.get("xu") or {}).get("ur_source") or {}).get("forms") or ()}
    fp64_bubble = {f.split(".")[0] for f in
                   ((units.get("fp64") or {}).get("bubble_release") or {}).get("forms") or ()}
    by_dest = {k.split(".")[0] for k, v in (((E.get("fixed_overrides") or {}).get("values")) or {}).items()
               if isinstance(v, dict) and v.get("dest")}
    guard_off = {f.split(".")[0] for u in units.values() if isinstance(u, dict)
                 for f in (((u.get("guard_off") or {}).get("value") or {})
                           if isinstance(u.get("guard_off"), dict) else {})}
    return {"S2R"} | bubbles | ur_source | fp64_bubble | by_dest | guard_off


def _has_indirect(texts: Sequence[Optional[str]]) -> bool:
    j = "\n".join(t_ for t_ in texts if t_)
    return ("BRX" in j or "JMX" in j or "CALL.ABS" in j) and _INDIRECT.search(j) is not None


def _valid_row(ics, texts, i: int) -> bool:
    text = texts[i] if i < len(texts) else None
    return ics[i] is not None and isinstance(text, str) and bool(text.strip())


_PAIR_TABLES = ("lsu_pairs", "half_pairs", "class_b_pairs", "to_dmma")

OBSERVED_STATUSES = frozenset({"CONFIRMED", "measured"})
# rdcx bits: why a read is not judged against the contract
X_LOWER, X_EST, X_LEAVES = 1, 2, 4
THIN = "thin "


def _no_contract(m: int, info: dict) -> tuple:
    return ([-1] * m,) * 6 + ([], info)


def _contract_edges(arch: str, w, n: int, mnems: Sequence[str], rdy, rdw, rds, unsettled) -> tuple:
    m = len(w.rd)
    fl, why = contract_floors(arch)
    info = {"available": fl is not None, "reason": why, "floors": dict(fl.ident) if fl is not None else None,
            "min_reads": getattr(contract_module(), "STRONG_MIN_N", None) if fl is not None else None}
    if fl is None:
        return _no_contract(m, info)
    from .pipeedges import _ContractPass
    saved = list(w.flags)
    try:
        return _ContractPass(arch, w, n, mnems, rdy, rdw, rds, fl, unsettled).run() + (info,)
    except Exception as e:
        w.flags[:] = saved
        return _no_contract(m, {
            "available": False, "reason": f"the contract lookup failed: {type(e).__name__}: {e}",
            "floors": info["floors"], "min_reads": info["min_reads"]})


_REASON_NOTES = {
    "estimate": "latency.py's class table: an estimate, not a law value",
    "pred_data_pairs": None,
    "far_unmeasured": "a consumer the far value was not measured with: the law's value is drawn",
    "consumer_unmeasured": "a consumer on a unit no RAW was measured for: the law's vector value is drawn",
    "wide_consumer": "IMAD.WIDE / IMAD.HI reads its C halves at different times (per edge, README §1.1)",
    "wide_producer": "IMAD.WIDE / IMAD.HI's low half is ready early (per edge); the high half's value is drawn",
    "pred_producer_unmeasured": "the predicate law was measured with other producers (predicate.measured_producers): its value is drawn as a bound",
    "class_b_bound": None,
    "wide_bound": None,
    "pair_inferred": "the law's pair tables give this edge as a bound, not a measurement: no vector "
                     "timed this producer, register or form (it takes the largest timed value of its "
                     "operand), or two lanes measured it differently (the larger value is drawn)",
    "upred_consumer_unmeasured": "a uniform predicate read by a consumer the upredicate law was not "
                                 "measured with: its value is drawn as a bound",
    "upred_producer_unmeasured": "a uniform predicate from a producer the upredicate law was not "
                                 "measured with: its value is drawn as a bound",
    "unreachable": "never executed: the listing's closing run of NOP / BRA rows after an unguarded EXIT "
                   "or unconditional BRA (the epilogue's BRA to itself, the alignment padding) that no edge "
                   "from the entry enters; the walk still places it, one cycle a row, without a stall-0 cost",
    "guard_reader_unmeasured": "a consumer that reads its predicate operand as a guard, after a producer "
                               "(or in a form) that read was not measured with (predicate.guard_reader_measured): "
                               "the guard value is drawn as a bound",
    "switch_unmeasured": "a group switch after a row other than a BSYNC of a spelling the law times (after an "
                         "EXIT, a guarded BSYNC, an untimed spelling): nobody measured its cost, so the walk "
                         "adds none and every later t is a lower bound",
    "guard_off": "a setter whose guard is off for every active lane (@!PT, or a row the request's guard_off "
                 "names: a path the caller followed; the walk never guesses a guard's value) issues and holds "
                 "its unit but does not run: it frees its write / read barrier at the law's units.<u>.guard_off "
                 "value (sm_120a: fp64 ops and the F2F converts 39 / 9, MUFU 16 / 10, LDG / LDS / S2R 27 / 9, "
                 "LDC.64 26; lane o_guardoff, a runtime guard that is off timed like @!PT), and a convert issued "
                 "while an fp64 op is in flight keeps the convert rule with the off values "
                 "(units.fp64.guard_off.after_release)",
    "guard_off_unmeasured": "a guard that is off on a setter whose guard-off release nobody measured (another "
                            "form, an operand the cells did not have), or a convert rule pair with a guard off "
                            "that was not timed: no value is invented, the release is unknown and every later t "
                            "is a lower bound",
    "break_taken": "a BREAK taken by every active lane (unguarded, or a row the request's guard_on names) "
                   "holds the warp's next row control.break_hold cycles after its issue (sm_120a: 19 at stall 1, "
                   "16 at stall 5, nvcc's; o_guardoff sets B / B2), whether or not its barrier's BSYNC comes "
                   "next: BSSY, BREAK, BSYNC 36 against the pair's 20 (o_predctrl c1 / cJ2)",
    "break_unmeasured": "a taken BREAK at a stall no cell timed (control.break_hold lists the timed stalls): "
                        "nobody measured its hold, so the walk adds nothing and every later t is a lower bound",
}


def _rows_error(key: str, v, ics: Sequence, texts: Optional[Sequence], meaning: str) -> Optional[str]:
    n = len(ics)
    if not isinstance(v, list) or len(v) > n or not all(
            isinstance(x, int) and not isinstance(x, bool) and 0 <= x < n for x in v):
        return f"'{key}' must be a list of at most {n} row indices 0..{n - 1}: {meaning}"
    if bad := [x for x in v if ics[x] is None or (texts is not None and not (
            x < len(texts) and isinstance(texts[x], str) and texts[x].strip()))]:
        return f"'{key}' names rows with no instruction: {sorted(set(bad))[:8]}"
    return None


def guard_error(key: str, v, ics: Sequence, texts: Optional[Sequence] = None,
                other: Optional[Sequence] = None) -> Optional[str]:
    what = "off" if key == "guard_off" else "on"
    if err := _rows_error(key, v, ics, texts, f"the rows whose guard is {what} for every active lane (a "
                                              f"path the caller followed)"):
        return err
    if texts is not None:
        gs = {x: mnemonic_of(texts[x])[1:] for x in v}
        if bad := [x for x, (g, neg) in gs.items()
                   if not g or (key == "guard_on" and g in ("PT", "UPT") and neg)]:
            return (f"'{key}' names rows whose guard cannot be {what} at run time (no guard, @PT"
                    f"{', @!PT' if key == 'guard_on' else ''}): {sorted(set(bad))[:8]}")
    if both := sorted(set(v) & {x for x in other or () if isinstance(x, int) and not isinstance(x, bool)}):
        return f"'guard_off' and 'guard_on' both name rows {both[:8]}"
    return None


def switch_error(v, ics: Sequence, texts: Optional[Sequence] = None) -> Optional[str]:
    return _rows_error("switch", v, ics, texts,
                       "the rows after which a divergent warp switches to its other lane group")


def _switch_note(ctl: dict, cost: int) -> str:
    dv = ctl.get("divergent_if") if isinstance(ctl.get("divergent_if"), dict) else {}
    cells = dv.get("value") if isinstance(dv.get("value"), dict) else {}
    keys = ("ifthen_divergent", "ifthen_uniform_not_taken", "ifthen_divergent_nvcc",
            "ifthen_uniform_not_taken_nvcc")
    chk = ""
    if all(isinstance(cells.get(k), (int, float)) for k in keys):
        chk = ("; checked against the law's control.divergent_if cells (%s, one warp): an if-then under "
               "BSSY / BSYNC costs %g divergent against %g converged (%g against %g in nvcc's layout)" % (
                   dv.get("status") or "measured", *(cells[k] for k in keys)))
    return ("a divergent warp switches to its other lane group after this row, as the request says: the "
            "walk never infers divergence from the code. After a BSYNC of a spelling the law times (the "
            "group waits there) the other group's next row issues %d cycles later: control.bsync + "
            "control.bra_taken (the BSYNC, then a redirect like a taken branch)%s. After any other row the "
            "switch's cost is not measured (switch_unmeasured)" % (cost, chk))


def mem_cycles_error(v) -> Optional[str]:
    if isinstance(v, bool) or not isinstance(v, int) or not MEM_CYCLES_MIN <= v <= MEM_CYCLES_MAX:
        return (f"'mem_cycles' must be an integer {MEM_CYCLES_MIN}..{MEM_CYCLES_MAX} (the cycles a 32-bit "
                f"global load takes; default the arch's L1-hit latency), got {shown(v)}")
    return None


_MEM_LOCK = forksafe.fresh(threading.Lock())
_MEM: Dict[str, object] = forksafe.fresh({})


def mem_table() -> dict:
    st = os.stat(MEM_L1_PATH)
    ident = (st.st_mtime_ns, st.st_size, st.st_ino)
    with _MEM_LOCK:
        if _MEM.get("ident") == ident:
            return _MEM["data"]                                   # type: ignore[return-value]
    with open(MEM_L1_PATH, "rb") as f:
        raw = f.read()
    data = json.loads(raw)
    if not isinstance(data, dict) or data.get("schema") != MEM_L1_SCHEMA \
            or not isinstance(data.get("archs"), dict) or "default" not in data["archs"]:
        raise ValueError(f"{MEM_L1_PATH} is not a {MEM_L1_SCHEMA} table with a 'default' row")
    data["_sha"] = hashlib.sha256(raw).hexdigest()[:16]
    with _MEM_LOCK:
        _MEM.update(ident=ident, data=data)
    return data


def mem_default(arch: str) -> dict:
    """The arch's default global-load cycles (mem_l1_hit.json), with its source and status."""
    data = mem_table()
    ent = data["archs"].get(arch)
    row = dict(ent if isinstance(ent, dict) else data["archs"]["default"])
    form, tab = data.get("form") or "LDG.E", arch if isinstance(ent, dict) else "default"
    out = {"arch": arch, "unit": data.get("unit") or "cy", "form": form,
           "from": "law" if row.get("law") else "model" if row.get("unmeasured") else "table", "table": tab}
    if row.get("law"):
        field = row["law"]
        f = timing().resolve(arch, form).get(field) or {}
        out.update({"value": f.get("value"), "status": f.get("status"), "source": {"record": "sass-isa/timing/law.json"},
                    "note": f.get("note"), "law_field": field,
                    "cite": f"mem_l1_hit.json {tab}: the timing law's {field} of {form}"})
    elif row.get("unmeasured"):
        from . import latency as _lat
        c = _lat.calibrated_class_table(arch, notes=[]).get("memory_global")
        v = getattr(c, "completion", None)
        out.update({"value": v, "status": "estimated",
                    "source": {"record": "studio/kernelscope/src/lineinfo_split/latency.py memory_global "
                                         "(the class table's global-load latency)",
                               "method": getattr(c, "provenance", None)},
                    "note": f"no measured L1 latency for {arch}: using {v}, the model's default (latency.py "
                            f"memory_global, an L2-hit assumption), not an L1 hit. {row['unmeasured']}",
                    "cite": f"mem_l1_hit.json {tab}: unmeasured"})
    else:
        out.update(value=row.get("value"), status=row.get("status"), source=row.get("source"),
                   note=row.get("note"), cite=f"mem_l1_hit.json {tab}")
    if row.get("also"):
        out["also"] = row["also"]
    v, st = out.get("value"), out.get("status")
    if isinstance(v, float) and v.is_integer():
        out["value"] = v = int(v)
    guess = out["from"] != "model" and st == "estimated"
    if mem_cycles_error(v) or st not in MEM_STATUSES or not out.get("source") or guess:
        raise ValueError(f"mem_l1_hit.json: no usable default for {arch} ({out['from']}: value {v!r}, "
                         f"status {st!r}, source {'given' if out.get('source') else 'none'})")
    return out


WARPS_MAX = 16


def warps_error(v) -> Optional[str]:
    if isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= WARPS_MAX:
        return (f"'warps' must be an integer 1..{WARPS_MAX} (warps per SMSP, every SMSP loaded alike; "
                f"1 = one warp alone, the default), got {shown(v)}")
    return None


def _mem_note(mem_cycles: int, dflt: Optional[dict] = None) -> str:
    why = "the request's mem_cycles"
    if dflt is not None:
        if dflt.get("from") == "model":
            why = (f"the default for {dflt.get('arch')}: no measured L1 latency, the model's default "
                   f"(latency.py memory_global), an ESTIMATE, no measurement of ours")
        else:
            st = dflt.get("status")
            why = (f"the default for {dflt.get('arch')}: the L1-hit release of {dflt.get('form')}, " +
                   ("an ESTIMATE, no measurement of ours" if st == "estimated" else f"{st} on our silicon"))
    return (f"a 32-bit global load (LDG / LD) returns its data {mem_cycles} cycles after issue, "
            f"the global-load box's baseline ({why}). For LDG, the law's extra "
            f"cycles for the loaded width are added to this 32-bit baseline; its LSU occupancy and read release stay the law's")


MW_SMSPS = 4
MW_QUEUED = ("xu", "lsu", "adu", "fp64")
MW_QUEUE = 3
MW_MAX_WORK = 250_000
MW_POLICIES = ("yield", "lrr", "gto")
MW_STEERS = ("law", "free", "dest")


def steer_order(r: dict) -> Optional[List[str]]:
    f = r.get("steer")
    if f is None:
        return None
    v = f.get("value") if isinstance(f, dict) else None
    if not (isinstance(v, list) and v and all(isinstance(x, str) for x in v)):
        raise ValueError(f"the law's steer {f!r}: not a list of sub-pipes")
    return v


def steer_pick(units: List[str], free: Dict[str, float], t: Optional[float],
               order: Optional[List[str]] = None) -> str:
    pref = [x for x in (order or ()) if x in units]
    pref += [x for x in units if x not in pref]
    if order and t is not None and (hit := next((x for x in pref if free.get(x, 0) <= t), None)) is not None:
        return hit
    return min(pref, key=lambda z: (free.get(z, 0), pref.index(z)))


MW_ARCHES = ("sm_120a",)


def mw_arch_error(arch: str, warps: int) -> Optional[str]:
    if warps > 1 and arch not in MW_ARCHES:
        return (f"'warps' {warps}: the multi-warp walk is calibrated on {', '.join(MW_ARCHES)} only; "
                f"{arch} has no multi-warp silicon fit (queue depth, per-SM units, steering, issue "
                f"policy), so it answers one warp: send warps 1")
    return None


def mw_work_error(warps: int, rows: int) -> Optional[str]:
    if warps > 1 and MW_SMSPS * warps * warps * rows > MW_MAX_WORK:
        most = max(1, math.isqrt(MW_MAX_WORK // max(1, MW_SMSPS * rows)))
        return (f"'warps' {warps} over {rows} rows is above the multi-warp walk's work bound "
                f"({MW_SMSPS} SMSPs x warps x warps x rows <= {MW_MAX_WORK}): at most {most} "
                f"warp{'s' if most > 1 else ''} for {rows} rows")
    return None


class _MwOp:
    __slots__ = ("own", "wall", "wb", "rb", "bw", "br", "cand", "both", "busy", "sm", "svc", "y",
                 "steer_to", "held", "after", "order", "issue_hold")


def _mw_op(rep: dict, i: int, pos: Dict[int, int], fa: list, rules: list, ids: list,
           q: Dict[str, int], steer: str) -> _MwOp:
    o = _MwOp()
    u, u2, b = rep["u"][i], rep["u2"][i], rep["busy"][i] or 0
    ri = rep["rule"][i]
    rl = rules[ri] if 0 <= ri < len(rules) else {}
    cand, both = [], False
    if u >= 0 and b > 0:
        cu = ids[u]
        ru = list(rl.get("units") or ())
        if rl.get("mode", "one") == "one" and len(ru) > 1 and cu in ru:
            cand = ru
        else:
            cand = [cu] + ([ids[u2]] if u2 >= 0 else [])
            both = len(cand) > 1
    sm = (rl.get("scope") or "SMSP") == "SM" and bool(cand)
    o.svc = MW_SMSPS * (rep["share"][i] if rep["share"][i] > 0 else b) if sm else b
    dest = None
    o.order = steer_order(rl) if steer == "law" and len(cand) > 1 and not both else None
    if steer == "dest" and cand == ["fmaheavy", "fma"] and rep["wat"][i + 1] > rep["wat"][i]:
        d = rep["regs"][rep["wr"][rep["wat"][i]]]
        if d[:1] == "R" and d[1:].isdigit():
            dest = [cand[int(d[1:]) % 2]]
    o.held = bool(cand) and (sm or any(q.get(x, 0) > 0 for x in cand))
    ar = fa[i] if fa[i] is not None and fa[i][0] in pos else None
    o.own, o.wall, o.wb, o.rb, o.bw, o.br = (rep["own"][i], rep["wall"][i], rep["wb"][i], rep["rb"][i],
                                             rep["bw"][i], rep["br"][i])
    o.cand, o.both, o.busy, o.sm, o.y = cand, both, b, sm, rep["y"][i]
    o.issue_hold = 3 if rep["opcodes"][rep["opc"][i]].startswith("IMAD.WIDE") \
        and not rep["flags"][i] & F_GUARD_OFF else 1
    o.steer_to = dest or cand
    o.after = (pos[ar[0]], ar[1], ar[2]) if ar else None
    return o


class _MwWalk:
    def __init__(self, prog: List[_MwOp], p: int, q: Dict[str, int], policy: str):
        m = len(prog)
        self.prog, self.p, self.m, self.q, self.policy = prog, p, m, q, policy
        self.k, self.lasty, self.ready = [0] * p, [0] * p, list(range(p))
        self.clear = [[0] * 6 for _ in range(p)]
        self.ti, self.rel = [[-1] * m for _ in range(p)], [[-1] * m for _ in range(p)]
        self.lag = [[0] * m for _ in range(p)]
        self.free: Dict[str, float] = {}
        self.pend: Dict[str, List[float]] = {}
        self.ownf = [dict() for _ in range(p)]

    def room(self, x: str, t):
        qd = self.q.get(x, 0)
        if qd <= 0:
            return max(t, self.free.get(x, 0))
        ps = self.pend.get(x) or ()
        live = len(ps) - bisect.bisect_right(ps, t)
        return t if live < qd else ps[len(ps) - qd]

    def alone(self, w: int, c):
        o = self.prog[self.k[w]]
        e = max(c, self.ready[w])
        for bi in range(6):
            if o.wall >> bi & 1:
                e = max(e, self.clear[w][bi])
        return e

    def earliest(self, w: int, c):
        o = self.prog[self.k[w]]
        e = self.alone(w, c)
        if o.cand:
            if o.held:
                for x in o.cand:
                    e = max(e, self.ownf[w].get(x, 0))
            if o.sm or o.both:
                for x in o.cand:
                    e = max(e, self.room(x, e))
            else:
                e = max(e, min(self.room(x, e) for x in o.steer_to))
        return e

    def issue(self, w: int, c: int) -> None:
        kw = self.k[w]
        o = self.prog[kw]
        self.lag[w][kw] = c - self.alone(w, 0)
        start = c
        pick = o.cand if (o.both or o.sm or not o.cand) else [steer_pick(o.steer_to, self.free, c, o.order)]
        for x in pick:
            st = max(c, self.free.get(x, 0))
            self.free[x] = st + o.svc
            if self.q.get(x, 0) > 0:
                self.pend.setdefault(x, []).append(st)
            start = max(start, st)
        if o.held:
            for x in o.cand:
                self.ownf[w][x] = c + o.busy
        rel = self.rel[w]
        if o.bw >= 0:
            rel[kw] = start + o.bw
            if o.after is not None:
                rel[kw] = start + o.after[2]
                if rel[o.after[0]] >= 0:
                    rel[kw] = max(rel[kw], rel[o.after[0]] + o.after[1])
        if o.wb < 6 and o.bw >= 0:
            self.clear[w][o.wb] = max(self.clear[w][o.wb], rel[kw])
        if o.rb < 6 and o.br >= 0:
            self.clear[w][o.rb] = max(self.clear[w][o.rb], start + o.br)
        self.ti[w][kw], self.lasty[w] = c, o.y
        self.k[w] += 1
        if self.k[w] < self.m:
            self.ready[w] = c + self.prog[self.k[w]].own

    def pick(self, ok: List[int], cur: int) -> int:
        policy, p = self.policy, self.p
        if policy in ("yield", "gto") and cur in ok and (policy == "gto" or self.lasty[cur]):
            return cur
        return min(ok) if policy == "gto" else min(ok, key=lambda x: (x - cur - 1) % p)

    def run(self) -> None:
        c, cur, live = 0, -1, self.p
        while live:
            for x, ps in self.pend.items():
                if ps and ps[0] <= c:
                    del ps[:bisect.bisect_right(ps, c)]
            es = {w: self.earliest(w, c) for w in range(self.p) if self.k[w] < self.m}
            ok = [w for w, e in es.items() if e <= c]
            if not ok:
                c = max(c + 1, math.ceil(min(es.values())))
                continue
            w = self.pick(ok, cur)
            self.issue(w, c)
            cur = w
            if self.k[w] >= self.m:
                live -= 1
            c += self.prog[self.k[w] - 1].issue_hold


def multiwarp(rep: dict, p: int, policy: str = "yield", queue: Optional[Dict[str, int]] = None,
              steer: str = "law") -> dict:
    """Model v1: p warps per SMSP run the one-warp reply's rows, sharing the issue port and units."""
    if isinstance(p, bool) or not isinstance(p, int) or p < 1:
        raise ValueError(f"multiwarp: p must be an integer >= 1, got {p!r}")
    if policy not in MW_POLICIES or steer not in MW_STEERS:
        raise ValueError(f"multiwarp: policy {policy!r} (one of {MW_POLICIES}), steer {steer!r} "
                         f"(one of {MW_STEERS})")
    n = rep["n"]
    q = {u: MW_QUEUE for u in MW_QUEUED} if queue is None else dict(queue)
    fl, T = rep["flags"], rep["t"]
    rows = [i for i in range(n) if fl[i] & F_INSN and T[i] >= 0 and not fl[i] & F_UNREACHABLE]
    pos = {i: j for j, i in enumerate(rows)}
    fa = rep.get("fp64_after") or [None] * n
    rules = ((rep.get("pipe_map") or {}).get("rules")) or []
    ids = [x["id"] for x in rep["units"]]
    prog = [_mw_op(rep, i, pos, fa, rules, ids, q, steer) for i in rows]
    m = len(prog)
    if not m:
        return {"warps": p, "span": 0, "window": {"min": 0, "median": 0, "max": 0},
                "t": [-1] * n, "delay": [0] * n}
    mw = _MwWalk(prog, p, q, policy)
    mw.run()
    ti, lag = mw.ti, mw.lag
    win = sorted(ti[w][m - 1] - ti[w][0] for w in range(p))
    last = max(range(p), key=lambda w: (ti[w][m - 1], sum(lag[w])))
    t_out, d_out = [-1] * n, [0] * n
    for j, i in enumerate(rows):
        t_out[i], d_out[i] = ti[last][j], int(round(lag[last][j]))
    return {"warps": p, "span": ti[last][m - 1] - min(ti[w][0] for w in range(p)),
            "window": {"min": win[0], "median": win[(p - 1) // 2], "max": win[-1]},
            "t": t_out, "delay": d_out}


def _unbanked_reader(flags, rd, rat, regs, i: int) -> bool:
    """Row i is a fixed, reachable row that reads a GPR: with no bank data its read cycles are
    not charged, so every t after it is a lower bound."""
    return bool(flags[i] & F_FIXED and not flags[i] & F_UNREACHABLE and i + 1 < len(rat) and any(
        isinstance(regs[x], str) and regs[x][:1] == "R" and regs[x][1:].isdigit()
        for x in rd[rat[i]:rat[i + 1]] if 0 <= x < len(regs)))


def bound_unbanked(rep: dict) -> dict:
    if rep.get("bank") is not None:
        return rep
    n, flags = rep.get("n") or 0, rep.get("flags") or []
    rd, rat, regs = rep.get("rd") or [], rep.get("rat") or [], rep.get("regs") or []
    seen = False
    for i in range(min(n, len(flags))):
        if seen and flags[i] & F_INSN and not flags[i] & F_UNREACHABLE:
            flags[i] |= F_LOWER
        seen = seen or _unbanked_reader(flags, rd, rat, regs, i)
    return rep


def _bank_unsettled(w, bcols: Optional[dict]) -> List[bool]:
    """Per row: are its register-bank read cycles uncharged, so that every t after it is a lower
    bound?  With bank data that is a row the bank model cannot settle (pipecells.bank_cycles None
    beside an unknown tip, the page's rule); without it, bound_unbanked's fixed GPR reader."""
    if bcols is None:
        return [_unbanked_reader(w.flags, w.rd, w.rat, w.names, i) for i in range(w.n)]
    view = {"bank": w.bank, "btip": bcols.get("btip"), "be": bcols.get("be"), "bo": bcols.get("bo"),
            "conf": w.conf}
    tips = bcols.get("btip") or []
    return [bool(i < len(tips) and isinstance(tips[i], dict) and tips[i].get("unknown") not in (None, False)
                 and pipecells.bank_cycles(view, i) is None) for i in range(w.n)]


def tail_start(ics: Sequence, texts: Sequence[Optional[str]], reached, sw_rows) -> int:
    n = s = len(ics)
    while s > 0:
        i = s - 1
        if _valid_row(ics, texts, i):
            if (root := mnemonic_of(texts[i])[0].split(".", 1)[0]) not in ("NOP", "BRA") or i in reached:
                break
        s -= 1
    start = max(0, s - 1)
    tail, flagged = False, [False] * (n - start)
    for i in range(start, n):
        if not _valid_row(ics, texts, i):
            continue
        root = mnemonic_of(texts[i])[0].split(".", 1)[0]
        if root not in ("NOP", "BRA") or i in reached:
            tail = False
        if tail:
            flagged[i - start] = True
        if always_leaves(texts[i]) and i not in sw_rows:
            tail = True
    k = n
    while k > start and flagged[k - 1 - start]:
        k -= 1
    return k


def written_regs(ics: Sequence, texts: Sequence[Optional[str]], rw: Sequence, nregs: int,
                 go_rows=frozenset()) -> set:
    off = set()
    for i, text in enumerate(texts):
        if isinstance(text, str) and text.lstrip().startswith("@") and i < len(ics) and ics[i] is not None:
            _mn, g, neg = mnemonic_of(text)
            if g and ((g in ("PT", "UPT") and neg) or i in go_rows):
                off.add(i)
    cols = {m[0] for i, marks in enumerate(rw[:len(ics)]) if marks and i not in off for m in marks
            if isinstance(m, (list, tuple)) and len(m) == 2 and m[1] in (0, 2)}
    return {c for c in cols if isinstance(c, int) and 0 <= c < nregs}


def _reached_rows(edges: Optional[Sequence], blocks: Sequence) -> set:
    succ: Dict[int, List[int]] = {}
    for e in edges or ():
        if isinstance(e, (list, tuple)) and len(e) >= 2 and all(
                isinstance(x, int) and not isinstance(x, bool) and 0 <= x < len(blocks) for x in e[:2]):
            succ.setdefault(e[0], []).append(e[1])
    seen, todo = {0}, [0]
    while todo:
        for v in succ.get(todo.pop(), ()):
            if v not in seen:
                seen.add(v)
                todo.append(v)
    return {blocks[v]["first"] for v in seen if v < len(blocks) and isinstance(blocks[v], dict)
            and isinstance(blocks[v].get("first"), int)}


def _request_error(arch: str, texts, ics, mem_cycles, warps, switch, guard_off, guard_on) -> Optional[str]:
    def as_list(v):
        return list(v) if isinstance(v, (list, tuple)) else v
    return mem_cycles_error(mem_cycles) or warps_error(warps) or mw_arch_error(arch, warps) or \
        mw_work_error(warps, len(ics)) or (
            switch_error(as_list(switch), ics, texts) if switch is not None else None) or (
            guard_error("guard_off", as_list(guard_off), ics, texts,
                        guard_on if isinstance(guard_on, (list, tuple)) else None)
            if guard_off is not None else None) or (
            guard_error("guard_on", as_list(guard_on), ics, texts) if guard_on is not None else None)


def _bank_reset(w, bank_reset) -> list:
    try:
        from . import bankmodel as _bm
        return bank_reset if bank_reset is not None else \
            _bm.listing_from_flow(w.ics, w.rw, w.regs, w.blocks, w.edges or []).reset
    except Exception:
        return [True] * w.n


def _bank_columns(w, m: int, reset, rdy, rdw, **written) -> dict:
    law = w.law
    return pipebank.columns(
        m, t=w.t, flags=w.flags, stall=w.stall, yld=w.yld, wait=w.wait, fixed=w.fixed_of,
        root_of=w.root_of, rrs=w.rrs, qt=w.qt, qk=law.qk if (law.bscope and w.parity) else 0,
        reset=reset, names=w.names, rd=w.rd, rat=w.rat, wr=w.wr, rdy=rdy, rdw=rdw, F_LOWER=F_LOWER,
        F_T_EST=F_T_EST, F_INSN=F_INSN, F_UNREACHABLE=F_UNREACHABLE, walk=w.bank_walk(), **written)


def _bank_words(w) -> dict:
    law = w.law
    return {"bank_stall_hides": w.hides, "bank_classes": pipebank.CLASS_INFO,
            "bank_why": [{"id": k, "words": pipebank.WHY[k]} for k in pipebank.WHY_IDS],
            "bank_notes": pipebank.notes(bool(w.queue), w.hides)}


def _head_reply(w, bank_reset) -> dict:
    from .pipeedges import _readiness
    m, n = w.walk_n, w.n
    rdy, rdw = _readiness(w.E, w.arch, w, m, w.mnems(m))[:2]
    k = tail_start(w.ics, w.texts, w.reached, w.sw_rows)
    for i in range(m if _has_indirect(w.texts) else min(k, m)):
        w.flags[i] &= ~F_UNREACHABLE
    out = {"schema": SCHEMA, "arch": w.arch, "head": True, "n": m, "of": n, "law_sha": w.T.law_digest(),
           "mem_cycles": w.mem_cycles, "bank_mode": w.bank_mode, "opc": w.opc[:m],
           "opcodes": w.tables.lists["opcodes"], "regs": w.names, "rd": w.rd[:w.rat[m]], "rat": w.rat[:m + 1]}
    if isinstance(w.bank, dict):
        reset = bank_reset if bank_reset is not None else _bank_reset(w, None)
        out.update(_bank_columns(w, m, reset, rdy, rdw,
                                 written=written_regs(w.ics, w.texts, w.rw, len(w.regs), w.go_rows)))
        out.update(_bank_words(w))
    return out


def _charge_queue(t: List[int], t_n: List[int], bhold: List[int], conf: List[int]) -> None:
    # Growth in delay against the no-bank walk is charged to the row that held it; a later shrink
    # takes it back last charge first, so conf sums to the window's bank cost.
    charges: List[List[int]] = []
    late_prev, last_h, credit = 0, -1, 0
    for i in range(len(t)):
        if t[i] < 0 or t_n[i] < 0:
            continue
        d = (t[i] - t_n[i]) - late_prev
        late_prev += d
        if bhold[i] >= 0:
            last_h = bhold[i]
        if d > 0 and credit:
            pay = min(d, credit)
            credit -= pay
            d -= pay
        if d > 0:
            h = bhold[i] if bhold[i] >= 0 else last_h
            if h >= 0:
                charges.append([h, d])
        while d < 0 and charges:
            take = min(-d, charges[-1][1])
            charges[-1][1] -= take
            d += take
            if charges[-1][1] == 0:
                charges.pop()
        if d < 0:
            credit -= d
    for h, c in charges:
        conf[h] += c


def _pipe_map_out(pmap: Optional[dict], rules: List[tuple]) -> Optional[dict]:
    pm = _flat(pmap) if pmap else ({} if rules else None)
    if pm is None:
        return None
    pm["rules"] = [dict({"class": x.get("class"), "units": x.get("units"), "mode": x.get("mode", "one"),
                         "busy": x.get("cadence"), "scope": x.get("scope", "SMSP"),
                         "warp_cadence": x.get("warp_cadence"), "slots": x.get("slots", 1),
                         "status": x.get("status") or st, "note": x.get("note")},
                        **({"arch": a} if a else {}),
                        **({"steer": x["steer"]} if isinstance(x.get("steer"), dict) else {})) for x, a,
                   st in rules]
    return pm


def _forward_out(E: dict) -> Optional[dict]:
    fwd = _flat(E.get("forward"))
    if not fwd:
        return fwd
    pt = {}
    for k in _PAIR_TABLES:
        tb = fwd.pop(k, None)
        if isinstance(tb, dict):
            pv = tb.get("_prov") or {}
            pt[k] = {"status": pv.get("status"), "note": pv.get("note"),
                     "n": sum(1 for x in tb if not x.startswith("_"))}
    if pt:
        fwd["pair_tables"] = pt
    return fwd


def _law_out(w, cat_present: bool) -> dict:
    E, T = w.E, w.T
    units_law = E.get("units") or {}
    units_out = [{**e, "label": e.get("label", name), "id": name}
                 for name in UNITS for e in [_flat(units_law.get(name)) or {}]]
    rel = _flat(E.get("release"))
    if rel:
        rel.pop("values", None)
        rel.pop("read_values", None)
    fo = _flat(E.get("fixed_overrides"))
    if fo:
        fo.pop("values", None)
    calibrated = bool(E.get("pipe_map"))
    return {"schema": SCHEMA, "arch": w.arch,
            "calibration": E.get("calibration", "uncalibrated") if calibrated else "uncalibrated",
            "silicon": E.get("silicon"), "law_sha": T.law_digest(),
            "timing_source": "sass-isa/timing/law.json", "catalog": cat_present, "warning": None if calibrated
            else no_law_warning(w.arch, cat_present, known_laws()), "units": units_out,
            "forward": _forward_out(E), "issue": _flat(E.get("issue")),
            "predicate": _flat(E.get("predicate")), "upredicate": _flat(E.get("upredicate")),
            "banks": _banks_out(E.get("banks")), "domains_note": (_flat(E.get("domains")) or {}).get("note"),
            "release": rel, "fixed_overrides": fo, "pipe_map": _pipe_map_out(E.get("pipe_map"), w.rules.all)}


def _rows_out(w, queued: bool, ready: tuple, contract: tuple) -> dict:
    rdy, rdw, rds, rdn, grdy, gwr, gst, gdn, rdp, pkeys, pprov = ready
    rdc, rdcs, rdcn, rdcx, rdcp, rdcpn, csources, cinfo = contract
    return {"class_provenance": w.class_prov, "pipes": w.pipes, "n": w.n, "t": w.t, "u": w.u, "u2": w.u2,
            "busy": w.busy, "bst": w.bst, "half": w.half, "occ": w.occ, "lat": w.lat, "latx": w.latx,
            "rrel": w.rrel, "dom": w.dom, "src": w.src, "pg": w.pg, "pgn": w.pgn, "stall": w.stall,
            "y": w.yld, "wb": w.wb, "rb": w.rb, "wait": w.wait, "reuse": w.reuse, "bind": w.bind,
            "flags": w.flags, "conf": w.conf, "bhold": w.bhold if queued else None, "bwait": w.bwait if queued
            else None, "opc": w.opc, "rule": w.rule_ix, "pp": w.pp, "cls": w.cls_ix, "cstat": w.cstat_ix,
            "sub": w.sub_ix, "lst": w.lst, "ust": w.ust, "xst": w.xst, "lf": w.lf, "fst": w.fst,
            "pdat": w.pdat, "pgrd": w.pgrd, "pst": w.pst, "rdy": rdy, "rdw": rdw, "rds": rds, "rdn": rdn,
            "rdp": rdp, "rdc": rdc, "rdcs": rdcs, "rdcn": rdcn, "rdcx": rdcx, "rdcp": rdcp, "rdcpn": rdcpn,
            "contract_sources": csources, "contract": cinfo, "pkeys": pkeys, "pair_prov": pprov, "grdy": grdy,
            "gwr": gwr, "gst": gst, "gdn": gdn, "bw": w.bw, "br": w.br, "wus": w.wus, "uus": w.uus,
            "ctk": w.ctk}


def _tail_out(w, mdef: dict, mem_given: bool) -> dict:
    tables, ctl = w.tables.lists, w.law.ctl
    fw, pr = w.E.get("forward") or {}, w.E.get("predicate") or {}
    law = {"class_b_bound": (fw.get("class_b_bound") or {}).get("note")
           if isinstance(fw.get("class_b_bound"), dict) else None,
           "wide_bound": (fw.get("wide_bound") or {}).get("note") if isinstance(fw.get("wide_bound"), dict)
           else None, "pred_data_pairs": pr.get("_pairs_note")}
    notes = {k: law.get(k) or _REASON_NOTES.get(k) or k for k in tables["reason"]}
    if w.tables.has("reason", "mem_cycles"):
        notes = dict(notes, mem_cycles=_mem_note(w.mem_cycles, None if mem_given else mdef))
    return {"control": _flat(ctl) if ctl else None, "reasons": tables["reason"], "reason_notes": notes,
            "mem_cycles": w.mem_cycles, "mem_default": mdef, "mem_source": "request" if mem_given
            else "default", "opcodes": tables["opcodes"], "classes": tables["classes"],
            "cstats": tables["cstat"], "subpipes": tables["sub"], "statuses": tables["status"],
            "regs": w.names, "wr": w.wr, "wat": w.wat, "rd": w.rd, "rat": w.rat, "bank_mode": w.bank_mode,
            "blocks": [[b.get("first"), b.get("last"), bool(b.get("loop_header"))] for b in w.blocks
                       if isinstance(b, dict)]}


def _whole_reply(w, cat_present: bool, mdef: dict, mem_given: bool, warps: int,
                 contract: bool, bank_reset) -> dict:
    from .pipeedges import _readiness
    n, mnems = w.n, w.mnems(w.n)
    ready = _readiness(w.E, w.arch, w, n, mnems)
    k = n
    while k > 0 and w.flags[k - 1] & F_UNREACHABLE:
        k -= 1
    for i in range(n if _has_indirect(w.texts) else k):
        w.flags[i] &= ~F_UNREACHABLE
    queued = bool(w.law.qk and w.law.bscope and w.bank_reads is not None)
    # one warp's prefetch1 reads (a marginal arch, so never the queue) are charged the same way
    hold = w.pf_hold if w.prefetch is not None else w.bhold if queued else None
    if hold is not None:
        base = analyze(w.arch, w.texts, w.ics, w.rw, w.regs, w.blocks, bank=None, bank_mode="none",
                       classes=w.classes, edges=w.edges, mem_cycles=w.mem_cycles, _contract=False,
                       switch=w.switch, guard_off=w.guard_off, guard_on=w.guard_on, _t_only=True,
                       _memos=w.memos, _gap_y0=w.law.gap_y0)["t"]
        _charge_queue(w.t, base, hold, w.conf)
    bcols = (_bank_columns(w, n, _bank_reset(w, bank_reset), ready[0], ready[1]) if isinstance(w.bank, dict)
             else None)
    if any(f & F_UNREACHABLE for f in w.flags):
        w.tix("reason", "unreachable")      # last, so the per-edge reason indices stay put
    cont = (_contract_edges(w.arch, w, n, mnems, ready[0], ready[1], ready[2], _bank_unsettled(w, bcols))
            if contract else _no_contract(
        len(w.rd), {"available": False, "reason": "not asked", "floors": None, "min_reads": None}))
    # busy's statuses join the table last, so every other status index keeps its value
    for i in range(n):
        if w.bst_s[i]:
            w.bst[i] = w.tix("status", w.bst_s[i])
    out = _law_out(w, cat_present)
    out.update(_rows_out(w, queued, ready, cont))
    out.update(_tail_out(w, mdef, mem_given))
    # bank and switch keys only when asked, so other replies stay byte for byte the same
    if bcols is not None:
        out.update(bcols)
        out.update(_bank_words(w))
    if w.switch is not None:
        out["csw"] = w.csw
        if any(c >= 0 for c in w.csw):
            out["reason_notes"]["group_switch"] = _switch_note(w.law.ctl, w.law.sw_cost)
    if warps > 1:
        out.update(warps=warps, own=w.own, share=w.share, wall=w.wall, fp64_after=w.ar_row)
        from . import pipemw             # model v2; multiwarp() above stays for reproductions
        out["mw"] = pipemw.multiwarp_sm(out, warps, w.texts, arch=w.arch)
    return out


def analyze(arch: str, texts: Sequence[Optional[str]], ics: Sequence[Optional[int]], rw: Sequence,
            regs: Sequence[str], blocks: Sequence, bank: Optional[dict] = None, bank_mode: str = "none",
            classes: Optional[dict] = None, edges: Optional[Sequence] = None,
            mem_cycles: Optional[int] = None, warps: int = 1, _contract: bool = True,
            bank_stall_hides: bool = False, switch: Optional[Sequence[int]] = None,
            guard_off: Optional[Sequence[int]] = None, guard_on: Optional[Sequence[int]] = None,
            bank_reset: Optional[Sequence[bool]] = None, head: Optional[int] = None, _t_only: bool = False,
            _memos=None, _gap_y0: Optional[int] = None,
            _width_deltas: Optional[Mapping[int, int]] = None) -> dict:
    """The sass_pipe@1 reply for one listing: one flat array per field (docs/PIPELINE_VIEW.md)."""
    if head is not None and (isinstance(head, bool) or not isinstance(head, int) or head < 1):
        raise ValueError(f"head must be an integer >= 1, got {head!r}")
    if head is not None and warps > 1:
        raise ValueError("head answers one warp's bank column: warps must be 1")
    if not isinstance(bank_stall_hides, bool):
        raise ValueError(f"bank_stall_hides must be true or false, got {bank_stall_hides!r}")
    mdef, mem_given = mem_default(arch), mem_cycles is not None
    if not mem_given:
        if mdef["from"] == "model" and isinstance(classes, Mapping) and classes.get("memory_global"):
            mc_c = getattr(classes["memory_global"], "completion", None)
            mem_cycles = int(mc_c) if mc_c is not None else mdef["value"]
        else:
            mem_cycles = mdef["value"]
    if err := _request_error(arch, texts, ics, mem_cycles, warps, switch, guard_off, guard_on):
        raise ValueError(err)
    T = timing()
    E = T.entry(arch) or {}
    cat_present = catalog_path(arch) is not None
    if classes is None:
        try:
            from . import latency as _lat
            classes = _lat.calibrated_class_table(arch)
        except Exception:
            classes = {}
    from .pipewalk import _Walk
    w = _Walk(T, arch, E, texts, ics, rw, regs, blocks, edges, bank, bank_mode, classes, mem_cycles,
              bank_stall_hides, switch, guard_off, guard_on, _memos, _gap_y0, width_deltas=_width_deltas)
    w.run(w.n if head is None else min(head, w.n))
    if _t_only:
        return {"t": w.t}
    if head is not None:
        return _head_reply(w, bank_reset)
    return _whole_reply(w, cat_present, mdef, mem_given, warps, _contract, bank_reset)
