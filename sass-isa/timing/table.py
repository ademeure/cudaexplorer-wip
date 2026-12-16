"""The timing law as a table: every value of ``law.json``, one row each.

    import table                        # sass-isa/timing/table.py
    rows = table.rows("sm_120a")        # [{path, section, value, unit, status, ops, ...}]

These are the resolved timing values for the viewer's timing page.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import re
import sys
import threading
import time
import types
from typing import Dict, Iterable, List, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
SCHEMA = "sass-isa/timing-table@1"

#: display order of the statuses, strongest first (the page's chips)
STATUS_ORDER = ("CONFIRMED", "measured", "inferred", "inherited", "assumed", "nvidia", "unknown")
_RANK = {"CONFIRMED": 3, "measured": 2, "inferred": 1}

#: the control rows' roots; tests/test_timing_table.py keeps them equal to isa_atlas's _CONTROL_ROWS
CONTROL_ROOTS = {"bra_taken": ["BRA"], "bra_not_taken": ["BRA"], "warpsync_all": ["WARPSYNC"],
                 "warpsync_reg": ["WARPSYNC"], "bssy_interval": ["BSSY"], "bsync": ["BSYNC"],
                 "break_taken": ["BREAK"], "call_rel": ["CALL"], "ret_rel": ["RET"]}

#: keys that describe a value, never a value themselves
_META = frozenset({
    "status", "source", "note", "rounds", "rounds_detail", "controls", "spellings", "producers",
    "consumers", "forms_note", "units_note", "raw_bound_note", "raw_bound_forms", "bubble_operand",
    "adu_srs", "class", "label", "kind", "mode", "scope", "subpipe", "holds", "steered_class_b",
    "unit_release", "from", "rule", "dest", "setters", "registers", "far_consumers", "far_producers",
    "xu_consumers", "xu_producers", "reuse_law", "of", "units_status", "load", "roles", "by_role",
    "known", "guard_reader_measured"})

_WIDE = frozenset({"64", "U64", "S64"})
_MMA = ["HMMA", "IMMA", "QMMA", "OMMA"]


_R_CACHE: Dict[str, object] = {}


def resolver():
    """``resolve.py`` beside this file, reusing an already imported sibling."""
    path = os.path.join(HERE, "resolve.py")
    mod = sys.modules.get("resolve")
    if mod is not None and os.path.abspath(getattr(mod, "__file__", "") or "") == path:
        return mod
    st = os.stat(path)
    ident = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    hit = _R_CACHE.get(ident)
    if hit is None:
        spec = importlib.util.spec_from_file_location("sass_isa_timing_resolve_table", path)
        hit = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(hit)
        _R_CACHE.clear()
        _R_CACHE[ident] = hit
    return hit


def _merge(prov: dict, own: Optional[dict]) -> dict:
    """``prov`` overridden by an item's own status / note / source / rounds."""
    p = dict(prov)
    if not isinstance(own, dict):
        return p
    for k in ("status", "note", "from", "rule", "rounds", "rounds_detail"):
        if own.get(k) is not None:
            p[k] = own[k]
    src = own.get("source")
    if isinstance(src, dict):
        p["source"] = dict(p.get("source") or {}, **src)
    elif isinstance(src, str) and src:
        p["source"] = dict(p.get("source") or {}, record=src)
    return p


def _weaker(a: Optional[str], b: Optional[str]) -> Optional[str]:
    if a is None or b is None:
        return a or b
    return a if _RANK.get(a, 0) <= _RANK.get(b, 0) else b


def _capped(status: Optional[str], cap: Optional[str]) -> Optional[str]:
    if cap and _RANK.get(status or "", 0) > _RANK.get(cap, 0):
        return cap
    return status


def _is_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _num_list(x) -> bool:
    return isinstance(x, list) and bool(x) and all(_is_num(v) or v is None for v in x) \
        and any(_is_num(v) for v in x)


def _str_list(x) -> bool:
    return isinstance(x, list) and all(isinstance(v, str) for v in x)


def _has_values(x) -> bool:
    if _is_num(x) or isinstance(x, bool) or _num_list(x):
        return True
    if isinstance(x, dict):
        return any(_has_values(v) for k, v in x.items() if not k.startswith("_") and k not in _META)
    return False


_UNIT = {
    "per_cycle": "inst/cy/SMSP", "dual_issue": "", "count": "banks",
    "conflict_cycles_per_extra_read": "cy per extra read", "stages": "stages",
    "banks": "banks", "bytes_per_cycle_sm": "B/cy/SM", "wavefront_cycles_sm": "cy/wavefront/SM",
    "wavefront_cycles_one_warp": "cy/wavefront (one warp)",
    "release_per_extra_wavefront": "cy per extra wavefront", "slots": "issue slots",
}


def _unit(key: str, rule: Optional[dict] = None, under: str = "") -> str:
    if rule is not None:
        per = "cy/op/SM" if rule.get("scope") == "SM" else "cy/op/SMSP"
        if key in ("cadence", "bubble") or under == "rate_forms":
            return per
        if under in ("warp_cadence", "one_warp"):
            return "cy/op (one warp)"
        if key == "units" or under == "measured_forms":
            return "pipe"
    return _UNIT.get(key, "cy")


class _Ctx:
    def __init__(self, arch: str, E: dict):
        self.arch, self.E = arch, E
        self.rows: List[dict] = []
        self.scopes: Dict[str, dict] = {}
        self.flip_of: Dict[str, str] = {}
        self.seen: Dict[str, int] = {}

    def scope(self, sid: str, prov: dict, flip: Optional[str] = None) -> str:
        """Record a scope's shared evidence once; ``flip`` names the section scope
        whose noise gate holds for it."""
        if sid not in self.scopes:
            self.scopes[sid] = {k: prov.get(k) for k in ("status", "source", "note", "load", "rounds",
                                                           "rounds_detail")
                                if prov.get(k) not in (None, "", [])}
            self.flip_of[sid] = flip or sid
        return sid

    def emit(self, path: str, section: str, value, unit: str, prov: dict, ops: Iterable[str],
             scope: str, rel: str, noise: Optional[dict], label: Optional[str] = None,
             extra: Optional[dict] = None, origin: str = "law"):
        n = self.seen.get(path, 0)
        self.seen[path] = n + 1
        if n:
            path = "%s#%d" % (path, n + 1)          # a key the law spells twice
        st = prov.get("status") or "unknown"
        raw = None
        if _is_num(value) and value < 0:
            # a sentinel (-1): resolve.field reads a negative number as not measured
            raw, value = value, None
        if value is None:
            st = "unknown"
        elif st == "unknown":
            # nobody measured it: no number stands in; the law's words stay as text
            raw, value = value, None
        row = {"path": path, "section": section, "value": value, "unit": unit, "status": st,
               "ops": list(dict.fromkeys(o for o in ops if o)), "scope": scope, "origin": origin}
        if label:
            row["label"] = label
        sc = self.scopes.get(scope) or {}
        src = prov.get("source")
        if isinstance(src, dict) and any(src.values()) and src != sc.get("source"):
            row["source"] = {k: v for k, v in src.items() if v}
        for k in ("note", "from", "rule", "rounds", "rounds_detail"):
            if prov.get(k) not in (None, "", []) and prov[k] != sc.get(k):
                row[k] = prov[k]
        fs = self.flip_of.get(scope, scope)
        load = prov.get("load")
        if isinstance(load, dict) and rel in (load.get("values") or ()):
            row["load"] = fs            # the scope whose load round (two rounds, 1-10 warps) holds it
        rows_ = (noise or {}).get(rel)
        if rows_:
            row["noise"] = rows_
        if extra:
            row.update({k: v for k, v in extra.items() if v not in (None, "", [], {})})
        if raw is not None:
            row["raw"] = raw
        self.rows.append(row)
        return row


def _field_extra(x: dict) -> dict:
    out = {}
    for k in ("controls", "spellings", "producers", "consumers", "setters", "dest"):
        if x.get(k) not in (None, "", [], {}):
            out[k] = x[k]
    return out


def _value_rows(C: _Ctx, x, path: str, section: str, rel: str, prov: dict, ops: List[str],
                scope: str, noise: Optional[dict], unit_key: str, rule: Optional[dict] = None,
                under: str = "", label: Optional[str] = None):
    """One value at ``path``: a scalar, a field object, or a dict walked key by key."""
    if isinstance(x, dict):
        if "value" in x or not _has_values(x):
            p = _merge(prov, x)
            v = x.get("value")
            extra = _field_extra(x)
            ops2 = list(ops) + [o for k in ("producers", "consumers", "setters") for o in
                                (x.get(k) if _str_list(x.get(k)) else ())]
            if isinstance(v, dict):
                # a value made of values gets its own scope under its section's noise gate
                sub = C.scope(path, p, C.flip_of.get(scope, scope))
                for k2, v2 in v.items():
                    if k2.startswith("_"):
                        continue
                    o2 = ops2 + ([k2] if unit_key == "forms" else [])
                    _value_rows(C, v2, "%s.%s" % (path, k2), section, "%s.%s" % (rel, k2), p, o2,
                                sub, noise, k2, rule, under, label)
                return
            if _str_list(v) and not _is_num(v):
                # a list of names is not a value (guard_consumers_checked: its pairs are)
                return
            C.emit(path, section, v, "" if isinstance(v, (str, bool)) else _unit(unit_key, rule, under),
                   p, ops2, scope, rel, noise, label, extra)
            return
        # a dict of values: keys walked, its own status (to_dmma) a scope for them
        p = _merge(prov, x) if x.get("status") else prov
        ops2 = list(ops) + [o for k in ("producers", "consumers", "forms", "setters") for o in
                            (x.get(k) if _str_list(x.get(k)) else ())]
        for k, v in x.items():
            if k.startswith("_") or k in _META or _str_list(v):
                continue
            _value_rows(C, v, "%s.%s" % (path, k), section, "%s.%s" % (rel, k), p, ops2, scope,
                        noise, k, rule, under, label)
        return
    if _is_num(x) or isinstance(x, bool) or _num_list(x) or isinstance(x, str):
        C.emit(path, section, x, "" if isinstance(x, (str, bool)) else _unit(unit_key, rule, under),
               prov, ops, scope, rel, noise, label)


#: a value keyed by one opcode form, and the resolve() field that reads it
_KEY_FIELD = {"values": "release", "read_values": "read_release", "fixed_values": "bar_release",
              "lat": "raw_same", "latx": "raw_cross", "latf": "raw_far", "pipe": "pipe", "peak": "peak"}


def _key_rk(C: _Ctx, n0: int, path: str, key: str, field: str) -> None:
    for row in C.rows[n0:]:
        if row["path"] == path:
            row["rk"] = {"kind": "key", "key": key, "field": field}


def _section(C: _Ctx, name: str, S: dict):
    prov = dict(S.get("_prov") or {})
    sid = C.scope(name, prov)
    noise = S.get("_noise") if isinstance(S.get("_noise"), dict) else None
    ist = S.get("_item_status") if isinstance(S.get("_item_status"), dict) else {}
    for k, v in S.items():
        if k.startswith("_") or k in _META:
            continue
        own = S.get("_%s_prov" % k) or (S.get("_sample_prov") if k == "sample_before_issue" else None)
        p = _merge(prov, own) if own else prov
        path = "%s.%s" % (name, k)
        if name == "predicate" and k in ("data_pairs", "data_producer_pairs"):
            pp = _merge(prov, S.get("_pairs_prov") or {})
            pp = dict(pp, note=S.get("_pairs_note") or pp.get("note"))
            psid = C.scope(path, pp, name)
            for key, val in (v or {}).items():
                st = (ist.get(k) or {}).get(key)
                ops = key.split("|")
                _value_rows(C, val, "%s.%s" % (path, key), name, "%s.%s" % (k, key),
                            dict(pp, status=st) if st else pp, ops, psid, noise, k)
            continue
        if name == "predicate" and k == "guard_readers" and _str_list(v):
            g = S.get("guard")
            gv = g.get("value") if isinstance(g, dict) else g
            gst = (g.get("status") if isinstance(g, dict) else None) or prov.get("status")
            meas = S.get("guard_reader_measured") or {}
            gsid = C.scope(path, dict(prov, note=S.get("_guard_reader_measured_note") or prov.get("note")),
                           name)
            for rd in v:
                # the section's status weakened by the reader's own (resolve.guard_read)
                st = _weaker(gst, (ist.get("guard_readers") or {}).get(rd))
                gm = meas.get(rd) or {}
                pr = dict(prov, status=st, note=S.get("_guard_reader_measured_note") or prov.get("note"))
                if gm.get("source"):
                    pr["source"] = dict(prov.get("source") or {}, **gm["source"])
                C.emit("%s.%s" % (path, rd), name, gv, "cy", pr, [rd], gsid, "guard_readers.%s" % rd,
                       noise, extra={"producers": gm.get("producers"),
                                     "what": "its predicate source is read at the guard distance",
                                     "rk": {"kind": "guard", "reader": rd}})
            continue
        if name == "predicate" and k == "measured_producers" and _str_list(v):
            items = ist.get("measured_producers") or {}
            for prod in v:
                wide = bool(_WIDE & set(prod.split(".")[1:]))
                vals = []
                for key in (("guard64", "data64") if wide else ("guard", "data")):
                    x = S.get(key)
                    vals.append(x.get("value") if isinstance(x, dict) else x)
                st = items.get(prod)
                C.emit("%s.%s" % (path, prod), name, vals, "cy (guard, data)",
                       dict(prov, status=st) if st else prov, [prod], sid,
                       "measured_producers.%s" % prod, noise,
                       extra={"what": "the predicate law's guard and data reads hold for this producer",
                              "rk": {"kind": "predprod", "producer": prod}})
            continue
        if name == "predicate" and k == "guard_consumers_checked" and isinstance(v, dict):
            p2 = _merge(prov, v)
            for key, val in (v.get("pairs") or {}).items():
                C.emit("%s.pairs.%s" % (path, key), name, val, "cy", p2, key.split("|"), sid,
                       "guard_consumers_checked", noise)
            continue
        if name == "forward" and k in ("lsu_pairs", "half_pairs", "class_b_pairs") and isinstance(v, dict):
            tp = _merge(prov, v.get("_prov") or {})
            tsid = C.scope(path, tp)
            for key, e in v.items():
                if key.startswith("_"):
                    continue
                parts = key.split("|")
                n0 = len(C.rows)
                _value_rows(C, e, "%s.%s" % (path, key), name, "%s.%s" % (k, key), tp,
                            parts[:2], tsid, None, k)
                if k != "lsu_pairs" and isinstance(e, dict) and e.get("roles"):
                    for row in C.rows[n0:]:
                        row["rk"] = {"kind": "pair", "table": k, "key": key}
                    # one row per consumer position the entry's value does not stand for (by_role)
                    br = e.get("by_role") or {}
                    for role, x in br.items():
                        if not isinstance(x, dict):
                            continue
                        if len(br) < 2 and x.get("value") == e.get("value") and x.get("status") == e.get("status"):
                            continue
                        C.emit("%s.%s.by_role.%s" % (path, key, role), name, x.get("value"), "cy",
                               _merge(tp, dict(x, source=None)), parts[:2], tsid, "%s.%s.%s" % (k, key, role),
                               None, extra={"what": "at consumer position %s" % role,
                                            "rk": {"kind": "pairpos", "table": k, "key": key, "role": role}})
            continue
        if name == "forward" and k in ("to_xu",):
            ops = list(S.get("xu_consumers") or ()) + list(S.get("xu_producers") or ())
            _value_rows(C, v, path, name, k, p, ops, sid, noise, k)
            continue
        if name == "forward" and k == "to_dmma":
            _value_rows(C, v, path, name, k, p, ["DMMA"], sid, noise, k)
            continue
        if name in ("release", "fixed_overrides") and isinstance(v, dict) and k in (
                "values", "read_values", "fixed_values"):
            for key, val in v.items():
                if key.startswith("_"):
                    continue
                own_rel = "%s.%s" % (k, key)
                if name == "fixed_overrides":
                    own_rel = key          # its noise rows are keyed <op>.<lat|latx|latf>
                    p2 = _merge(p, val) if isinstance(val, dict) and "value" in val else p
                    dest = val.get("dest") if isinstance(val, dict) else None
                    for q, qv in (val.items() if isinstance(val, dict) and "value" not in val else ()):
                        if q.startswith("_") or q in _META:
                            continue
                        n0 = len(C.rows)
                        _value_rows(C, qv, "%s.%s.%s" % (path, key, q), name, "%s.%s" % (own_rel, q),
                                    p2, [key], sid, noise, q,
                                    label="%s destination only" % dest if dest else None)
                        if not dest and q in _KEY_FIELD:
                            _key_rk(C, n0, "%s.%s.%s" % (path, key, q), key, _KEY_FIELD[q])
                        if dest:
                            for row in C.rows[n0:]:
                                row["cond"] = ("only when its first destination is a %s (resolve() gives %s "
                                               "with another destination kind its root's own law)" % (dest, key))
                    if isinstance(val, dict) and "value" not in val:
                        continue
                if name == "release" and k == "fixed_values":
                    p3 = dict(p, note=S.get("_fixed_note") or p.get("note"))
                else:
                    p3 = p
                n0 = len(C.rows)
                _value_rows(C, val, "%s.%s" % (path, key), name, own_rel, p3, [key], sid, noise, k)
                if name == "release":
                    _key_rk(C, n0, "%s.%s" % (path, key), key, _KEY_FIELD[k])
            continue
        if name == "upredicate":
            cons = S.get("consumers") or {}
            prods = list(S.get("measured_producers") or ())
            if k == "voteu" and isinstance(v, dict):
                for q, qv in v.items():
                    n0 = len(C.rows)
                    _value_rows(C, qv, "%s.%s" % (path, q), name, "voteu.%s" % q,
                                dict(p, note=S.get("_voteu_note") or p.get("note")),
                                ["VOTEU"] + list(cons.get(q) or ()), sid, noise, q)
                    for row in C.rows[n0:]:
                        row["rk"] = {"kind": "upred", "key": q, "producers": ["VOTEU"]}
                continue
            if k in ("consumers", "measured_producers"):
                continue
            # the scope pass adds the producers (upred_result)
            n0 = len(C.rows)
            _value_rows(C, v, path, name, k, p, list(cons.get(k) or ()), sid, noise, k)
            for row in C.rows[n0:]:
                row["rk"] = {"kind": "upred", "key": k, "producers": prods}
            continue
        if name == "control":
            n0 = len(C.rows)
            _value_rows(C, v, path, name, k, p, CONTROL_ROOTS.get(k, ()), sid, noise, k)
            if k not in CONTROL_ROOTS:
                for row in C.rows[n0:]:
                    row["ak"] = {"kind": "unitclass", "unit": "cbu"}
            continue
        if _str_list(v):
            continue                    # a list of names (domains, readers, consumers)
        n0 = len(C.rows)
        _value_rows(C, v, path, name, k, p, [], sid, noise, k)
        ak = _class_ak(name, k)
        if ak:
            for row in C.rows[n0:]:
                if not row["ops"]:
                    row["ak"] = ak


def _units(C: _Ctx, U: dict, pipe_rules: List[dict]):
    for uid, u in U.items():
        if uid.startswith("_") or not isinstance(u, dict):
            continue
        name = "units.%s" % uid
        prov = dict(u.get("_prov") or {})
        sid = C.scope(name, prov)
        noise = u.get("_noise") if isinstance(u.get("_noise"), dict) else None
        uops: List[str] = []
        if uid == "tensor":
            uops = list(u.get("measured_forms") or _MMA)
        for k, v in u.items():
            if k.startswith("_") or k in _META or _str_list(v) or k == "measured_forms":
                continue
            own = u.get("_%s_prov" % k)
            p = _merge(prov, own) if own else prov
            path = "%s.%s" % (name, k)
            if uid == "uniform" and k == "raw_producers" and isinstance(v, dict):
                for q, forms in v.items():
                    if q.startswith("_") or not isinstance(forms, dict):
                        continue
                    base = u.get(q)
                    bv = base.get("value") if isinstance(base, dict) else base
                    bst = (base.get("status") if isinstance(base, dict) else None) or prov.get("status")
                    for f, fst in forms.items():
                        if f.startswith("_"):
                            continue
                        C.emit("%s.%s.%s" % (path, q, f), name, bv, "cy",
                               dict(prov, status=_capped(bst, fst),
                                    note=v.get("_note") or prov.get("note")),
                               [f], sid, "raw_producers.%s.%s" % (q, f), None,
                               extra={"what": "%s after this producer" % q,
                                      "rk": {"kind": "field", "form": f, "field": _UNIT_FIELD.get(q)}
                                      if _UNIT_FIELD.get(q) else None})
                continue
            if uid == "fp64" and k in ("bubble_release", "after_release") and isinstance(v, dict) \
                    and isinstance(v.get("value"), dict):
                # one row per form under the entry's own provenance
                vp = _merge(p, v)
                for f, fv in v["value"].items():
                    if f.startswith("_"):
                        continue
                    if k == "bubble_release":
                        tm = (v.get("operands") or {}).get(f) or {}
                        what = "the write release with one non-register source (timed: %s)" % "; ".join(
                            "%s in %s" % (kd, "/".join(ps)) for kd, ps in tm.items())
                        fops = [f]
                    else:
                        prods = list((v.get("producers") or {}).get(f) or ())
                        what = "the release no sooner than an in-flight %s's release + this" % " / ".join(prods)
                        fops = [f] + prods
                    C.emit("%s.%s" % (path, f), name, fv, "cy", vp, fops, sid, "%s.%s" % (k, f), noise,
                           extra={"what": what})
                for f, fv in ((v.get("two") or {}).items() if k == "bubble_release" else ()):
                    t2 = (v.get("two_operands") or {}).get(f) or ()
                    C.emit("%s.two.%s" % (path, f), name, fv, "cy", vp, [f], sid, "%s.two.%s" % (k, f), noise,
                           extra={"what": "the write release with two non-register sources (timed: %s)"
                                  % " and ".join("%s in %s" % tuple(x) for x in t2)})
                continue
            if k == "guard_off" and isinstance(v, dict) and isinstance(v.get("value"), dict):
                # guard-off setters: one row per form and barrier
                vp = _merge(p, v)
                for f, fv in v["value"].items():
                    if f.startswith("_") or not isinstance(fv, dict):
                        continue
                    for b in ("write", "read"):
                        if isinstance(fv.get(b), (int, float)):
                            C.emit("%s.%s.%s" % (path, f, b), name, fv[b], "cy", vp, [f], sid,
                                   "guard_off.%s.%s" % (f, b), noise,
                                   extra={"what": "the %s release when the guard is off for every active "
                                                  "lane (@!PT, or a path that says so)" % b})
                ar = v.get("after_release") if isinstance(v.get("after_release"), dict) else {}
                ap = _merge(vp, ar)
                for kind, e in ar.items():
                    if not isinstance(e, dict) or not isinstance(e.get("value"), dict):
                        continue
                    for f, fv in e["value"].items():
                        prods = list((e.get("producers") or {}).get(f) or ())
                        what = ("the release no sooner than an off %s's off release + this" if kind == "off_producer"
                                else "an off convert: no sooner than an in-flight %s's release + this") % " / ".join(prods)
                        C.emit("%s.after_release.%s.%s" % (path, kind, f), name, fv, "cy", ap, [f] + prods, sid,
                               "guard_off.after_release.%s.%s" % (kind, f), noise, extra={"what": what})
                continue
            ops = list(uops)
            if uid == "uniform" and k == "to_far":
                ops += list(u.get("far_consumers") or ()) + list(u.get("far_producers") or ())
            if uid == "uniform" and k == "to_umov" and isinstance(v, dict):
                # UMOV (its `consumers`) and the producers the records timed into it
                ops += [f for f in (v.get("producers") or {}) if not f.startswith("_")]
            if uid == "xu" and k == "ur_source" and isinstance(v, dict):
                ops += list(v.get("forms") or ())
            if uid == "tensor" and k == "forms":
                ops = []                # each form's row names its form
            if uid == "tensor" and k in ("raw_in", "war"):
                ops = list(_MMA)
            if uid == "tensor" and k == "forms" and isinstance(v, dict):
                # per form: resolve() reads d_lo / d_hi / acc as raw_d0 / raw_d1 / raw_acc
                n0 = len(C.rows)
                _value_rows(C, v, path, name, k, p, [], sid, noise, k)
                pre = path + "."
                for row in C.rows[n0:]:
                    rest = row["path"][len(pre):] if row["path"].startswith(pre) else ""
                    form, _, fld = rest.rpartition(".")
                    if fld in _TENSOR_FIELD and form:
                        row["rk"] = {"kind": "field", "form": form, "field": _TENSOR_FIELD[fld]}
                continue
            if uid == "tensor" and k == "raw_in" and isinstance(v, dict):
                # per source (A0 ... SB) with its producers; `value` is the table's
                # largest, which resolve() only draws as a bound
                rp = _merge(p, {x: v[x] for x in ("status", "note", "source") if v.get(x) is not None})
                rsid = C.scope(path, rp, name)
                for src_, e in v.items():
                    if src_.startswith("_") or src_ in _META or _str_list(e) or src_ == "registers":
                        continue
                    if src_ == "value":
                        C.emit(path + ".value", name, e, "cy",
                               dict(rp, status="inferred", note="the table's largest value: drawn, as a bound, "
                                    "for a source or register no vector timed (resolve.mma_in)"),
                               list(_MMA), rsid, "raw_in.value", None,
                               extra={"rk": {"kind": "rawin", "src": "value"}})
                        continue
                    n0 = len(C.rows)
                    _value_rows(C, e, "%s.%s" % (path, src_), name, "raw_in.%s" % src_, rp, ops, rsid,
                                noise, src_, label=None)
                    for row in C.rows[n0:]:
                        row["rk"] = {"kind": "rawin", "src": src_}
                continue
            n0 = len(C.rows)
            _value_rows(C, v, path, name, k, p, ops, sid, noise, k)
            ak = _unit_ak(uid, k)
            if ak:
                for row in C.rows[n0:]:
                    row["ak"] = ak


def _class_ak(section: str, k: str) -> Optional[dict]:
    """Which opcodes a class-wide value applies to and how resolve() reads it
    (``read``: [function, field]; absent when only the pipeline walk reads it)."""
    if section == "forward":
        rd = {"same": ["resolve", "raw_same"], "cross": ["resolve", "raw_cross"]}.get(k)
        return {"kind": "fixed", "read": rd} if rd else {"kind": "fixed"}
    if section == "predicate":
        rd = {"guard": ("pred_guard", False), "guard64": ("pred_guard", True),
              "data": ("pred_data", False), "data64": ("pred_data", True)}.get(k)
        return {"kind": "pred", "read": ["pred", rd[0]], "wide": rd[1]} if rd else {"kind": "all"}
    if section in ("issue", "banks"):
        return {"kind": "all"}
    return None


#: units.tensor.forms fields and the resolve() fields that read them
_TENSOR_FIELD = {"d_lo": "raw_d0", "d_hi": "raw_d1", "acc": "raw_acc"}
#: a unit value and the resolve() field that gives it to a form on the unit
_UNIT_FIELD = {"release": "release", "read_release": "read_release", "to_uniform": "raw_same",
               "to_vector": "raw_cross", "to_far": "raw_far"}
#: a tensor value and the MMA forms resolve() gives it to (its branches by D type)
_MMA_BRANCH = {"d_lo": "other", "d_hi": "other", "imma_lo": "imma", "imma_hi": "imma", "f16_d": "f16",
               "acc_f16": "f16", "acc": "notf16", "dispatch": "all", "war": "all"}


def _unit_ak(uid: str, k: str) -> Optional[dict]:
    if uid == "tensor":
        return {"kind": "mma", "branch": _MMA_BRANCH[k], "key": k} if k in _MMA_BRANCH else None
    if uid == "lsu" and k == "shared_memory":
        return {"kind": "unitclass", "unit": "lsu"}
    if k in ("ur_source", "bubble_release", "after_release", "raw_producers", "forms"):
        return None                     # rows keyed by their own forms
    if uid == "uniform" and k == "to_umov":
        return None                     # one reader's route, read per pair (resolve.pair_readiness)
    return {"kind": "unit", "unit": uid, "key": k}


def _rule_id(r: dict) -> str:
    forms = r.get("forms") or ()
    return forms[0] if forms else (r.get("class") or "?")


def _one_warp_form(k: str) -> str:
    """A one_warp cell key as a form: LDG_128 -> LDG.128, LDSM_x4 -> LDSM.4."""
    return ".".join(x[1:] if x.startswith("x") and x[1:].isdigit() else x for x in k.split("_"))


def rule_rates(r: dict) -> dict:
    """{busy, cadence, peak} of a pipe-map rule as resolve() computes them: busy
    is the law's `cadence` field, cadence = busy / sub-pipes for a steered op,
    peak = 4 SMSPs (1 per-SM unit) per cadence, inferred."""
    busy = r.get("cadence")
    if not _is_num(busy) or busy <= 0:
        return {"busy": None, "cadence": None, "peak": None}
    units = list(r.get("units") or ())
    cad = busy / len(units) if r.get("mode", "one") == "one" and units else busy
    if isinstance(cad, float) and cad.is_integer():
        cad = int(cad)
    peak = round((1.0 if r.get("scope", "SMSP") == "SM" else 4.0) / cad, 4)
    return {"busy": busy, "cadence": cad, "peak": peak}


def _pipe_map(C: _Ctx, PM: dict):
    prov = dict(PM.get("_prov") or {})
    C.scope("pipe_map", prov)
    for ri, r in enumerate(PM.get("rules") or ()):
        rk = lambda field, form=None, text=False: {"kind": "rule", "index": ri, "field": field,  # noqa: E731
                                                   "form": form, "text": text}
        rid = _rule_id(r)
        path = "pipe_map[%s]" % rid
        rp = _merge(prov, r)
        if not r.get("status"):
            rp["status"] = prov.get("status")
        sid = C.scope(path, rp)
        forms = list(r.get("forms") or ())
        label = r.get("class")
        per = "cy/op/SM" if r.get("scope") == "SM" else "cy/op/SMSP"
        up = dict(rp, status=r["units_status"], note=r.get("units_note") or rp.get("note")) \
            if r.get("units_status") else rp
        C.emit(path + ".units", "pipe_map", ", ".join(r.get("units") or ()) or None, "pipe", up, forms,
               sid, "units", None, label, extra={"rk": rk("units")})
        rates = rule_rates(r)
        wc = isinstance(r.get("warp_cadence"), dict)
        none_note = ("the law writes cadence %s: no rate measured" % r.get("cadence") if _is_num(r.get("cadence"))
                     else "no rule-level rate" + ("; per form: warp_cadence (one warp)" if wc else ": not measured"))
        steer = len(r.get("units") or ()) > 1 and r.get("mode", "one") == "one"
        own = "; a form with its own one-warp interval: warp_cadence (resolve() gives that)" if wc else ""
        for k, what in (("busy", "how long the op holds each of its sub-pipes (the law's cadence field)" + own),
                        ("cadence", "issue cadence back to back on one warp" + (
                            ": busy spread over its %d sub-pipes" % len(r["units"]) if steer else "")),
                        ("peak", "4 SMSPs x one op per cadence (1 / cadence for a per-SM unit); "
                                 "the aggregate is not itself measured")):
            v = rates[k]
            pv = rp if v is not None else dict(rp, note=none_note)
            if k == "peak":
                pv = dict(pv, status="inferred", **{"from": ["cadence"]}) if v is not None else pv
            C.emit("%s.%s" % (path, k), "pipe_map", v, "inst/SM/cy" if k == "peak" else per, pv, forms, sid, k,
                   None, label, extra={"rk": rk(k, text="reg" if r.get("bubble") else False), "what": what + (
                       " (register sources; an immediate, UR or RZ source: bubble)" if r.get("bubble") else ""),
                                       "raw": r.get("cadence") if v is None and k == "busy" and "cadence" in r else None})
        if _is_num(r.get("bubble")) and r["bubble"] > 0:
            imm = r.get("bubble_operand") == "imm"
            # asked as the law timed it: bubble_operand imm means an immediate source only
            C.emit(path + ".bubble", "pipe_map", r["bubble"], per, rp, forms, sid, "bubble", None,
                   "%s, immediate source only" % label if imm and label else "immediate source only" if imm else label,
                   extra={"rk": rk("busy", text="imm" if imm else True),
                          "what": ("busy with an immediate source (bubble_operand imm: a UR or RZ source was "
                                   "not timed, and resolve() gives it no bubble)") if imm else
                          "busy with an immediate, UR or RZ source" + (
                              " in the last operand" if r.get("bubble_operand") == "c" else "")})
        if "slots" in r and r["slots"] is not None:
            C.emit(path + ".slots", "pipe_map", r["slots"], _unit("slots", r), rp, forms, sid, "slots", None, label,
                   extra={"rk": rk("slots")})
        for k in ("warp_cadence", "one_warp", "stall_extra"):
            tb = r.get(k)
            if not isinstance(tb, dict):
                continue
            for f, val in tb.items():
                if f.startswith("_"):
                    continue
                op = _one_warp_form(f) if k == "one_warp" else f
                n0 = len(C.rows)
                if k == "warp_cadence" and _is_num(val) and val <= 0:
                    val = {"value": None, "raw": val}       # resolve() takes only a positive interval
                _value_rows(C, val, "%s.%s.%s" % (path, k, f), "pipe_map", "%s.%s" % (k, f), rp, [op],
                            sid, None, k, r, k, label)
                if k != "one_warp":      # one_warp is the cells' raw reading: the resolver reads warp_cadence
                    for row in C.rows[n0:]:
                        row["rk"] = rk("cadence" if k == "warp_cadence" else "stall_extra", f)
        for k, what in (("measured_forms", "units"), ("rate_forms", "cadence")):
            fm = r.get(k)
            if fm is None:
                continue
            val = ", ".join(r.get("units") or ()) if what == "units" else rates["cadence"]
            base = up if what == "units" else rp
            names = [f for f in fm if not str(f).startswith("_")]
            for f in names:
                # the entry's own status, else the rule's; the scope pass fills the resolver's
                st = fm[f] if isinstance(fm, dict) else base.get("status")
                C.emit("%s.%s.%s" % (path, k, f), "pipe_map", val, _unit(k, r, k),
                       dict(base, status=st, note=r.get("forms_note") or base.get("note")), [f], sid,
                       "%s.%s" % (k, f), None, label,
                       extra={"what": "the rule's %s for this form" % ("pipe" if what == "units" else "cadence"),
                              "rk": rk("units" if what == "units" else "cadence", f)})


def _catalog(C: _Ctx, R, root: Optional[str]):
    """Catalog entries for forms no pipe-map rule names, with the catalog's status."""
    try:
        cat = R.catalog(C.arch, root)
    except (OSError, ValueError):
        cat = None
    if not cat:
        return
    base = root or os.path.dirname(HERE)
    try:
        with open(os.path.join(base, "schemas", C.arch, "pipes.json")) as f:
            raw = json.load(f)
    except (OSError, ValueError):
        return
    for key, ent in sorted(raw.items()):
        if not isinstance(ent, dict) or key.startswith("_"):
            continue
        if R.rule_for(C.E, key)[1] is not None:
            continue                    # the law's pipe map names it
        path = "catalog[%s]" % key
        pp = R._catalog_prov(ent, C.arch, "pipe")
        kp = R._catalog_prov(ent, C.arch, "peak")
        pipe = ent.get("pipe")
        # a variant the pipe map routes (ACTIVEMASK's ELECT) belongs to the pipe map
        ops = [key] + [v for v in ent.get("variants") or ()
                       if R.rule_for(C.E, v)[1] is None and R.catalog_entry(cat, v) is cat.get(key)]
        C.emit(path + ".pipe", "catalog", (pipe or "").replace("pipe_", "") or None, "pipe", pp,
               ops, "catalog", "pipe", None,
               extra={"catalog_status": ent.get("status"), "rk": {"kind": "key", "key": key, "field": "pipe"}},
               origin="catalog")
        peak = ent.get("peak_inst_per_sm_cy")
        if _is_num(peak):
            used = kp["status"] in ("measured", "inferred")
            # resolve() gives a rate only where this arch measured it
            C.emit(path + ".peak", "catalog", peak if used else None, "inst/SM/cy",
                   kp if used else dict(kp, note="the resolver does not use this rate: a rate is used only "
                                        "where this arch measured it (%s)" % kp["status"]),
                   [key], "catalog", "peak", None,
                   extra={"catalog_status": ent.get("status"), "raw": None if used else peak,
                          "rk": {"kind": "key", "key": key, "field": "peak"}},
                   origin="catalog")


#: the copies live in this user's private directory `<temp dir>/sass-isa-law-copies-<euid>`
#: (rsi_core.private_tmp), made 0700 and checked on every write, so a directory another user made
#: first, or a link, refuses rather than serving their copy. `_LAW_BASE` None is the temp
#: dir, or this user's cache where the temp dir is open to all (a Modal container's /tmp). A new
#: name, because the old `sass-isa-timing-law-<uid>` was made 0755 or 0775, which the check refuses
#: and never repairs, and older code still makes it.
_LAW_STEM = "sass-isa-law-copies"
_LAW_BASE: Optional[str] = None
#: one registry per process, surviving a reload of this module
_REG_NAME = "_sass_isa_timing_law_copies"


def _registry():
    reg = sys.modules.get(_REG_NAME)
    if reg is None or getattr(reg, "pid", None) != os.getpid() or not hasattr(reg, "at"):
        reg = types.ModuleType(_REG_NAME)
        reg.pid = os.getpid()
        # pid plus start time, so a reused pid gets another name
        reg.name = "p%d-%d" % (os.getpid(), int(time.time() * 1000))
        reg.at = [None]       # the copy directory law_file last checked, which a released hold prunes
        reg.lock = threading.RLock()
        reg.held, reg.used, reg.swept = {}, {}, [False]
        sys.modules[_REG_NAME] = reg
    return reg


_REG = _registry()
_LAW_NAME = _REG.name
_LAW_AT: List[Optional[str]] = _REG.at
#: copies a process keeps that no one holds (the rest go, newest kept); held ones never go
LAW_KEEP = 4
#: another process's directory untouched this long is removed (age, not pid:
#: other pid namespaces look dead)
LAW_AGE_S = 2 * 86400
_LAW_LOCK = _REG.lock
_LAW_HELD: Dict[str, int] = _REG.held
_LAW_USED: Dict[str, float] = _REG.used         # copy -> when this process last asked for it
_LAW_SWEPT = _REG.swept


def _law_dir() -> str:
    """This process's copy directory, under the private root, both checked (and made 0700 when
    missing) on every call."""
    root = _rsi_core("private_tmp").private_tmp_dir(_LAW_STEM, _LAW_BASE)
    d = os.path.join(root, _LAW_NAME)
    try:
        os.mkdir(d, 0o700)
    except FileExistsError:
        pass
    return d


def _age_out(law_dir: str):
    """Once per process: remove stale copy directories and old plain files,
    tolerating concurrent removal."""
    now = time.time()
    root = os.path.dirname(law_dir)
    try:
        names = os.listdir(root)
    except OSError:
        return
    for n in names:
        p_ = os.path.join(root, n)
        if p_ == law_dir:
            continue
        try:
            if os.path.isdir(p_) and not os.path.islink(p_):
                if now - os.stat(p_).st_mtime < LAW_AGE_S:
                    continue
                for f in os.listdir(p_):
                    try:
                        os.remove(os.path.join(p_, f))
                    except OSError:
                        pass
                os.rmdir(p_)
            else:
                os.remove(p_)             # an earlier design's copy (slot-*.json, <sha>.json)
        except OSError:
            continue


def _prune_locked(law_dir: str):
    """Keep at most LAW_KEEP unheld copies (most recently asked for)."""
    try:
        files = [os.path.join(law_dir, n) for n in os.listdir(law_dir) if n.endswith(".json")]
    except OSError:
        return
    free = sorted(((_LAW_USED.get(f, 0.0), f) for f in files if not _LAW_HELD.get(f)), reverse=True)
    for _t, f in free[LAW_KEEP:]:
        try:
            os.remove(f)
        except OSError:
            pass
        _LAW_USED.pop(f, None)
        _forget(f)


def _forget(path: str) -> None:
    """Drop a removed copy from resolve's path-keyed parse cache."""
    try:
        R = resolver()
        with R._LOCK:
            R._CACHE.pop(path, None)
    except Exception:
        pass


def _rsi_core(name: str):
    """rsi_core.<name>; a process with no venv finds rsi_core through tools/'s link.
    Imported on first use, so loading this module needs no rsi_core."""
    try:
        return importlib.import_module("rsi_core." + name)
    except ImportError:
        sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                     "tools"))
        return importlib.import_module("rsi_core." + name)


def law_file(raw: Optional[bytes] = None, doc: Optional[dict] = None) -> str:
    """An immutable content-addressed copy of a law the resolver can read by
    path (its cache keys on path and mtime). Rewritten under a private temp
    name when missing; hold it (``held``) while the resolver reads it."""
    if raw is None:
        raw = json.dumps(doc, sort_keys=True).encode()
    name = hashlib.sha256(raw).hexdigest()[:24] + ".json"
    with _LAW_LOCK:
        law_dir = _LAW_AT[0] = _law_dir()
        path = os.path.join(law_dir, name)
        if not _LAW_SWEPT[0]:
            _LAW_SWEPT[0] = True
            _age_out(law_dir)
        ok = False
        try:
            with open(path, "rb") as f:
                ok = f.read() == raw
        except OSError:
            ok = False
        if not ok:
            _rsi_core("io").atomic_write_bytes(path, raw, fsync=False)   # a copy of law.json, rebuilt on a miss
        _LAW_USED[path] = time.monotonic()
        try:
            os.utime(law_dir)            # never the copy: the resolver's cache is keyed by its mtime
        except OSError:
            pass
        _prune_locked(law_dir)
    return path


class held:
    """``with table.held(path) as p:`` or ``held(raw=bytes)``: the copy is not
    pruned while held (refcounted)."""

    def __init__(self, path: Optional[str] = None, raw: Optional[bytes] = None):
        self.path, self.raw = path, raw

    def __enter__(self):
        with _LAW_LOCK:
            if self.raw is not None:
                self.path = law_file(raw=self.raw)
            _LAW_HELD[self.path] = _LAW_HELD.get(self.path, 0) + 1
        return self.path

    def __exit__(self, *exc):
        with _LAW_LOCK:
            n = _LAW_HELD.get(self.path, 0) - 1
            if n > 0:
                _LAW_HELD[self.path] = n
            else:
                _LAW_HELD.pop(self.path, None)
            if _LAW_AT[0]:
                _prune_locked(_LAW_AT[0])
        return False


def _fatal(e: BaseException) -> bool:
    """The law file is gone or unreadable: never an unknown, never cached."""
    return isinstance(e, (OSError, json.JSONDecodeError)) or type(e).__name__ == "LawError"


def _field(res: dict, fld: str):
    """(status, value) of one resolve() field; unit lists as "alu, fmaheavy"."""
    f = res.get(fld) if isinstance(res, dict) else None
    if not isinstance(f, dict) or f.get("value") is None:
        return "unknown", None
    v = f.get("value")
    if fld == "units" and isinstance(v, list):
        v = ", ".join(v) or None
    return (f.get("status") or "unknown") if v is not None else "unknown", v


def _identical_prov(row: dict, res: dict, fld: str) -> None:
    """Cite the donor when resolve() answers from timing/identical.json."""
    f = res.get(fld) if isinstance(res, dict) else None
    if isinstance(f, dict) and str(f.get("rule") or "").startswith("identical to "):
        for k in ("source", "note", "rule", "from"):
            if f.get(k) is not None:
                row[k] = f[k]


def _groups(entries: List[dict], pairs: bool, by_value: Optional[bool] = None) -> List[dict]:
    by_value = pairs if by_value is None else by_value
    out: Dict[tuple, dict] = {}
    for e in entries:
        # guard reads move with the producer, pairs with the position; per-form
        # rule values group by status alone
        key = (e["status"], json.dumps(e["value"]), e.get("reason"), e.get("unit")) if by_value else (e["status"],)
        g = out.setdefault(key, {"status": e["status"], "value": e["value"] if by_value else None,
                                 "reason": e.get("reason"), "unit": e.get("unit") if by_value else None,
                                 "pairs" if pairs else "forms": {} if pairs else []})
        if pairs:
            g["pairs"].setdefault(e["producer"], [])
            if e["consumer"] not in g["pairs"][e["producer"]]:
                g["pairs"][e["producer"]].append(e["consumer"])
        elif e["form"] not in g["forms"]:
            g["forms"].append(e["form"])
    rank = {s: i for i, s in enumerate(STATUS_ORDER)}
    return sorted(out.values(), key=lambda g: (rank.get(g["status"], 9), json.dumps(g["value"])))


class _Ask:
    """The resolver's answers for one arch, cached per call (law ``path``)."""

    def __init__(self, R, arch: str, E: dict, path: str, root: Optional[str]):
        self.R, self.arch, self.E, self.path, self.root = R, arch, E, path, root
        self.res: Dict[tuple, dict] = {}
        self.gr: Dict[tuple, Optional[dict]] = {}
        pr = E.get("predicate") or {}
        gm = pr.get("guard_reader_measured") or {}
        self.producers = list(dict.fromkeys([*(pr.get("measured_producers") or ()),
                                             *(p for g in gm.values() if isinstance(g, dict)
                                               for p in (g.get("producers") or ()))]))

    def resolve(self, form: str, text: bool = False) -> dict:
        k = (form, text)
        if k not in self.res:
            # "reg": register sources; "imm": an immediate source (bubble timed with one only)
            t = ("%s R0, R2, R4, R6" % form if text == "reg" else "%s R0, R2, 0x2" % form if text == "imm"
                 else "%s R0, R2, R4, RZ" % form if text else None)
            try:
                self.res[k] = self.R.resolve(self.arch, form, t, path=self.path, root=self.root)
            except Exception as e:      # a form the resolver cannot place: nothing claimed for it
                if _fatal(e):
                    raise
                self.res[k] = {}
        return self.res[k]

    def guard(self, consumer: str, producer: str) -> Optional[dict]:
        k = (consumer, producer)
        if k not in self.gr:
            fn = getattr(self.R, "guard_read", None)
            try:
                self.gr[k] = fn(self.arch, consumer, producer, path=self.path) if fn else None
            except Exception as e:
                if _fatal(e):
                    raise
                self.gr[k] = None
        return self.gr[k]

    def reader_forms(self, reader: str) -> List[str]:
        gm = ((self.E.get("predicate") or {}).get("guard_reader_measured") or {}).get(reader) or {}
        ps = gm.get("producers")
        return list(dict.fromkeys(f for fs in ps.values() for f in fs)) if isinstance(ps, dict) else []

    def route(self, form: str) -> int:
        """The pipe-map rule resolve() routes ``form`` to (-1: none)."""
        if not hasattr(self, "_route"):
            self._route: Dict[str, int] = {}
        if form not in self._route:
            self._route[form] = self.R.rule_for(self.E, form)[0]
        return self._route[form]

    def rule_subjects(self, index: int) -> List[str]:
        """Concrete forms a rule speaks for: its own, its per-form tables', and
        catalog forms routed to it."""
        if not hasattr(self, "_subjects"):
            rules = (self.E.get("pipe_map") or {}).get("rules") or []
            try:
                cat = sorted(self.R.catalog(self.arch, self.root) or {})
            except (OSError, ValueError):
                cat = []
            names: List[str] = []
            for r in rules:
                names += [f for f in r.get("forms") or () if not f.endswith("*")]
                for k in ("measured_forms", "rate_forms", "warp_cadence", "stall_extra"):
                    tb = r.get(k)
                    if isinstance(tb, dict):
                        names += [f for f in tb if not f.startswith("_")]
            self._subjects: Dict[int, List[str]] = {}
            for f in dict.fromkeys(names + cat):
                self._subjects.setdefault(self.route(f), []).append(f)
        return self._subjects.get(index, [])

    def pred_entries(self, form: str) -> List[dict]:
        fn = getattr(self.R, "pred_result", None)
        try:
            pr = fn(self.arch, form, path=self.path) if fn else {}
        except Exception as e:
            if _fatal(e):
                raise
            pr = {}
        out = []
        for k, label in (("pred_guard", "guard"), ("pred_data", "data")):
            st, v = _field(pr, k)
            out.append({"form": label, "status": st, "value": v})
        return out

    def pair_entries(self, table: str, key: str) -> List[dict]:
        """pair_readiness at each consumer position an entry names, texts spelled
        from its timed spellings; a position another table names at a weaker
        status reads the weaker."""
        e = ((self.E.get("forward") or {}).get(table) or {}).get(key) or {}
        sp = e.get("spellings") or {}
        p = (sp.get("producer") or [key.split("|")[0]])[0]
        c = (sp.get("consumer") or [key.split("|")[1]])[0]
        fn = getattr(self.R, "pair_readiness", None)
        out = []
        for role in e.get("roles") or ():
            for pd in e.get("pdest") or ["d0h0"]:
                t = _pair_texts(p, c, pd, role)
                if fn is None or t is None:
                    continue
                try:
                    r = fn(self.arch, t[0], t[1], t[2], path=self.path)
                except Exception as e:
                    if _fatal(e):
                        raise
                    r = None
                if not isinstance(r, dict) or r.get("value") is None:
                    continue
                via = "" if (r.get("table"), r.get("key")) == (table, key) else " (%s:%s)" % (r.get("table"), r.get("key"))
                out.append({"form": "%s%s%s" % (role, " after %s" % pd if pd != "d0h0" else "", via),
                            "role": role, "status": r.get("status") or "unknown", "value": r["value"]})
        return out

    def all_subjects(self) -> List[str]:
        if not hasattr(self, "_all"):
            rules = (self.E.get("pipe_map") or {}).get("rules") or []
            out: List[str] = []
            for i in range(len(rules)):
                out += self.rule_subjects(i)
            out += self.rule_subjects(-1)          # the catalog's forms no rule routes
            out += self.mma_subjects()
            self._all = list(dict.fromkeys(out))
        return self._all

    def mma_subjects(self) -> List[str]:
        t = ((self.E.get("units") or {}).get("tensor") or {})
        fv = t.get("forms")
        fv = fv.get("value") if isinstance(fv, dict) and isinstance(fv.get("value"), dict) else fv
        out = list(_MMA)
        out += [f for f in (fv or {}) if not str(f).startswith("_")] if isinstance(fv, dict) else []
        regs = ((t.get("raw_in") or {}).get("registers") or {}) if isinstance(t.get("raw_in"), dict) else {}
        out += [f for fs in regs.values() for f in fs]
        return list(dict.fromkeys(out))

    def unit_of(self, form: str) -> Optional[str]:
        f = self.resolve(form).get("pipe")
        return f.get("value") if isinstance(f, dict) else None

    def applies(self, ak: dict, form: str, value=None) -> bool:
        """resolve() applies a unit / class value to ``form`` (pipe unit, MMA branch, value)."""
        k = ak["kind"]
        if k == "all":
            return True
        root = form.split(".")[0]
        if k == "mma":
            if root not in getattr(self.R, "MMA_ROOTS", frozenset(_MMA)):
                return False
            t = (self.E.get("units") or {}).get("tensor") or {}
            if not any(self.R._form_match(m, root, form.split(".")[1:]) for m in t.get("measured_forms") or [root]):
                return False            # a form whose result timing is not measured: a known unknown
            f16 = self.R.mma_d_type(form) == "F16" and bool(t.get("f16_d"))
            imma = root == "IMMA"
            return {"all": True, "f16": f16, "imma": imma and not f16, "other": not f16 and not imma,
                    "notf16": not f16}[ak["branch"]]
        if k == "pred":
            return self.is_pred_producer(form) and bool(_WIDE & set(form.split(".")[1:])) == ak.get("wide", False)
        u = self.unit_of(form)
        if k == "fixed":
            return u in ("alu", "fma", "fmaheavy")
        if k == "unitclass":
            return u == ak["unit"]
        if k == "unit":
            if u != ak["unit"]:
                return False
            fld = _UNIT_FIELD.get(ak["key"])
            if fld and value is not None:
                return _field(self.resolve(form), fld)[1] == value
            return True
        return False

    def pred_producers(self) -> List[str]:
        pr = self.E.get("predicate") or {}
        out = list(pr.get("measured_producers") or ())
        out += [k.split("|")[0] for k in (pr.get("data_producer_pairs") or {})]
        out += [p for g in (pr.get("guard_reader_measured") or {}).values() if isinstance(g, dict)
                for p in (g.get("producers") or ())]
        out += [r for r in getattr(self.R, "PRED_ROOTS", ())]
        return list(dict.fromkeys(out))

    def is_pred_producer(self, form: str) -> bool:
        parts = form.split(".")
        return parts[0] in getattr(self.R, "PRED_ROOTS", ()) or any(
            self.R._form_match(p, parts[0], parts[1:]) for p in self.pred_producers())

    def read(self, spec: List[str], form: str):
        fn, fld = spec
        if fn == "pred":
            got = self.pred_entries(form)
            e = got[0] if fld == "pred_guard" else got[1]
            return e["status"], e["value"]
        return _field(self.resolve(form), fld)

    def upred(self, form: str) -> dict:
        fn = getattr(self.R, "upred_result", None)
        if not hasattr(self, "_up"):
            self._up: Dict[str, dict] = {}
        if form not in self._up:
            try:
                self._up[form] = fn(self.arch, form, path=self.path) if fn else {}
            except Exception as e:
                if _fatal(e):
                    raise
                self._up[form] = {}
        return self._up[form]

    def mma_entries(self, src: str, forms: Iterable[str]) -> List[dict]:
        fn = getattr(self.R, "mma_in", None)
        if not hasattr(self, "_mi"):
            self._mi: Dict[str, dict] = {}
        out = []
        for f in forms:
            if f not in self._mi:
                try:
                    self._mi[f] = fn(self.arch, f, path=self.path) if fn else {}
                except Exception as e:
                    if _fatal(e):
                        raise
                    self._mi[f] = {}
            mi = self._mi[f]
            for pos, x in ((mi or {}).get("positions") or {}).items():
                if isinstance(x, dict) and x.get("key") == src and x.get("value") is not None:
                    out.append({"form": "%s %s" % (f, pos), "status": x.get("status") or "unknown",
                                "value": x["value"]})
        return out

    def guard_entries(self, consumers: Iterable[str], producers: Iterable[str]) -> List[dict]:
        out = []
        for c in consumers:
            for p in producers:
                g = self.guard(c, p)
                if isinstance(g, dict) and g.get("value") is not None:
                    out.append({"consumer": c, "producer": p, "status": g.get("status") or "unknown",
                                "value": g["value"], "reason": g.get("reason")})
        return out

    def rule_entries(self, rk: dict, forms: Iterable[str]) -> List[dict]:
        out = []
        for f in forms:
            res = self.resolve(f, rk.get("text"))
            st, v = _field(res, rk["field"])
            u = (res.get(rk["field"]) or {}).get("unit") if isinstance(res.get(rk["field"]), dict) else None
            out.append({"form": f, "status": st, "value": v, "unit": u})
        return out


_STORES = frozenset({"ST", "STG", "STS", "STL", "RED", "REDG"})
_NO_DEST = frozenset({"WARPSYNC", "BRX", "BRXU", "JMX", "JMP", "RET", "CALL", "BAR", "BRA", "EXIT", "KILL",
                      "BREAK", "BSYNC", "BSSY", "NANOSLEEP", "YIELD", "ST", "STG", "STS", "STL", "RED", "REDG",
                      "CCTL", "MEMBAR", "DEPBAR", "NOP"})


def _pair_texts(p: str, c: str, pdest: str, crole: str):
    """(producer text, consumer text, read register) for a census position."""
    import re
    m = re.match(r"d(\d+)h(\d+)$", pdest or "")
    n = re.match(r"([AD])(\d+)h(\d+)$", crole or "")
    if not m or not n:
        return None
    di, dh = int(m.group(1)), int(m.group(2))
    ctx, slot, ch = n.group(1), int(n.group(2)), int(n.group(3))
    reg = "R%d" % (10 + dh)
    pt = "%s %s, R2, R3" % (p, ", ".join(["PT"] * di + ["R10"]))
    croot = c.split(".")[0]
    opnd = "R%d" % (10 + dh - ch)
    if ctx == "A":
        opnd = "[%s.64]" % opnd if ch else "[%s]" % opnd
    srcs = ["[R40]" if (k == 0 and croot in _STORES) else "R%d" % (42 + 2 * k) for k in range(slot)]
    srcs += [opnd, "R60"]
    dst = [] if croot in _NO_DEST else ["R20"]
    return pt, "%s %s" % (c, ", ".join(dst + srcs)), reg


def _nontrivial(groups: List[dict], own: str, value=None, by_value: bool = False) -> bool:
    """Some subject holds the value at another status (or value) than the row."""
    return any(g["status"] != own or (by_value and g["value"] != value) for g in groups)


def _unit_field(ak: dict) -> Optional[str]:
    if ak.get("kind") == "unit":
        return _UNIT_FIELD.get(ak.get("key"))
    if ak.get("kind") == "mma":
        return {"d_lo": "raw_d0", "d_hi": "raw_d1", "imma_lo": "raw_d0", "imma_hi": "raw_d1",
                "f16_d": "raw_d0", "acc_f16": "raw_acc", "acc": "raw_acc"}.get(ak.get("key"))
    return None


_UNREAD = "resolve() does not read this value (the pipeline view's walk does)"


def _scope_pass(C: "_Ctx", A: _Ask):
    """Attach resolve()'s readings to the rows it reads: a single-form row shows
    the resolver's reading (the law's own kept as ``law`` when different); a row
    speaking for many keeps its value and gets ``holds`` (readings that differ,
    grouped); unit values get ``ops``; values never read get ``unread``."""
    for row in C.rows:
        rk, ak = row.get("rk"), row.get("ak")
        if ak and ak["kind"] in ("unit", "mma"):
            forms = [f for f in A.all_subjects() if A.applies(ak, f, row["value"])]
            row["ops"] = forms
            fld = _unit_field(ak)
            if not fld:
                row["unread"] = _UNREAD
            elif row["value"] is not None:
                groups = _groups(A.rule_entries({"field": fld}, forms), False, True)
                if _nontrivial(groups, row["status"], row["value"], True):
                    row["holds"] = groups
        elif ak:
            if not ak.get("read"):
                row["unread"] = _UNREAD
            elif row["value"] is not None:
                subj = A.pred_producers() + A.all_subjects() if ak["kind"] == "pred" else A.all_subjects()
                ents = []
                for f in dict.fromkeys(subj):
                    if A.applies(ak, f):
                        st, v = A.read(ak["read"], f)
                        if v is not None:
                            ents.append({"form": f, "status": st, "value": v})
                groups = _groups(ents, False, True)
                if _nontrivial(groups, row["status"], row["value"], True):
                    row["holds"] = groups
        if not rk:
            continue
        by_value = True
        if rk["kind"] == "key":
            res_ = A.resolve(rk["key"])
            st, v = _field(res_, rk["field"])
            if (st, v) != (row["status"], row["value"]):
                row["law"] = {"value": row["value"], "status": row["status"]}
                row["value"], row["status"] = v, st
            # a donor's value cites the donor even where it equals the row's own
            _identical_prov(row, res_, rk["field"])
            continue
        if rk["kind"] == "guard":
            rd = rk["reader"]
            ents = A.guard_entries([rd] + A.reader_forms(rd), A.producers)
            row["ops"] = list(dict.fromkeys(row["ops"] + [e["producer"] for e in ents]))
            groups = _groups(ents, True)
        elif rk["kind"] == "pair":
            groups = _groups(A.pair_entries(rk["table"], rk["key"]), False, True)
        elif rk["kind"] == "rawin":
            groups = _groups(A.mma_entries(rk["src"], A.mma_subjects()), False, True)
        elif rk["kind"] == "upred":
            ents = []
            for p in rk["producers"]:
                st, v = _field(A.upred(p), rk["key"])
                if v is not None:
                    ents.append({"form": p, "status": st, "value": v})
            if rk["producers"] == ["VOTEU"] and ents:
                st, v = ents[0]["status"], ents[0]["value"]
                if (st, v) != (row["status"], row["value"]):
                    row["law"] = {"value": row["value"], "status": row["status"]}
                    row["value"], row["status"] = v, st
                continue
            row["ops"] = list(dict.fromkeys(row["ops"] + [e["form"] for e in ents if e["value"] == row["value"]]))
            groups = _groups(ents, False, True)
        elif rk["kind"] in ("pairpos", "predprod"):
            ents = [e for e in A.pair_entries(rk["table"], rk["key"]) if e["role"] == rk["role"]] \
                if rk["kind"] == "pairpos" else A.pred_entries(rk["producer"])
            if rk["kind"] == "predprod":
                vals = [e["value"] for e in ents]
                sts = {e["status"] for e in ents}
                one = ((ents[0]["status"], vals),) if len(sts) == 1 else ()
            else:
                one = tuple({(e["status"], json.dumps(e["value"])) for e in ents})
                one = ((one[0][0], json.loads(one[0][1])),) if len(one) == 1 else ()
            if one:
                st, v = one[0]
                if (st, v) != (row["status"], row["value"]):
                    row["law"] = {"value": row["value"], "status": row["status"]}
                    row["value"], row["status"] = v, st
                continue
            groups = _groups(ents, False, True)
        elif rk.get("form"):
            res_ = A.resolve(rk["form"], rk.get("text"))
            st, v = _field(res_, rk["field"])
            if (st, v) != (row["status"], row["value"]) and not (v is None and st == "unknown" and row["value"] is None):
                row["law"] = {"value": row["value"], "status": row["status"]}
                row["value"], row["status"] = v, st
            _identical_prov(row, res_, rk["field"])
            continue
        else:
            subj = A.rule_subjects(rk["index"])
            groups = _groups(A.rule_entries(rk, subj), False, True)
            if row["value"] is not None and subj and not any(g["value"] == row["value"] for g in groups):
                row["unread"] = _rule_unread(A, rk, row)
        if _nontrivial(groups, row["status"], row["value"], by_value):
            row["holds"] = groups


def _rule_unread(A: "_Ask", rk: dict, row: dict) -> str:
    """Why resolve() gives no form of a pipe-map rule the row's value."""
    rules = ((A.E.get("pipe_map") or {}).get("rules") or []) if isinstance(A.E, dict) else []
    r = rules[rk["index"]] if 0 <= rk["index"] < len(rules) else {}
    what = "bubble" if row["path"].endswith(".bubble") else rk["field"]
    if what == "bubble" and r.get("bubble_operand") == "imm":
        return ("resolve() gives no form of this rule this bubble: it was timed with an immediate source "
                "only (bubble_operand imm), and a UR or RZ source reads none")
    if isinstance(r.get("warp_cadence"), dict):
        return ("resolve() gives no form of this rule this %s: each reads its own (warp_cadence, one warp); "
                "this rate sets the peak" % what)
    return "resolve() gives no form of this rule this %s" % what


#: the address-width token .E (LDG.E.64), absent from the law's keys (LDG.64)
_NO_E = re.compile(r"\.E(?=\.|$)")


def op_status(arch: str, E: dict, rows: List[dict], q: str, law_path: str,
              root: Optional[str] = None, R=None) -> Dict[str, object]:
    """For exactly opcode ``q``: {"rows": {path: {"statuses", "values", "holds"
    [, "unread"]}}, "names": [path], "cls": [path]}. ``rows`` holds resolve()'s
    reading for ``q`` on each row that applies to it; ``names`` the unit values
    it gives ``q``; ``cls`` its class-wide values (unread ones marked). A row
    keyed by a form ``q`` refines gets a reading only where it is the row's own
    value; a more specific form's row gets none."""
    R = R or resolver()
    A = _Ask(R, arch, E, law_path, root)
    Q = str(q or "").strip().upper()
    out: Dict[str, dict] = {}
    names: List[str] = []
    cls: List[str] = []
    if not Q:
        return {"rows": out, "names": names, "cls": cls}
    qroot = Q.split(".")[0]

    def put(path, groups, unread=None):
        if groups:
            d = {"statuses": list(dict.fromkeys(g["status"] for g in groups)),
                 "values": list(dict.fromkeys(json.dumps(g["value"]) for g in groups)), "holds": groups}
            d["values"] = [json.loads(x) for x in d["values"]]
            if unread:
                d["unread"] = unread
            out[path] = d

    for row in rows:
        rk, ak = row.get("rk"), row.get("ak")
        if ak:
            if ak["kind"] in ("unit", "mma"):
                if A.applies(ak, Q, row["value"]):
                    names.append(row["path"])
                    fld = _unit_field(ak)
                    if fld and row["value"] is not None:
                        put(row["path"], _groups(A.rule_entries({"field": fld}, [Q]), False, True))
                    elif not fld:
                        put(row["path"], [{"status": row["status"], "value": row["value"], "forms": [Q]}], _UNREAD)
            elif A.applies(ak, Q):
                if ak.get("read"):
                    st, v = A.read(ak["read"], Q)
                    if v is not None and v == row["value"]:
                        cls.append(row["path"])
                        put(row["path"], [{"status": st, "value": v, "forms": [Q]}])
                else:
                    cls.append(row["path"])
                    put(row["path"], [{"status": row["status"], "value": row["value"], "forms": [Q]}], _UNREAD)
        if not rk or rk["kind"] in ("pair", "pairpos"):
            continue                    # a pair row names its producer and consumer: its holds say the rest
        if rk["kind"] == "key":
            k = rk["key"].upper()
            qe, ke = _NO_E.sub("", Q), _NO_E.sub("", k)      # LDG.E.64 is the key LDG.64
            if Q != k and not Q.startswith(k + ".") and qe != ke and not qe.startswith(ke + "."):
                continue
            st, v = _field(A.resolve(Q), rk["field"])
            # a refined form gets the reading only where resolve() gives it this very value
            if Q == k or qe == ke or (v is not None and (st, v) == (row["status"], row["value"])):
                put(row["path"], [{"status": st, "value": v, "forms": [Q]}])
            continue
        if rk["kind"] == "predprod":
            if qroot != rk["producer"].split(".")[0]:
                continue
            put(row["path"], _groups(A.pred_entries(Q), False, True))       # exactly the filtered opcode's reads
            continue
        if rk["kind"] == "upred":
            if qroot not in {p.split(".")[0] for p in rk["producers"]}:
                continue
            st, v = _field(A.upred(Q), rk["key"])
            if v is not None:
                put(row["path"], [{"status": st, "value": v, "forms": [Q]}])
            continue
        if rk["kind"] == "guard":
            rd = rk["reader"]
            if qroot == rd:
                cons, prods = [Q], A.producers                      # exactly this spelling of the reader
            elif qroot in {p.split(".")[0] for p in A.producers}:
                cons, prods = [rd] + A.reader_forms(rd), [Q]         # exactly this producer
            else:
                continue
            groups = _groups(A.guard_entries(cons, prods), True)
        elif rk["kind"] == "rawin":
            if qroot not in getattr(R, "MMA_ROOTS", frozenset(_MMA)):
                continue
            groups = _groups(A.mma_entries(rk["src"], [Q]), False, True)
        elif rk["kind"] == "field":
            if Q != rk["form"]:
                continue                # a row about another form: the page says whose it is
            groups = _groups(A.rule_entries(rk, [Q]), False, True)
        else:
            f = rk.get("form")
            if f:
                if not (Q == f or (Q.startswith(f + ".") and A.route(Q) == rk["index"])):
                    continue
            elif A.route(Q) != rk["index"]:
                continue
            groups = _groups(A.rule_entries(rk, [Q]), False, True)
        put(row["path"], groups)
    return {"rows": out, "names": names, "cls": cls}


def rows_of(arch: str, E: dict, catalog_root: Optional[str] = None, with_catalog: bool = True,
            R=None, law_path: Optional[str] = None) -> Tuple[List[dict], Dict[str, dict]]:
    """(rows, scopes) of one arch's law entry; with ``law_path`` rows get ``holds``."""
    C = _Ctx(arch, E)
    for name, S in E.items():
        if name in ("units",) and isinstance(S, dict):
            _units(C, S, (E.get("pipe_map") or {}).get("rules") or [])
        elif name == "pipe_map" and isinstance(S, dict):
            _pipe_map(C, S)
        elif name == "domains":
            continue                    # membership lists, no values
        elif isinstance(S, dict):
            _section(C, name, S)
    if with_catalog:
        _catalog(C, R or resolver(), catalog_root)
    if law_path:
        _scope_pass(C, _Ask(R or resolver(), arch, E, law_path, catalog_root))
    return C.rows, C.scopes


def table(law: Optional[dict] = None, catalog_root: Optional[str] = None, with_catalog: bool = True,
          archs: Optional[Iterable[str]] = None, law_path: Optional[str] = None,
          with_scope: bool = True) -> dict:
    """{arch: {"rows", "scopes", "silicon", "calibration"}} of a law document
    (default: the current law.json). ``law_path`` lets the resolver answer
    (``holds``; a bare document is copied first); ``with_scope=False`` asks it
    nothing."""
    R = resolver()
    if law is None:
        with open(R.LAW_PATH, "rb") as f:
            raw = f.read()
        law = json.loads(raw)
        law_path = law_path or (law_file(raw=raw) if with_scope else None)
    elif with_scope and not law_path:
        law_path = law_file(doc=law)
    if not with_scope:
        law_path = None
    out = {}
    for arch, E in (law.get("archs") or {}).items():      # the law's own order
        if archs is not None and arch not in archs:
            continue
        if not isinstance(E, dict):
            continue
        try:
            rows, scopes = rows_of(arch, copy.deepcopy(E), catalog_root, with_catalog, R, law_path)
            err = None
        except Exception as e:          # one arch of a shape this cannot read: said, the others drawn
            if _fatal(e):
                raise                   # a law file that does not read is no arch's shape: fail loudly
            rows, scopes, err = [], {}, "%s: %s" % (type(e).__name__, e)
        out[arch] = {"rows": rows, "scopes": scopes, "silicon": E.get("silicon"),
                     "calibration": E.get("calibration")}
        if err:
            out[arch]["error"] = err
    return out


def rows(arch: str, law: Optional[dict] = None, with_catalog: bool = True) -> List[dict]:
    t = table(law, with_catalog=with_catalog, archs=[arch])
    return (t.get(arch) or {}).get("rows") or []


def snapshot(tab: dict) -> Dict[str, Dict[str, list]]:
    """{arch: {path: [value, status]}} of the law rows (the law's own value where
    the page shows the resolver's), catalog rows left out."""
    def item(r):
        lw = r.get("law")
        return [lw["value"], lw["status"]] if lw else [r["value"], r["status"]]
    return {arch: {r["path"]: item(r) for r in t["rows"] if r.get("origin") == "law"}
            for arch, t in tab.items()}


def _same(a, b) -> bool:
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def diff(old: Dict[str, Dict[str, list]], new: Dict[str, Dict[str, list]]) -> List[dict]:
    """Changes from snapshot ``old`` to ``new``: [{arch, path, kind, old, new}],
    kind value | status | value+status | added | removed."""
    out: List[dict] = []
    for arch in sorted(set(old) | set(new)):
        if arch not in old:
            out.append({"arch": arch, "path": "", "kind": "arch added", "old": None,
                        "new": len(new[arch])})
            continue
        if arch not in new:
            out.append({"arch": arch, "path": "", "kind": "arch removed", "old": len(old[arch]),
                        "new": None})
            continue
        o, n = old[arch], new[arch]
        for p in sorted(set(o) | set(n)):
            if p not in o:
                out.append({"arch": arch, "path": p, "kind": "added", "old": None, "new": n[p]})
            elif p not in n:
                out.append({"arch": arch, "path": p, "kind": "removed", "old": o[p], "new": None})
            else:
                dv, ds = not _same(o[p][0], n[p][0]), o[p][1] != n[p][1]
                if dv or ds:
                    out.append({"arch": arch, "path": p,
                                "kind": "value+status" if dv and ds else "value" if dv else "status",
                                "old": o[p], "new": n[p]})
    return out
