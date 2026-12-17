#!/usr/bin/env python3
"""Predict pairwise stall cycles: one SASS instruction followed by a second.

Each scenario schedules ``[first, second, EXIT]`` through sass_sched, and
``stalls[0]`` is the answer, in three columns: conservative (the headline),
risky (evidence lift off) and exact (no floor layer).

Every live row names the tier that binds each answer (``src``,
``cons_src``/``risky_src``, from PAIR_SRC_VOCAB), so a cap of 15 reads
differently from a mined floor of 15; PAIR_SRC_NO_EVIDENCE lists the
no-evidence fallbacks. Records tied at the binding value report the strongest,
and ``cons_srcs``/``risky_srcs`` list them all.

Usage:
    python3 tools/stall/pair_stall.py --arch sm_103a \\
        --first 'FFMA R4, R8, R12, R16' \\
        [--second 'IADD3 R10, R4, R6, RZ' | --preset {fma,lop3,same}] \\
        [--dep | --indep] [--no-exact] [--evidence] [--json]

Scenarios, in canonical order (the ids are API):
    same_indep, same_dep   a copy of first
    fma_indep, fma_dep     the FFMA template
    lop3_indep, lop3_dep   the LOP3 template
    custom                 --second; --dep forces a dependency, --indep a
                           disjoint renumbering, neither keeps it verbatim
An _indep follower is renumbered disjoint from first; a _dep one is renumbered,
then one source is pointed at first's destination. ``dep_kinds`` reports the
hazards of the final texts. Without --second or --preset all six run and
--dep/--indep filter them. A scenario that cannot be synthesized honestly
(overlap through implicit units such as P2R's PR bank) is N/A with a fixed
``na_reason``, never a guessed number.

SASS_SCHED_DATA selects the bundle (default: the scheduler/ folder of the checkout).
Exit codes: 0 ok; 2 input error; 3 engine or arch unavailable.
"""
import argparse
import json
import os
import sys
import threading
from dataclasses import asdict
from typing import Optional, Sequence

_HERE = os.path.dirname(os.path.abspath(__file__))
for _path in (os.path.dirname(_HERE), _HERE):   # sass-isa/tools (rsi_core, corpus_attest), then stall/
    if _path not in sys.path:
        sys.path.insert(0, _path)
import sass_rw                              # noqa: E402
import silicon_rules  # noqa: E402
from pair_synth import (                    # noqa: E402
    SCENARIO_IDS, PairStallError, build_custom, build_scenarios, normalize_text)
# Re-exported: tests reach the synthesis through pair_stall.
from pair_synth import (                    # noqa: E402,F401
    NA_IMPLICIT_OVERLAP, NOTE_RAW_WAW_WAR, _footprint, renumber_disjoint)


# Every schedule_kernel* call holds this lock: schedule_kernel_diff toggles the
# global predict_stall.LIFT_OFF and want_reasons writes the global REASON_LOG.
# It lives on sass_rw because this file imports under two names (pair_stall,
# stall.pair_stall), each running this body.
_ENGINE_LOCK = sass_rw.__dict__.setdefault(
    "_PAIR_STALL_ENGINE_LOCK", threading.RLock())
ENGINE_LOCK = _ENGINE_LOCK  # public name for outside callers
_SCHEDULERS: dict = {}  # (arch, mode) -> Scheduler
_SCHED_ARCH_LRU: list = []  # least-recently-used arch first


def _sched_arch_cap() -> int:
    """Same knob as floor_shards._mem_arch_cap (0 = unbounded default)."""
    try:
        return int(os.environ.get("SASS_SCHED_MEM_ARCHES", "0") or 0)
    except ValueError:
        return 0


def _scheduler(arch: str, mode: str):
    """Under _ENGINE_LOCK: a cached Scheduler, bounded per arch so resident
    Schedulers do not defeat floor_shards' SASS_SCHED_MEM_ARCHES eviction.
    In-flight calls keep their own reference."""
    with _ENGINE_LOCK:
        key = (arch, mode)
        s = _SCHEDULERS.get(key)
        if s is None:
            try:
                from sass_sched import Scheduler
                s = Scheduler(arch, mode=mode, python=True)   # schedule_kernel_diff runs on Python only
            except (ImportError, OSError, ValueError) as e:
                raise PairStallError(str(e), unavailable=True)
            _SCHEDULERS[key] = s
        if arch in _SCHED_ARCH_LRU:
            _SCHED_ARCH_LRU.remove(arch)
        _SCHED_ARCH_LRU.append(arch)
        cap = _sched_arch_cap()
        if cap > 0:
            while len(_SCHED_ARCH_LRU) > cap:
                victim = _SCHED_ARCH_LRU.pop(0)
                for k in [k for k in _SCHEDULERS if k[0] == victim]:
                    del _SCHEDULERS[k]
                print(f"pair_stall: evicted {victim} scheduler(s) "
                      f"(LRU, SASS_SCHED_MEM_ARCHES={cap})", file=sys.stderr)
        return s


def canonical_arch(arch: str) -> str:
    """Resolve against the selected bundle; unknown -> unavailable."""
    import stall_knobs
    from sass_sched import ArtifactBundle
    try:
        supported = ArtifactBundle().supported_arches()
    except (OSError, ValueError) as exc:
        raise PairStallError(
            f"scheduler bundle architecture inventory unavailable: {exc}",
            unavailable=True) from exc
    a = arch if arch in supported else stall_knobs.ARCH_ALIAS.get(arch, arch)
    if a not in supported:
        raise PairStallError(
            f"unsupported arch {arch!r} (bundle has: {', '.join(supported)})",
            unavailable=True)
    return a


def predict_scenarios(arch: str, scenarios: list,
                      *, want_exact: bool = True) -> tuple:
    """(results, exact_error): one conservative schedule_kernel_diff per live
    scenario gives the conservative and risky columns, an exact Scheduler the
    exact one. The exact leg is non-fatal: on failure stalls_exact is null and
    exact_error carries the message."""
    exact_error = None
    preds = {}
    exacts = {}
    live = [(i, s) for i, s in enumerate(scenarios) if s.na_reason is None]
    from regflow.program import name_hidden_desc
    for _i, s in live:
        try:
            # sm_80/86/87/89: a plain global-memory row reads a descriptor pair only its word
            # names, and a pair has no word, so the row must spell it desc[URk]
            name_hidden_desc(arch, [s.first_text, s.second_text], None)
        except ValueError as exc:
            raise PairStallError(str(exc)) from None
    with _ENGINE_LOCK:
        cons = _scheduler(arch, "conservative")
        for i, s in live:
            texts = [s.first_text, s.second_text, "EXIT"]
            preds[i] = cons.schedule_kernel_diff(
                texts, [0, 0, 0], want_barriers=True, primary="conservative")
        if want_exact and live:
            try:
                ex = _scheduler(arch, "exact")
                for i, s in live:
                    exacts[i] = ex.schedule_kernel(
                        [s.first_text, s.second_text, "EXIT"], [0, 0, 0],
                        want_barriers=True)
            except Exception as e:          # noqa: BLE001 — degrade, never die
                exact_error = str(e) or type(e).__name__
                exacts = {}
    results = []
    for i, s in enumerate(scenarios):
        base = asdict(s)
        out = {k: base[k] for k in (
            "id", "label", "first_text", "second_text", "dep", "dep_kind",
            "dep_reg", "dep_kinds", "shared_regs")}
        out.update(stalls=None, stalls_risky=None, stalls_exact=None,
                   yields=None, yields_risky=None, barriers=None,
                   scoreboarded=None,
                   # binding tier per column, filled by attach_evidence
                   cons_src=None, risky_src=None,
                   cons_srcs=None, risky_srcs=None)
        md = preds.get(i)
        if md is not None:
            kc, kr = md.conservative, md.risky
            out["stalls"] = list(kc.stalls[:2])
            out["stalls_risky"] = list(kr.stalls[:2])
            ks = exacts.get(i)
            if ks is not None:
                out["stalls_exact"] = list(ks.stalls[:2])
            out["yields"] = list(kc.yields[:2])
            out["yields_risky"] = list(kr.yields[:2])
            out["barriers"] = {"wrtdb": list(kc.wrtdb[:2]),
                               "readb": list(kc.readb[:2]),
                               "watdb": list(kc.watdb[:2])}
            out["scoreboarded"] = kc.wrtdb[0] != 7
        out["note"] = base["note"]
        out["na_reason"] = base["na_reason"]
        results.append(out)
    return results, exact_error


def predict_pairs(arch: str, first_text: str, *,
                  scenario_ids: Optional[Sequence[str]] = None,
                  second_text: Optional[str] = None,
                  dep: Optional[bool] = None,
                  want_exact: bool = True) -> dict:
    """Synthesize and predict each scenario: the entry point."""
    arch = canonical_arch(arch)
    # conservative Scheduler first: its __init__ loads learned_rw_v3 before any classify
    _scheduler(arch, "conservative")
    if dep not in (True, False, None):
        raise PairStallError("dep must be true, false or null")
    if scenario_ids is not None:
        ids = tuple(scenario_ids)
    else:
        ids = () if second_text is not None else SCENARIO_IDS
    for sid in ids:
        if sid not in SCENARIO_IDS:
            raise PairStallError(f"unknown scenario id {sid!r}")
    scenarios = build_scenarios(first_text, ids)
    if second_text is not None:
        scenarios.append(build_custom(first_text, second_text, dep))
    results, exact_error = predict_scenarios(arch, scenarios,
                                             want_exact=want_exact)
    modes = ["conservative", "risky"]
    if want_exact and exact_error is None:
        modes.append("exact")
    return {"ok": True, "arch": arch, "predictor": "sass_sched",
            "modes": modes,
            "first_text": normalize_text(first_text),
            "results": results, "exact_error": exact_error}


# Evidence layer (DESIGN_CONFIDENCE.md): what holds each answer (table entry,
# floor tier or law), its key granularity and the modifiers the key drops. Each
# scenario is re-scheduled with the ReasonLog and must reproduce its numbers,
# else it ships them with ``evidence_error``.

# Evidence levels, strongest first; a tie at the binding value goes to the
# strongest.
_LEVEL_ORDER = ("measured-mnemonic", "measured-sig", "measured-sparse",
                "measured-producer", "floor", "law", "lift", "cap",
                "default", "unresolved")
EVIDENCE_LEVELS = frozenset(_LEVEL_ORDER)

# one-word chip per level (DESIGN_CONFIDENCE §5)
EVIDENCE_CHIPS = {
    "measured-mnemonic": "measured",
    "measured-sig": "measured*",
    "measured-producer": "producer-only",
    "measured-sparse": "sparse",
    "law": "rule",
    "lift": "imitation",
    "floor": "floor",
    "cap": "safe cap",
    "default": "no data",
    "unresolved": "unverified",
}

# Binding tiers (``cons_src``/``risky_src``), strongest first: the rung that
# produced the number. Floor tiers are PairFloors._last_src's tags.
PAIR_SRC_VOCAB = ("mined", "strict", "reference", "calib", "prod_lat",
                  "legacy", "pooled-loop",
                  "dep-table", "issue", "law", "lift", "clamp",
                  "cap", "rootmax", "classmax",
                  "dep-default", "issue-default",
                  "none", "unknown")

# Tiers that do not measure the pair: safe over-estimates and defaults.
PAIR_SRC_NO_EVIDENCE = frozenset(("cap", "rootmax", "classmax",
                                  "dep-default", "issue-default"))

_SALIENT = None


def _salient_mods():
    global _SALIENT
    if _SALIENT is None:
        import analyze_deps
        _SALIENT = analyze_deps.SALIENT_MODS
    return _SALIENT


def _sig_drops(text: str) -> list:
    """Modifiers of ``text`` that sig_key granularity discards; ``[]`` only
    when the sig is the full mnemonic ("this exact form")."""
    _g, _opc, _root, mods, _ops = sass_rw.parse_inst(normalize_text(text))
    sal = _salient_mods()
    return [m for m in mods if m not in sal]


def _all_mods(text: str) -> list:
    _g, _opc, _root, mods, _ops = sass_rw.parse_inst(normalize_text(text))
    return list(mods)


def _merged_drops(ptext: str, ctext: str) -> list:
    """sig drops of both sides of a pair key, deduped, producer first."""
    pd = _sig_drops(ptext)
    return pd + [d for d in _sig_drops(ctext) if d not in pd]


def _kind_of(reg: str) -> str:
    if reg.startswith("UP"):
        return "UP"
    if reg.startswith("UR"):
        return "UR"
    if reg and reg[0] == "P":
        return "P"
    return "R"


def _sig_of(text: str) -> str:
    import analyze_deps
    return analyze_deps.classify_cached(text)[2]


def _raw_rung(tbl, pj: str, ck: str, kind: str = "R",
              urmove: bool = False, pfs=None) -> dict:
    """Mirror of Tables.raw_latency's ladder over the engine's own dicts:
    ``{rung, key, value}``, value including its adjustments. Callers pin it
    against ``tbl.raw_latency(...)`` and report 'unresolved' on disagreement."""
    import stall_knobs
    plus1 = 1 if (tbl.conservative and not stall_knobs.NO_PLUS1) else 0
    if kind != "R":
        v = tbl.raw_pair.get(f"{pj}|{kind}|{ck}")
        if v is not None:
            return {"rung": "pair", "key": f"raw_pair[{pj}|{kind}|{ck}]",
                    "value": tbl._u2v(pj, ck, kind, v, urmove, pfs)}
        v = tbl.raw_prod.get(f"{pj}|{kind}")
        if v is not None:
            if kind in ("P", "UP") and \
                    ck.split(".", 1)[0] not in tbl.P_FAST_CONS:
                v = max(v, 13)
            return {"rung": "prod", "key": f"raw_prod[{pj}|{kind}]",
                    "value": tbl._u2v(pj, ck, kind, v + plus1, urmove, pfs)}
    v = tbl.raw_pair.get(f"{pj}|{ck}")
    if v is not None:
        return {"rung": "legacy-mixed", "key": f"raw_pair[{pj}|{ck}]",
                "value": tbl._u2v(pj, ck, kind, v, urmove, pfs)}
    v = tbl.raw_pair.get(f"{pj}|R|{ck}")
    if v is not None:
        return {"rung": "legacy-R", "key": f"raw_pair[{pj}|R|{ck}]",
                "value": tbl._u2v(pj, ck, kind, v, urmove, pfs)}
    sv = tbl.raw_sparse.get(f"{pj}|{kind}|{ck}")
    v = tbl.raw_prod.get(pj)
    rung, key = "prod-root", f"raw_prod[{pj}]"
    if v is None:
        v = tbl.raw_prod.get(f"{pj}|R")
        key = f"raw_prod[{pj}|R]"
    if v is None:
        rung, key, v = "default", None, (8 if plus1 else 4)
    else:
        v = v + plus1
    if sv is not None and sv > v:
        rung, key, v = "sparse", f"raw_sparse[{pj}|{kind}|{ck}]", sv
    return {"rung": rung, "key": key,
            "value": tbl._u2v(pj, ck, kind, v, urmove, pfs)}


def _dep_rung(tbl, cls: str, pj: str, ck: str) -> dict:
    """Mirror of Tables.dep_offset for waw/war (default 1); same pin contract."""
    import stall_knobs
    plus1 = 1 if (tbl.conservative and not stall_knobs.NO_PLUS1) else 0
    pair = tbl.waw_pair if cls == "waw" else tbl.war_pair
    prod = tbl.waw_prod if cls == "waw" else tbl.war_prod
    v = pair.get(f"{pj}|{ck}")
    if v is not None:
        return {"rung": "pair", "key": f"{cls}_pair[{pj}|{ck}]", "value": v}
    v = prod.get(pj)
    if v is not None:
        return {"rung": "prod", "key": f"{cls}_prod[{pj}]",
                "value": v + plus1}
    return {"rung": "default", "key": None, "value": 1 + plus1}


def _base_gap_rung(tbl, sig: str, root: str) -> dict:
    """Mirror of Tables.base_gap's 4-rung ladder; same pin contract."""
    import stall_knobs
    v = tbl.fixed_stall.get(root)
    if v is not None:
        return {"rung": "fixed", "key": f"fixed_stall[{root}]", "value": v}
    v = tbl.min_after.get(sig)
    if v is not None:
        return {"rung": "min_after", "key": f"min_after[{sig}]", "value": v}
    v = tbl.min_after_root.get(root)
    if v is not None:
        return {"rung": "min_after_root", "key": f"min_after_root[{root}]",
                "value": v}
    return {"rung": "default", "key": None,
            "value": 2 if (tbl.conservative
                           and not stall_knobs.NO_PLUS1) else 1}


def _pooled_note(drops) -> str:
    if not drops:
        return "; operand-kind layouts pooled (stall tables never key "\
               "operand kinds)"
    return "; modifiers {%s} pooled, and operand-kind layouts pooled" \
        % ", ".join(drops)


def _ev_null(layer=None, detail="") -> dict:
    return {"level": "unresolved", "key": None, "key_granularity": None,
            "key_drops": None, "binding_layer": layer, "detail": detail,
            "src": "unknown", "srcs": []}


def _dep_record_evidence(rec, tbl, texts: list, ev: dict) -> dict:
    c = rec.cause or {}
    dk = (c.get("dep") or "").upper()
    if c.get("law"):
        ev.update(level="law", src="law",
                  detail="set by a named scheduling law: %s" % c["law"])
        return ev
    if dk == "GUARD":
        ev.update(level="law", src="law",
                  detail="predicate-guard latency law (a guard read gates "
                         "at issue)")
        return ev
    pi = c.get("prod_i")
    if pi is None and c.get("prod_t") == 0:
        pi = 0
    if pi is None or not (0 <= pi < len(texts) - 1):
        ev["detail"] = "dep provenance unresolved (producer row unknown)"
        return ev
    psig = _sig_of(texts[pi])
    csig = _sig_of(texts[1])
    kind = _kind_of(c.get("reg") or "")
    lat = c.get("lat")
    if dk == "RAW":
        import predict_stall
        import stall_laws
        urmove = bool(stall_laws.URMOVE_RE.match(texts[1]))
        # the producer's full sig: the base edge charges its full-sig floor
        from mine_floors_strict import full_sig
        pfs = full_sig(texts[pi])
        info = _raw_rung(tbl, psig, csig, kind, urmove, pfs)
        engine_v = tbl.raw_latency(psig, csig, kind, urmove=urmove, pfs=pfs)
        silicon = silicon_rules.raw_evidence(tbl.arch, psig, csig, kind) or {}
        measured = silicon.get('cycles')
        if measured is not None and lat == engine_v == measured:
            proxy = silicon.get('proxy_consumer')
            ev.update(level="law", src="law", key="silicon:MOV-proxy" if proxy else "silicon:measured",
                      proxy_consumer=proxy,
                      detail="%s dependency floor: %s→%s %s, %s cycles; stronger operand/sequence constraints remain applicable"
                      % ("MOV-derived LOP3 estimate" if proxy else "Measured silicon",
                         psig, csig, kind, measured))
            return ev
        # the base edge charges the full-sig floor (raw_prod_floors), so
        # the rung below would name a table cell the row raised
        pcy = silicon_rules.raw_prod_floor(tbl.arch, pfs, kind, csig)
        if pcy is not None and lat == engine_v == pcy and \
                _raw_rung(tbl, psig, csig, kind, urmove)["value"] < pcy:
            ev.update(level="law", src="law", key="silicon:prod",
                      detail="Measured producer floor (raw_prod_floors): %s -> every consumer %s, "
                             "%s cycles" % (pfs, kind, pcy))
            return ev
    elif dk in ("WAW", "WAR"):
        cls = dk.lower()
        info = _dep_rung(tbl, cls, psig, csig)
        pair = tbl.waw_pair if cls == "waw" else tbl.war_pair
        prod = tbl.waw_prod if cls == "waw" else tbl.war_prod
        engine_v = tbl.dep_offset(pair, prod, psig, csig, 1)
    else:
        ev["detail"] = "unknown dependency kind %r" % dk
        return ev
    if info["value"] != engine_v:
        # the mirror no longer matches the engine's ladder: unresolved
        ev["detail"] = ("provenance unresolved: ladder reader (%s) disagrees "
                        "with the engine (%s) for %s|%s|%s"
                        % (info["value"], engine_v, psig, kind, csig))
        return ev
    if lat != engine_v:
        # an overlay inside dep_earliest moved the edge off the table value:
        # do not claim a rung
        ev.update(level="law", src="law",
                  detail="engine adjustment %s the table value (law/width/"
                         "pump overlay): edge latency %s vs table %s for "
                         "%s->%s %s"
                         % ("above" if (lat or 0) > engine_v else "below",
                            lat, engine_v, psig, csig, dk))
        return ev
    rung = info["rung"]
    # every rung but the last is a table; the last is the engine's constant
    ev["src"] = "dep-default" if rung == "default" else "dep-table"
    merged = _merged_drops(texts[pi], texts[1])
    pdrops = _sig_drops(texts[pi])
    if rung == "pair" or (rung == "legacy-R" and kind == "R"):
        # the kind-exact sig-pair row (kind R spells it "PJ|R|CJ")
        ev.update(level=("measured-mnemonic" if not merged
                         else "measured-sig"),
                  key=info["key"], key_granularity="sig", key_drops=merged,
                  detail="tightest spacing NVIDIA's compiler ships for "
                         "%s->%s %s (>=30 observed pairs)%s"
                         % (psig, csig, dk, _pooled_note(merged)))
    elif rung in ("legacy-mixed", "legacy-R"):
        # a non-matching-kind row served the lookup: kind is pooled away
        ev.update(level="measured-sig", key=info["key"],
                  key_granularity="sig", key_drops=merged,
                  detail="tightest spacing NVIDIA's compiler ships for "
                         "%s->%s %s (%s table row serving a %s operand — "
                         "operand kind pooled)%s"
                         % (psig, csig, dk,
                            "legacy mixed-kind" if rung == "legacy-mixed"
                            else "R-kind", kind, _pooled_note(merged)))
    elif rung == "sparse":
        ev.update(level="measured-sparse", key=info["key"],
                  key_granularity="sig", key_drops=merged,
                  detail="tightest observed spacing for %s->%s %s, but seen "
                         "fewer than 30 times — thin sample%s"
                         % (psig, csig, dk, _pooled_note(merged)))
    elif rung in ("prod", "prod-root"):
        ev.update(level="measured-producer", key=info["key"],
                  key_granularity="prod-sig", key_drops=pdrops,
                  detail="producer %s's latency is measured; this %s "
                         "consumer pairing was never observed%s%s"
                         % (psig, csig,
                            " (+1 conservative pad)" if tbl.conservative
                            else "",
                            " (kind-pooled producer row)"
                            if rung == "prod-root" else ""))
    else:                                   # 'default'
        ev.update(level="default",
                  detail="no table entry at any granularity for %s->%s %s — "
                         "the engine's built-in default (%d): an assumption "
                         "with a safety margin, not a measurement"
                         % (psig, csig, dk, info["value"]))
    return ev


_FLOOR_LEVEL = {"mined": "floor", "strict": "floor", "reference": "floor",
                "calib": "floor", "prod_lat": "floor", "legacy": "floor",
                "pooled-loop": "floor",
                "cap": "cap", "rootmax": "cap", "classmax": "cap"}
_FLOOR_GRAN = {"mined": "sig", "strict": "full-mnemonic",
               "reference": "full-mnemonic", "calib": "full-mnemonic",
               "prod_lat": "prod-sig", "legacy": "sig", "pooled-loop": "sig",
               "cap": "class", "rootmax": "root", "classmax": "class"}


def _floor_record_evidence(rec, tbl, texts: list, ev: dict) -> dict:
    c = rec.cause or {}
    src = c.get("src")
    level = _FLOOR_LEVEL.get(src)
    if level is None:
        ev["detail"] = "floor tier with unknown src %r" % (src,)
        return ev
    cls = rec.layer.split(":", 1)[1].replace("-loop", "")
    proot, croot = c.get("prod_root", "?"), c.get("cons_root", "?")
    floor = c.get("floor")
    clamp = (", clamped to %d" % rec.value
             if isinstance(floor, int) and rec.value < floor else "")
    pi, ci = c.get("prod"), c.get("cons")
    key = None
    drops = None
    detail = ""
    have_rows = (isinstance(pi, int) and isinstance(ci, int)
                 and 0 <= pi < len(texts) and 0 <= ci < len(texts))
    if src in ("mined", "legacy", "pooled-loop") and have_rows:
        psig, csig = _sig_of(texts[pi]), _sig_of(texts[ci])
        kind = _kind_of(c.get("reg") or "")
        key = (f"floors_full[raw][{psig}|{kind}|{csig}]" if cls == "raw"
               else f"floors_full[{cls}][{psig}|{csig}]")
        drops = _merged_drops(texts[pi], texts[ci])
        detail = ("raised to the tightest spacing NVIDIA's own schedules "
                  "ever use for this %s pair (mined floor %s%s)%s"
                  % (cls.upper(), floor, clamp, _pooled_note(drops)))
        if src == "pooled-loop":
            detail = "loop-carried " + detail
    elif src == "cap":
        pfl = getattr(tbl, "pair_floors", None)
        key = ("PAIR_CLASS_CAPS[%s]" % cls
               if pfl is None or pfl.classcap is None
               else "classcap[%s]" % cls)
        detail = ("unknown-pair conservative cap (%s%s): %s->%s %s spacing "
                  "was never directly measured — a deliberate safe "
                  "over-estimate, not a measurement"
                  % (floor, clamp, proot, croot, cls.upper()))
    elif src == "rootmax":
        key = "rootmax[%s][%s->%s]" % (cls, proot, croot)
        detail = ("conservative estimate: the widest %s->%s spacing NVIDIA "
                  "ever needed (rootmax %s%s) — not a measurement of this "
                  "pair" % (proot, croot, floor, clamp))
    elif src == "classmax":
        key = "classmax[%s][%s]" % (cls, proot)
        detail = ("conservative estimate: the widest spacing seen for %s's "
                  "class (classmax %s%s) — not a measurement of this pair"
                  % (proot, floor, clamp))
    elif src == "strict":
        key = "floors_strict[%s]" % cls
        drops = []
        detail = ("raised to the strict full-mnemonic floor (%s%s; every "
                  "modifier of both mnemonics preserved; operand-kind "
                  "layouts still pooled)" % (floor, clamp))
    elif src == "reference":
        key = "reference[%s]" % cls
        detail = ("raised to the reference kernel's own NVIDIA spacing for "
                  "this pair (%s%s)" % (floor, clamp))
    elif src == "calib":
        key = "floors_calib[%s]" % cls
        detail = ("NVIDIA-calibrated clean-window spacing (%s%s)"
                  % (floor, clamp))
    elif src == "prod_lat":
        key = "prod_lat[%s]" % proot
        detail = ("%s's measured result-ready latency backstop (%s%s); this "
                  "exact consumer pairing is not measured"
                  % (proot, floor, clamp))
    # ``src`` is PairFloors._last_src from the binding record, passed verbatim
    ev.update(level=level, key=key, key_granularity=_FLOOR_GRAN[src],
              key_drops=drops, detail=detail, src=src)
    return ev


def _issue_record_evidence(rec, tbl, texts: list, ev: dict) -> dict:
    sig = _sig_of(texts[0])
    root = sig.split(".", 1)[0]
    info = _base_gap_rung(tbl, sig, root)
    if info["value"] != tbl.base_gap(sig, root):
        ev["detail"] = ("issue-gap provenance unresolved: base_gap reader "
                        "disagrees with the engine (ladder drift?)")
        return ev
    if rec.value != info["value"]:
        # the greedy pipe-interval placement, clamped below the table gap
        ev.update(level="law", src="law",
                  detail="%s (pipe placement binds at %d; per-op table gap "
                         "%d)" % (rec.note or "pipe issue interval",
                                  rec.value, info["value"]))
        return ev
    rung = info["rung"]
    ev["src"] = "issue-default" if rung == "default" else "issue"
    if rung == "fixed":
        ev.update(level="law", key=info["key"], key_granularity="root",
                  detail="fixed structural stall convention after %s "
                         "(fixed_stall table)" % root)
    elif rung == "min_after":
        drops = _sig_drops(texts[0])
        ev.update(level="measured-producer", key=info["key"],
                  key_granularity="sig", key_drops=drops,
                  detail="minimum issue gap NVIDIA's compiler ships after "
                         "%s (producer-only: the follower is not keyed)%s"
                         % (sig, _pooled_note(drops)))
    elif rung == "min_after_root":
        drops = _all_mods(texts[0])
        ev.update(level="measured-producer", key=info["key"],
                  key_granularity="root", key_drops=drops,
                  detail="minimum issue gap NVIDIA's compiler ships after "
                         "%s at root granularity%s"
                         % (root, _pooled_note(drops)))
    else:
        ev.update(level="default",
                  detail="no issue-gap table entry at any granularity — the "
                         "engine's built-in default (%d)" % info["value"])
    return ev


def _record_evidence(rec, tbl, texts: list) -> dict:
    """One ledger record -> one evidence block (DESIGN_CONFIDENCE §3.2)."""
    layer = rec.layer
    ev = _ev_null(layer, rec.note or layer)
    if layer.startswith("dep:"):
        return _dep_record_evidence(rec, tbl, texts, ev)
    if layer.startswith("floor:"):
        return _floor_record_evidence(rec, tbl, texts, ev)
    if layer == "lift":
        import stall_reasons
        tier = (rec.cause or {}).get("tier")
        ev.update(level="lift", src="lift", key="pred_floors[tier %s]" % tier,
                  key_granularity="class",
                  detail="raised to the stall percentile NVIDIA itself "
                         "emits in this context (%s) — imitation of "
                         "compiler behavior, not a measured requirement of "
                         "this pair"
                         % stall_reasons.ReasonLog._lift_tier(tier))
        return ev
    if layer == "issue":
        return _issue_record_evidence(rec, tbl, texts, ev)
    # named rules and conventions: the engine's own note is the description
    ev["level"] = "law"
    ev["src"] = "law"
    return ev


def _src_of(block) -> Optional[str]:
    """The frozen binding tier of an evidence block, or None; an unknown tag
    maps to ``unknown`` so no client renders it as measured."""
    if not isinstance(block, dict):
        return None
    src = block.get("src")
    return src if src in PAIR_SRC_VOCAB else "unknown"


def _srcs_of(blocks) -> list:
    """Distinct tiers of every co-held record, strongest first, so a
    no-evidence rung behind a stronger co-holder still shows."""
    seen = {_src_of(b) for b in blocks}
    return [s for s in PAIR_SRC_VOCAB if s in seen]


def _strongest(blocks: list) -> dict:
    best = min(blocks, key=lambda b: _LEVEL_ORDER.index(b["level"]))
    others = sorted({b["binding_layer"] for b in blocks
                     if b is not best and b["binding_layer"]})
    if others:
        best["detail"] += " (co-held with: %s)" % ", ".join(others)
    best["srcs"] = _srcs_of(blocks)
    return best


def _clamp_block(mx: int, stall0: int, best: dict, derived: bool) -> dict:
    # "clamp": the number is the encoding limit; the tier stays in ``detail``
    return {"level": "cap", "key": "encoding-clamp[15/11]",
            "key_granularity": "default", "key_drops": None, "src": "clamp",
            "srcs": [s for s in PAIR_SRC_VOCAB
                     if s == "clamp" or s in (best.get("srcs") or ())],
            "binding_layer": best["binding_layer"], "derived": derived,
            "detail": "requirement %d exceeds the encodable stall field — "
                      "clamped to %d; underlying: %s"
                      % (mx, stall0, best["detail"])}


def _column_evidence(reasons, texts: list, tbl, stall0: int,
                     derived: bool = False) -> dict:
    """Evidence for stall[0] from the engine's ledger; ties go to the strongest."""
    held, mx = reasons.coheld(0)
    if not held:
        out = _ev_null(None, "no recorded requirements (structural)")
        out["src"] = "none"
        out["srcs"] = ["none"]
        out["derived"] = derived
        return out
    best = _strongest([_record_evidence(r, tbl, texts) for r in held])
    if mx > stall0:
        # the constraints exceed the 4-bit stall field: the encoding clamp
        return _clamp_block(mx, stall0, best, derived)
    best["derived"] = derived
    return best


def _derived_risky(reasons, texts: list, tbl, risky0: int) -> dict:
    """Risky-column evidence: the conservative ledger minus ``lift`` records,
    flagged ``derived``; ``unresolved`` when that does not explain the number."""
    recs = [r for r in reasons._lb(reasons.stall[0]) if r.layer != "lift"]
    tag = " — derived from the conservative ledger (risky = lift ablated)"
    if recs:
        mx = max(r.value for r in recs)
        held = [r for r in recs if r.value == mx]
        best = _strongest([_record_evidence(r, tbl, texts) for r in held])
        if mx == risky0:
            best["derived"] = True
            best["detail"] += tag
            return best
        if mx > risky0 and risky0 in (11, 15):
            out = _clamp_block(mx, risky0, best, True)
            out["detail"] += tag
            return out
    out = _ev_null(None,
                   "risky (%d) is not explained by the conservative ledger "
                   "minus the lift — provenance unknown, number still the "
                   "engine's" % risky0)
    out["derived"] = True
    return out


# --- attest join (form axis — separate from the pair-timing axis) ----------

_ATTEST_MOD = {"tried": False, "mod": None}

_ATTEST_NULL = {"variant_attested": None, "variant_rows": None, "combo": None,
                "combo_attested": None, "combo_rows": None,
                "available": False}


def _attest(arch: str, root: Optional[str] = None):
    """The corpus_attest Attestation for ``arch``, or None when absent."""
    m = _ATTEST_MOD
    if not m["tried"]:
        m["tried"] = True
        try:
            import corpus_attest
            m["mod"] = corpus_attest
        except Exception:                   # noqa: BLE001 — degrade silently
            m["mod"] = None
    if m["mod"] is None:
        return None
    try:
        return m["mod"].load(arch, root)
    except Exception:                       # noqa: BLE001 — degrade silently
        return None


def _head_combo(sass: str) -> str:
    """The modifiers of an instruction's head, the key of corpus_attest's head_combos:
    "HI.U32" for "@P0 IMAD.HI.U32 R1, ...", "" for a bare opcode."""
    toks = sass.split()
    if toks and toks[0].startswith("@"):
        toks = toks[1:]
    if not toks:
        return ""
    return toks[0].split(".", 1)[1] if "." in toks[0] else ""


def _attest_join(arch: str, vk: Optional[str], first_text: str,
                 root: Optional[str] = None) -> dict:
    """Form-axis provenance: variant rows and exact-modifier rows; null when
    the artifact or vk is missing."""
    att = _attest(arch, root)
    out = dict(_ATTEST_NULL)
    if att is None:
        return out
    out["available"] = True
    out["combo"] = _head_combo(first_text)
    if vk:
        rows = att.rows_vk(vk)
        out["variant_attested"] = rows > 0
        out["variant_rows"] = rows
        if out["combo"] is not None:
            crows = att.rows_head_combo(vk, out["combo"])
            out["combo_attested"] = crows > 0
            out["combo_rows"] = crows
    return out


def _data_provenance(arch: str) -> dict:
    """Bundle provenance, and whether the conservative floor tier has any keys
    for this arch, so cap-15s never pass for data."""
    import predict_stall
    from rsi_core import paths as rsi_paths
    out = {"bundle": rsi_paths.sched_data_dir(),
           "tables_note": None, "floors_present": False, "attest_arch": arch}
    try:
        tbl = _scheduler(arch, "conservative")._tbl
    except PairStallError:
        return out
    try:
        meta = predict_stall._load_json_cached(tbl._path).get("_meta") or {}
        note = meta.get("provenance")
        if note is not None and not isinstance(note, str):
            note = json.dumps(note)
        out["tables_note"] = note
    except Exception:                       # noqa: BLE001 — note is optional
        pass
    ff = None
    pfl = getattr(tbl, "pair_floors", None)
    if pfl is not None:
        ff = pfl.full
    elif getattr(tbl, "floors_full", None):
        ff = tbl.floors_full
    if ff:
        out["floors_present"] = any(
            k[0] == arch
            for cls in ("raw", "waw", "war")
            for k in (ff.get(cls) or ()))
    return out


def _risky_reasons(cons, texts: list, want: Optional[list]):
    """The real risky-leg schedule of ``texts`` with its reason ledger, or None
    when it does not reproduce ``want``. It reruns the conservative Scheduler
    with predict_stall's global lift off, as schedule_kernel_diff does; the
    caller holds _ENGINE_LOCK and ``finally`` restores the switch."""
    import predict_stall
    saved = predict_stall.LIFT_OFF
    try:
        predict_stall.LIFT_OFF = True
        kr = cons.schedule_kernel(texts, [0, 0, 0], want_barriers=True,
                                  want_reasons=True)
    except Exception:                   # noqa: BLE001 — claim degrades, never dies
        return None
    finally:
        predict_stall.LIFT_OFF = saved
    if list(kr.stalls[:2]) != list(want or []):
        return None                     # cannot pin -> claim nothing
    return kr


def attach_evidence(payload: dict, arch: str,
                    vk: Optional[str] = None) -> dict:
    """Attach per-column evidence, binding tiers, the attest block and
    ``data_provenance`` to a predict_pairs payload in place. A scenario whose
    re-run differs gets ``evidence_error`` instead. ``vk`` drives the
    variant-level attest join."""
    if not isinstance(payload, dict) or payload.get("ok") is not True:
        return payload
    arch = canonical_arch(arch)
    if vk is None:
        vk = payload.get("vk")
    att_block = _attest_join(arch, vk, payload.get("first_text") or "")
    with _ENGINE_LOCK:
        cons = _scheduler(arch, "conservative")
        exact = None
        if payload.get("exact_error") is None \
                and "exact" in (payload.get("modes") or []):
            try:
                exact = _scheduler(arch, "exact")
            except PairStallError:
                exact = None
        for r in payload.get("results") or []:
            r["attest"] = dict(att_block)
            r["evidence"] = None
            r["evidence_error"] = None
            r["cons_src"] = r["risky_src"] = None
            r["cons_srcs"] = r["risky_srcs"] = None
            if r.get("na_reason") is not None or not r.get("second_text"):
                continue
            texts = [r["first_text"], r["second_text"], "EXIT"]
            try:
                ks = cons.schedule_kernel(texts, [0, 0, 0],
                                          want_barriers=True,
                                          want_reasons=True)
            except Exception as e:          # noqa: BLE001 — claim fails closed
                r["evidence_error"] = \
                    "conservative reasons re-run failed: %s" % e
                continue
            if list(ks.stalls[:2]) != list(r["stalls"] or []):
                r["evidence_error"] = (
                    "conservative re-run stalls %s != payload stalls %s — "
                    "evidence withheld (numbers stand)"
                    % (list(ks.stalls[:2]), r["stalls"]))
                continue
            kx = None
            if exact is not None and r.get("stalls_exact") is not None:
                try:
                    kx = exact.schedule_kernel(texts, [0, 0, 0],
                                               want_barriers=True,
                                               want_reasons=True)
                except Exception as e:      # noqa: BLE001
                    r["evidence_error"] = \
                        "exact reasons re-run failed: %s" % e
                    continue
                if list(kx.stalls[:2]) != list(r["stalls_exact"]):
                    r["evidence_error"] = (
                        "exact re-run stalls %s != payload stalls_exact %s "
                        "— evidence withheld (numbers stand)"
                        % (list(kx.stalls[:2]), r["stalls_exact"]))
                    continue
            kr = _risky_reasons(cons, texts, r.get("stalls_risky"))
            ev = {
                "cons": _column_evidence(ks.reasons, texts, cons._tbl,
                                         r["stalls"][0]),
                "risky": _derived_risky(ks.reasons, texts, cons._tbl,
                                        r["stalls_risky"][0]),
                "exact": (_column_evidence(kx.reasons, texts, exact._tbl,
                                           r["stalls_exact"][0])
                          if kx is not None else None),
                # The authority for the risky tier: the inferred "risky" block
                # cannot see records only the lift-off run has.
                "risky_actual": (
                    _column_evidence(kr.reasons, texts, cons._tbl,
                                     r["stalls_risky"][0])
                    if kr is not None else None),
            }
            r["evidence"] = ev
            # Promote the binding tier to the top level for every client;
            # ``*_srcs`` lets a co-held no-evidence rung raise the warning.
            rblk = ev["risky_actual"] or ev["risky"]
            r["cons_src"] = _src_of(ev["cons"])
            r["cons_srcs"] = list(ev["cons"].get("srcs") or ())
            r["risky_src"] = _src_of(rblk)
            r["risky_srcs"] = list(rblk.get("srcs") or ())
    payload["data_provenance"] = _data_provenance(arch)
    return payload


# --- variant spread (Q4) ---------------------------------------------------

def _vk_sort_key(vk: str):
    head, _, rest = vk.partition(".")
    try:
        return (0, int(head), rest)
    except ValueError:
        return (1, 0, vk)


def _spread_col(vals: list):
    """vals = [(value, text, vk)] in deterministic (sorted-vk) order."""
    if not vals:
        return None
    vmin = min(v for v, _t, _k in vals)
    vmax = max(v for v, _t, _k in vals)
    if vmin == vmax:
        return {"varies": False, "value": vmin}
    mn = next(x for x in vals if x[0] == vmin)
    mx = next(x for x in vals if x[0] == vmax)
    return {"varies": True, "min": vmin, "max": vmax,
            "min_vk": mn[2], "min_text": mn[1],
            "max_vk": mx[2], "max_text": mx[1]}


def opcode_spread(arch: str, samples: dict,
                  scenario_ids: Sequence[str] = SCENARIO_IDS,
                  opcode: Optional[str] = None) -> dict:
    """Do the scenario answers vary across an opcode's variants? ``samples``:
    vk -> sample_disasm. The engine runs once per distinct normalized text
    (key dedup is unsound, DESIGN_CONFIDENCE §4.1); N/A scenarios are counted
    per vk. Numbers only."""
    arch = canonical_arch(arch)
    _scheduler(arch, "conservative")        # learned_rw width fidelity
    ids = tuple(scenario_ids)
    for sid in ids:
        if sid not in SCENARIO_IDS:
            raise PairStallError(f"unknown scenario id {sid!r}")
    by_text = {}  # normalized text -> [vk, ...]
    bad_vks = []  # unusable sample: na everywhere
    for vk in sorted(samples, key=_vk_sort_key):
        t = samples[vk]
        try:
            nt = normalize_text(t) if t else None
        except PairStallError:
            nt = None
        if nt is None:
            bad_vks.append(vk)
            continue
        by_text.setdefault(nt, []).append(vk)
    exact_error = None
    per_text = {}                           # text -> {sid: result} | None
    for nt in by_text:
        try:
            scs = build_scenarios(nt, ids)
        except PairStallError:
            per_text[nt] = None
            continue
        results, xerr = predict_scenarios(arch, scs)
        if xerr and exact_error is None:
            exact_error = xerr
        per_text[nt] = {r["id"]: r for r in results}
    if opcode is None:
        for nt in by_text:
            _g, _opc, root, _m, _o = sass_rw.parse_inst(nt)
            opcode = root
            break
    per_scenario = {}
    for sid in ids:
        vals = {"cons": [], "risky": [], "exact": []}
        na_vks = list(bad_vks)
        for nt, vks in by_text.items():
            res = per_text[nt]
            r = res.get(sid) if res else None
            if r is None or r["na_reason"] is not None:
                na_vks.extend(vks)
                continue
            rep = vks[0]                    # deterministic representative
            vals["cons"].append((r["stalls"][0], nt, rep))
            vals["risky"].append((r["stalls_risky"][0], nt, rep))
            if r["stalls_exact"] is not None:
                vals["exact"].append((r["stalls_exact"][0], nt, rep))
        na_vks.sort(key=_vk_sort_key)
        per_scenario[sid] = {
            "cons": _spread_col(vals["cons"]),
            "risky": _spread_col(vals["risky"]),
            "exact": _spread_col(vals["exact"]),
            "n_na": len(na_vks),
            "na_vks_sample": na_vks[:3],
        }
    return {"opcode": opcode, "arch": arch,
            "n_variants": len(samples), "n_texts": len(by_text),
            "exact_error": exact_error, "per_scenario": per_scenario}


def _human_table(payload: dict, show_ev: bool = False) -> str:
    lines = [f"arch {payload['arch']}  first: {payload['first_text']}"]
    if payload.get("exact_error"):
        lines.append(f"exact mode unavailable: {payload['exact_error']}")
    dp = payload.get("data_provenance")
    if dp and dp.get("floors_present") is False:
        lines.append("conservative floors absent in this data bundle — "
                     "cons/risky fall back to safe caps for dependent pairs")
    cols = ("scenario", "follower", "cons", "risky", "src", "exact", "sb",
            "note/na")
    if show_ev:
        cols = ("scenario", "follower", "cons", "risky", "src", "exact", "sb",
                "ev", "note/na")

    def _ev_chip(r):
        if r.get("evidence_error"):
            return "?"
        ev = r.get("evidence")
        if not ev or not ev.get("cons"):
            return "-"
        return EVIDENCE_CHIPS.get(ev["cons"]["level"], "?")

    def _one_src(src, srcs):
        """``src``, plus ``(+cap)`` when a no-evidence rung co-held the value."""
        if src is None:
            return "?"
        hidden = [s for s in (srcs or ())
                  if s != src and s in PAIR_SRC_NO_EVIDENCE]
        return src if not hidden else "%s(+%s)" % (src, ",".join(hidden))

    def _src_cell(r):
        """The cons tier, or ``cons|risky`` when the columns differ."""
        cs, rs = r.get("cons_src"), r.get("risky_src")
        if cs is None and rs is None:
            return "-"
        c = _one_src(cs, r.get("cons_srcs"))
        s = _one_src(rs, r.get("risky_srcs"))
        return c if c == s else f"{c}|{s}"

    seen_noev = set()
    rows = []
    for r in payload["results"]:
        if r["na_reason"] is not None:
            row = [r["id"], "--", "--", "--", "--", "--", "--", r["na_reason"]]
            if show_ev:
                row.insert(7, "--")
            rows.append(tuple(row))
            continue
        exact = ("-" if r["stalls_exact"] is None
                 else str(r["stalls_exact"][0]))
        sb = f"SB{r['barriers']['wrtdb'][0]}" if r["scoreboarded"] else "-"
        extra = r["note"] or ""
        if r["id"] == "custom" and r["shared_regs"]:
            shared = f"[shared: {', '.join(r['shared_regs'])}]"
            extra = f"{extra} {shared}" if extra else shared
        seen_noev.update({s for s in
                          (list(r.get("cons_srcs") or ())
                           + list(r.get("risky_srcs") or ())
                           + [r.get("cons_src"), r.get("risky_src")])
                          if s in PAIR_SRC_NO_EVIDENCE})
        row = [r["id"], r["second_text"], str(r["stalls"][0]),
               str(r["stalls_risky"][0]), _src_cell(r), exact, sb, extra]
        if show_ev:
            row.insert(7, _ev_chip(r))
        rows.append(tuple(row))
    widths = [max(len(cols[i]), max((len(row[i]) for row in rows),
                                    default=0)) for i in range(len(cols))]
    lines.append("  ".join(c.ljust(widths[i]) for i, c in enumerate(cols)))
    for row in rows:
        lines.append("  ".join(cell.ljust(widths[i])
                               for i, cell in enumerate(row)).rstrip())
    if seen_noev:
        lines.append("src %s = no-evidence safety value — NOT a measurement "
                     "of this pair" % "/".join(
                         s for s in PAIR_SRC_VOCAB if s in seen_noev))
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="pair_stall",
        description=__doc__.split("\n\n")[0],
        epilog="Exit codes: 0 ok; 2 input error; 3 engine/arch unavailable.")
    ap.add_argument("--arch", required=True,
                    help="engine arch (sm_103a, sm_120a, ...; aliases ok)")
    ap.add_argument("--first", required=True, metavar="SASS",
                    help="first instruction text (guard/';' tolerated)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--second", metavar="SASS",
                   help="custom follower text (custom scenario only)")
    g.add_argument("--preset", choices=("fma", "lop3", "same"),
                   help="run only this follower's indep+dep scenarios")
    g2 = ap.add_mutually_exclusive_group()
    g2.add_argument("--dep", action="store_true",
                    help="dependent only (with --second: force dependency)")
    g2.add_argument("--indep", action="store_true",
                    help="independent only (with --second: force disjoint)")
    ap.add_argument("--no-exact", action="store_true",
                    help="skip the exact-mode column")
    ap.add_argument("--evidence", action="store_true",
                    help="add the per-scenario evidence chip column "
                         "(measured / safe cap / no data ...) to the table; "
                         "the `src` binding-tier column is always shown")
    ap.add_argument("--json", action="store_true",
                    help="print the full JSON payload (evidence + attest + "
                         "cons_src/risky_src + data_provenance included)")
    args = ap.parse_args(argv)

    scenario_ids = None
    second = None
    dep = None
    if args.second is not None:
        second = args.second
        dep = True if args.dep else False if args.indep else None
    else:
        ids = (list(SCENARIO_IDS) if args.preset is None
               else [f"{args.preset}_indep", f"{args.preset}_dep"])
        if args.dep:
            ids = [i for i in ids if i.endswith("_dep")]
        elif args.indep:
            ids = [i for i in ids if i.endswith("_indep")]
        scenario_ids = ids
    try:
        payload = predict_pairs(args.arch, args.first,
                                scenario_ids=scenario_ids,
                                second_text=second, dep=dep,
                                want_exact=not args.no_exact)
    except PairStallError as e:
        print(f"pair_stall: {e}", file=sys.stderr)
        return 3 if e.unavailable else 2
    # The evidence layer always runs (~13 ms warm), so no bare 15 passes for a
    # measured one; its failure degrades to numbers without tiers.
    try:
        payload = attach_evidence(payload, args.arch)
    except PairStallError as e:
        print(f"pair_stall: evidence layer unavailable ({e}) — numbers shown "
              f"without binding tiers", file=sys.stderr)
    except Exception as e:              # noqa: BLE001 — the CLAIM may fail
        print(f"pair_stall: evidence layer unavailable "
              f"({type(e).__name__}: {e}) — numbers shown without binding "
              f"tiers", file=sys.stderr)
    for _r in payload.get("results") or []:
        for _k in ("evidence", "evidence_error", "attest",
                   "cons_src", "risky_src", "cons_srcs", "risky_srcs"):
            _r.setdefault(_k, None)
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(_human_table(payload, show_ev=args.evidence))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
