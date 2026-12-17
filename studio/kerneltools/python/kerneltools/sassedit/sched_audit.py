"""Read-only audits of the words a fill ships: NVIDIA's contract, the exact floor audit, the
below_contract label."""
from __future__ import annotations

import json
import os
import re

def contract_arch(arch) -> str | None:
    """The fleet member an arch spelling names (``f`` reads as ``a``), or None."""
    from rsi_core.arches import ALL_ARCHS, canonical_arch
    a = canonical_arch(str(arch or ""), alias=True)
    if a and a.endswith("f") and a[:-1] + "a" in ALL_ARCHS:
        a = a[:-1] + "a"
    return a if a in ALL_ARCHS else None


# the shipped sm_120a table holds 17,084 keys, a re-mine over a partial pool 903; code, so a
# re-pin cannot lower it
CONTRACT_MIN_KEYS = 8000


def _contract_table_facts(pos) -> tuple:
    from kerneltools.sassedit import identity as _identity
    key = (pos, tuple(_identity.stat_key(pos) or ()))
    memo = _identity._memo("contract_table")
    got = memo.get(key)
    if got is None:
        md5 = _identity.content_sha(pos, "md5")
        with open(pos, encoding="utf-8") as f:
            archs = json.load(f).get("archs") or {}
        got = (md5, {a: len(r) if isinstance(r, dict) else 0 for a, r in archs.items()})
        memo.clear()
        memo[key] = got
    return got


def _positions_disagree(vs, carch) -> str | None:
    """Why the contract table cannot be trusted for ``carch``, or None; the arches come from code, never
    the law's pins."""
    from rsi_core.arches import ALL_ARCHS
    from kerneltools.sassedit import identity as _identity
    pos = vs.positions_path()
    law = os.path.join(os.path.dirname(pos), "law.json")
    try:
        key = (law, tuple(_identity.stat_key(law) or ()))
        memo = _identity._memo("lawpins")
        pins = memo.get(key)
        if pins is None:
            with open(law, encoding="utf-8") as f:
                doc = json.load(f)
            pins = {}
            for a, ent in (doc.get("archs") or {}).items():
                p = (((ent.get("_contract") or {}).get("source") or {}).get("floors")
                     or {}).get("positions") or {}
                if p.get("md5"):
                    pins[a] = (p["md5"], tuple(k for k in p if k in ALL_ARCHS))
            memo.clear()
            memo[key] = pins
    except (OSError, ValueError, AttributeError) as e:
        return "the timing law (%s) cannot be read: %s" % (law, e)
    try:
        code = getattr(vs.timing_module("contract"), "LAW_ARCHS")
        required = {contract_arch(a) for a in code}
    except Exception as e:
        return "the contract's code (timing/contract.py LAW_ARCHS) cannot be read: %s" % e
    if None in required:
        return "contract.LAW_ARCHS names an arch the fleet does not know: %s" % (code,)
    try:
        got, counts = _contract_table_facts(pos)
    except (OSError, ValueError, AttributeError) as e:
        return "the contract table (%s) cannot be read: %s" % (pos, e)
    pinned = {a for _md5, archs in pins.values() for a in archs}
    n = counts.get(carch, 0)
    if carch not in pinned and carch not in required:
        if n:
            return ("the contract table has %d %s keys the timing law does not pin" % (n, carch))
        return None
    if carch not in pinned:
        return ("the timing law does not pin the %s contract table its code requires "
                "(contract.LAW_ARCHS)" % carch)
    md5 = next(m for m, archs in pins.values() if carch in archs)
    if got != md5:
        return ("the contract table %s is not the one the timing law was built from "
                "(md5 %s, the law pins %s)" % (pos, got, md5))
    if not n:
        return "the contract table has no %s rows, though the timing law pins them" % carch
    if n < CONTRACT_MIN_KEYS:
        return ("the contract table holds %d %s keys, fewer than the %d a whole re-mine "
                "gives (CONTRACT_MIN_KEYS): a partial pool's table" % (n, carch,
                                                                     CONTRACT_MIN_KEYS))
    return None


def _contract_guard(arch):
    """(contract_violations, the fleet arch, its SM number) when NVIDIA's contract can judge ``arch``, else
    the audit's answer as a dict (state unknown or n/a)."""
    def unknown(why):
        return {"state": "unknown", "sites": None, "reason": why}
    ss = _sched._sass_sched()
    carch = contract_arch(arch)
    if carch is None:
        return unknown("unknown arch %r" % (arch,))
    why = _positions_disagree(ss, carch)
    if why:
        return unknown(why)
    if ss.contract_floors(carch) is None:
        return {"state": "n/a", "sites": 0, "reason": "%s has no NVIDIA contract" % arch}
    m = re.fullmatch(r"sm_(\d+)a?", carch)
    if not m:
        return unknown("unknown arch %r" % (arch,))
    return ss.contract_violations, carch, int(m.group(1))


def contract_sites(words: list[int], guard: tuple) -> tuple[list[str], list]:
    """(texts, the reads ``words`` space below NVIDIA's contract) for one kernel, judged by a
    ``_contract_guard`` triple; each read is contract_violations' ``(writer, reader, register, spacing,
    contract, rows, span)``."""
    cv, carch, sm = guard
    from sass_sched import full_sig
    from sass_sched.api import classify_cached, decode_ctrl, refine_metas
    with _session.material(sm):
        texts = _text._sched_texts(words)
    metas = refine_metas(texts, [classify_cached(t) for t in texts])
    return texts, cv(carch, texts, metas, [full_sig(t) for t in texts],
                     [decode_ctrl(x >> 64) for x in words], [16 * i for i in range(len(words))])


def contract_audit(data: bytes, arch: str) -> dict:
    """NVIDIA's contract (verify_schedule.contract_violations) over every ``.text`` section of ``data``."""
    from kerneltools.sassedit import verdict as _verdict
    secs = _verdict.text_sections(data)
    if not secs:
        return {"state": "unknown", "sites": None, "reason": "not a cubin with .text sections"}
    guard = _contract_guard(arch)
    if isinstance(guard, dict):
        return guard
    kernels = {}
    for name, w in secs.items():
        words = [int.from_bytes(w[i:i + 16], "little") for i in range(0, len(w) - 15, 16)]
        got = contract_sites(words, guard)[1]
        if got:
            kernels[name[6:]] = [{"writer": v[0], "reader": v[1], "reg": v[2],
                                  "spacing": v[3], "contract": v[4]} for v in got]
    sites = sum(len(v) for v in kernels.values())
    return {"state": "unsafe" if sites else "clean", "sites": sites, "kernels": kernels,
            "reason": ("%d read(s) below NVIDIA's contract" % sites) if sites
            else "every read meets NVIDIA's contract"}


def audit_pinned_rows(words: list[int], *, sm: int | None, label: str,
                      origins: list[str] | None,
                      explicit_rows: frozenset[int],
                      pre_edit_words: list[int] | None = None) -> dict | None:
    """exact has no floor layer: audit its pinned edit with the read-only nvidia_mimicry ladder, noting
    each finding as ``sched_audit``."""
    audit = _sched.exact_floor_audit(words, sm=sm, label=label, origins=origins,
                                     explicit_rows=explicit_rows, pre_edit_words=pre_edit_words)
    if audit is not None:
        _session.note("sched_audit", audit)
    return audit


def _additive_clean(words: list[int], *, sm, label: str, origins, explicit_rows, mode: str,
                    pristine_words, copy_of, waive_floors: bool = False,
                    stores_private: bool = False, free_rows=frozenset()) -> bool:
    """True when the additive tier's read-only fill of ``words`` changes no word, and the pristine
    waiver, judging its failure with the fill's own inputs (``pristine_words``, ``waive_floors``,
    ``stores_private``, ``copy_of``), would waive every record it refuses on: the records a fill made
    with the waiver armed leaves to it (sass_sched.ptxas_records). Those words were made on those
    terms, so the audit judges them on the same terms, and "clean" means exactly that the waiver
    would take them; anything else and the audit runs as before. ``free_rows``: the rows the fill
    freed; the refill pins them like every row, and its guard counts them as moved, as the fill's
    did."""
    from kerneltools.sassedit import sched_waiver as _waiver
    if pristine_words is None or origins is None:
        return False
    try:
        # everything, the engine's load included: a failure here lets the audit run as before, which
        # reports it as data
        arch = _sched._sched_arch_for_sm(sm)
        if arch is None:
            return False
        texts = _text._sched_texts(words)
        with _sched._ENGINE_LOCK:
            engine = _sched.load_sched_engine(arch, mode)
            if not _sched._takes_kwarg(engine, "additive"):
                return False
            ptxas = _sched._ptxas_of(texts, origins, pristine_words, copy_of)
            if ptxas is None:
                return False
            his = [w >> 64 for w in words]
            addrs = [16 * i for i in range(len(words))]
            moved = frozenset(int(i) for i in free_rows or () if 0 <= int(i) < len(words))
            reference = _sched._fill_reference(texts, his, origins, set(), explicit_rows, pristine_words)
            rec: list = []
            # no raise: the refill pins every row, so it cannot vouch for a window holding a row the
            # fill freed, as the fill did, and a raise there would pad a record the waiver takes.
            # A record the fill met by a raise is met in these words already
            got, _tier, _f = engine.fill_ladder(
                texts, his, addrs, free=set(), explicit_pin=explicit_rows, reference=reference,
                tiers=("minimal-pin",), raise_reference=False,
                ptxas=ptxas, additive=True, additive_fallback=False, failed_results=rec,
                **_sched._lepc_kw(engine),
                **({"moved": moved} if moved and _sched._takes_kwarg(engine, "moved") else {}))
    except Exception:  # noqa: BLE001 -- the audit then runs as before
        return False
    if got is not None:
        return list(got.packed_his(his)) == his
    if len(rec) != 1:
        return False
    name, r = rec[0]
    try:
        unchanged = list(r.packed_his(his)) == his
    except Exception:  # noqa: BLE001
        return False
    if not unchanged:
        return False
    try:
        if not copy_of and _waiver.refused_for_inserted_rows(r, origins):
            # a record on a row with no pristine origin, which the waiver surely refuses: asking it only takes
            # time (about 4 s a kernel on the owner's mxchain_lab_epi), and the audit runs as after its refusal
            return False
        # the waiver's own judgement, quietly: it notes nothing, and a refusal is a dict of why
        judged = _waiver._waiver_tier(
            engine, name, r, texts=texts, his=his, addrs=addrs, origins=origins,
            pristine_words=pristine_words, arch=arch, floors=waive_floors, cache={},
            stores_private=stores_private, copy_of=copy_of)
    except Exception:  # noqa: BLE001 -- the audit then runs as before
        return False
    return bool(judged) and not isinstance(judged, dict)


def exact_floor_audit(words: list[int], *, sm: int | None, label: str,
                      origins: list[str] | None,
                      explicit_rows: frozenset[int], mode: str = "nvidia_mimicry",
                      pristine_words: list[int] | None = None,
                      copy_of: dict | None = None, waive_floors: bool = False,
                      stores_private: bool = False, free_rows=frozenset(),
                      pre_edit_words: list[int] | None = None,
                      raise_reference: bool = True) -> dict | None:
    """``audit_pinned_rows``'s audit as data when the read-only ladder finds anything, else None (D145).
    ``raise_reference`` False keeps the ladder from raising the compiler's stalls, so a pair a raise
    would pad is an infeasibility, not a change.
    ``pristine_words``: the fill had the pristine waiver armed (with ``waive_floors`` and
    ``stores_private`` as the fill had them, and ``free_rows`` the rows it freed), so records the
    waiver would take are no finding (``_additive_clean``)."""
    if pristine_words is not None and _additive_clean(
            words, sm=sm, label=label, origins=origins, explicit_rows=explicit_rows, mode=mode,
            pristine_words=pristine_words, copy_of=copy_of, waive_floors=waive_floors,
            stores_private=stores_private, free_rows=free_rows):
        return None
    rec = _session._RECORD.get()
    # copies keep the audit's rows out of the fill's list facts
    keep = None if rec is None else {
        k: (list(v) if isinstance(v, list) else v)
        for k in ("sched_refusal", "sched_raised", "sched_restalled", "sched_law_kept")
        for v in (rec.facts.get(k),)}
    out = None
    error = None
    sink: dict = {}
    try:
        out, _tier = _sched.reschedule_pending_rows(
            list(words), [], sm=sm, label=label, explicit_rows=explicit_rows,
            origins=origins, tiers=("minimal-pin",), mode=mode,
            refusal_sink=sink, pre_edit_words=pre_edit_words, raise_reference=raise_reference)
    except Exception as exc:
        error = exc
    refusal = sink.get("record")
    if rec is not None:
        # the audit's own facts are not this call's outcome
        for k, v in keep.items():
            if v is None:
                rec.facts.pop(k, None)
            else:
                rec.facts[k] = v
    if error is not None and _sched.is_budget_refusal(error):
        # an audit that could not finish is no audit: the build refuses by name rather than ship
        raise error
    audit = dict(refusal) if isinstance(refusal, dict) else {
        "label": str(label), "kernel": _sched._label_kernel(label), "mode": mode,
        "n": len(words), "infeasibilities": []}
    audit["changes"] = []
    audit["error"] = None
    if error is not None and not audit.get("infeasibilities"):
        audit["error"] = f"audit failed: {type(error).__name__}: {error}"
    if out is not None:
        from kerneltools.sassedit import cubin
        for i, (a, b) in enumerate(zip(words, out)):
            if a == b:
                continue
            ca, cb = _asm._control_from_word(a), _asm._control_from_word(b)
            ch = {"row": i}
            for f in cubin.SCHED_FIELDS:
                if ca.get(f) != cb.get(f):
                    ch[f] = [ca.get(f), cb.get(f)]
            if len(ch) == 1:
                ch["word"] = ["0x%032x" % a, "0x%032x" % b]
            audit["changes"].append(ch)
        if len(out) != len(words):
            audit["error"] = (f"audit failed: the ladder returned {len(out)} "
                              f"words for {len(words)}")
    if audit.get("infeasibilities") or audit["changes"] or audit["error"]:
        return audit
    return None


def _cross_form_explains(row, cls, ti: str, tj: str, reg) -> bool:
    return _sched._sass_sched().unsafe_explains(row, cls, ti, tj, reg)


def _finding_class(r: dict) -> str:
    rule = str(r.get("rule") or "")
    if rule == "loop_carried":
        # repair's name for a back-edge pair
        m = re.search(r"loop-carried (RAW|WAW|WAR)\b", r.get("note") or "")
        return m.group(1).lower() if m else rule
    if rule == "raw_or_dep":
        return str(r.get("dep") or rule).lower()
    if rule == "contract":
        # the contract guard checks RAW only
        return "raw"
    return "raw" if rule.startswith("raw") else rule.split("-")[0]


def below_contract_audit(words: list[int], *, sm: int | None, label: str,
                         origins: list[str] | None,
                         explicit_rows: frozenset[int], pristine_words: list[int] | None = None,
                         copy_of: dict | None = None, waive_floors: bool = False,
                         stores_private: bool = False, free_rows=frozenset(),
                         pre_edit_words: list[int] | None = None) -> dict:
    """The label of words an nvidia_mimicry+rows fill shipped: its own ladder must find nothing, and each
    nvidia_mimicry finding must be a whitelisted row. Any ``unexplained`` finding refuses the build."""
    arch = _sched._sched_arch_for_sm(sm)
    if arch is None:
        raise _common.refusal("sched", f"{label}: cubin SM unknown: cannot label "
                                       f"an {_sched.UNSAFE_MODE} build")
    unsafe = _sched.load_sched_engine(arch, _sched.UNSAFE_MODE).unsafe
    # no raise: a pair below the safe floor must stand as a record the label can name, never as a
    # change the safe ladder padded
    kw = dict(sm=sm, label=label, origins=origins, explicit_rows=explicit_rows,
              pristine_words=pristine_words, copy_of=copy_of, waive_floors=waive_floors,
              stores_private=stores_private, free_rows=free_rows, pre_edit_words=pre_edit_words,
              raise_reference=False)
    left = _sched.exact_floor_audit(words, mode=_sched.UNSAFE_MODE, **kw) or {}
    safe = _sched.exact_floor_audit(words, mode=_sched.VERIFIED_MODE, **kw) or {}

    def key(r):
        # an unsafe-ladder WAW must not hide the safe ladder's RAW on the same pair
        return (r.get("rule"), r.get("i"), r.get("j"), r.get("reg"), r.get("dep"))

    def said(r):
        return (r.get("text") or f"{r.get('rule')} {r.get('i')} -> {r.get('j')} on "
                f"{r.get('reg')}: {r.get('achieved')} < {r.get('floor')}").splitlines()[0]

    def judged(audit):
        # the reference-overlay attempt judges exactly the edited windows; the reference-free rerun also
        # lists NVIDIA's unchanged ones (SHF -> I2FP at 4 against a mined 8)
        recs = list(audit.get("infeasibilities") or ())
        ref = [r for r in recs if any(str(t).endswith("+reference") for t in r.get("tiers") or ())]
        return ref if ref else recs
    lrec = judged(left)
    unexplained = [said(r) for r in lrec]
    unexplained += [f"row {c.get('row')} passes the {_sched.UNSAFE_MODE} floors only changed"
                    for c in left.get("changes") or ()]
    for k in ("error",):
        if left.get(k) or safe.get(k):
            unexplained.append(str(left.get(k) or safe.get(k)))
    seen = {key(r) for r in lrec}
    texts = _sched.decode_texts(words, sm)
    from sass_sched import full_sig
    pairs: dict = {}
    for r in judged(safe):
        if key(r) in seen:
            continue
        i, j = r.get("i"), r.get("j")
        cls = _finding_class(r)
        fi, fj = (full_sig(texts[x]) if isinstance(x, int) and 0 <= x < len(texts) else None
                  for x in (i, j))
        if fi is not None and fi == fj:
            form, row = fi, unsafe.forms.get(fi)
        elif fi is not None and fj is not None:
            # a cross-form row: the pair in the row's measured operand shape on a shared register
            form, row = "%s>%s" % (fi, fj), getattr(unsafe, "pairs", {}).get((fi, fj, cls))
            if row is not None and not _cross_form_explains(row, cls, texts[i], texts[j], r.get("reg")):
                row = None
        else:
            form, row = None, None
        if row is None or cls not in row[3]:
            unexplained.append(said(r) + " (not a whitelisted row)")
            continue
        # a pair may carry two rows, each with its own value and contract
        p = pairs.setdefault((form, row[2]), {"form": form, "observed": row[0], "contract": row[1],
                                    "row": row[2], "classes": [], "sites": 0, "_seen": set()})
        if cls not in p["classes"]:
            p["classes"].append(cls)
        # repair and verify name the same window twice
        site = (min(i, j), max(i, j), r.get("reg"))
        if site not in p["_seen"]:
            p["_seen"].add(site)
            p["sites"] += 1
    for p in pairs.values():
        p.pop("_seen")
    out = sorted(pairs.values(), key=lambda p: (p["form"], p["row"]))
    return {"kind": "below_contract", "guaranteed": False, "mode": _sched.UNSAFE_MODE,
            "label": str(label), "pairs": out, "sites": sum(p["sites"] for p in out),
            # rows nvidia_mimicry would change and the measured rows' ladder would not
            "changed_rows": len(safe.get("changes") or ()),
            "law_digest": unsafe.law_digest, "unexplained": unexplained}


def owned(owner, text: str) -> str:
    """A finding's words led by whose finding it is, as the mixed mode labels it ("yours: ..." or
    "compiled: ..."). With no ``owner`` (every other preset) the words are unchanged."""
    return text if owner is None else "%s: %s" % (owner, text)


def _sched_refusal_record(label: str, mode: str, free, explicit, texts: list,
                          failed: list, failures: list, owner=None) -> dict:
    """A scheduler refusal as data (the ``sched_refusal`` fact), records deduped across tiers with their
    worst floor/achieved. ``unrecorded`` tiers failed with no record: unknown, not clean. ``owner``: the
    mixed mode's labels (sched._PendingFill._owner), a function from a failed result to a labeller of its
    records; each record then carries ``owner``, "compiled" only when every tier that reported it labelled
    it so, and its text starts with that word, so a person reads whose finding it is."""
    def _num(v):
        return None if v is None else int(v)

    def _short(f, a):
        return (f - a) if f is not None and a is not None else -1

    recs: list = []
    by_key: dict = {}
    viol: list = []
    for tier, r in failed:
        label_of = owner(r) if owner is not None else None
        for inf in getattr(r, "infeasibilities", None) or ():
            fl, ach = _num(inf.floor), _num(inf.achieved)
            # Keep different dependency and barrier rules distinct even if their rendered notes match.
            walk_rule = getattr(inf, "walk_rule", None)
            key = (inf.rule, int(inf.i), int(inf.j), inf.reg, inf.note or "", getattr(inf, "dep", None), walk_rule)
            rec = by_key.get(key)
            if rec is None:
                try:
                    text = inf.render(texts)
                except Exception:
                    text = ""
                rec = {"rule": inf.rule, "i": int(inf.i), "j": int(inf.j),
                       "floor": fl, "achieved": ach, "dep": getattr(inf, "dep", None),
                       "reg": inf.reg, "note": inf.note, "text": text,
                       "tiers": [], "per_tier": {}}
                if walk_rule:
                    rec["walk_rule"] = walk_rule
                by_key[key] = rec
                recs.append(rec)
            elif _short(fl, ach) > _short(rec["floor"], rec["achieved"]):
                rec["floor"], rec["achieved"] = fl, ach
                try:
                    rec["text"] = inf.render(texts)
                except Exception:
                    pass
            if tier not in rec["tiers"]:
                rec["tiers"].append(tier)
            rec["per_tier"][tier] = [fl, ach]
            if label_of is not None:
                said = label_of(inf)
                rec["owner"] = "compiled" if said == "compiled" and \
                    rec.get("owner", "compiled") == "compiled" else "yours"
        for v in getattr(r, "pin_violations", None) or ():
            if str(v) not in viol:
                viol.append(str(v))
    for rec in recs:
        rec["text"] = owned(rec.get("owner"), rec["text"])
    # an optional attempt stopped at the repair walk budget failed with no record, and the next one
    # answered: the refusal is judged on the others, so force reads it as it would without the stop
    tiers = [t for t, m in failures if not any(str(x).startswith(_sched._SKIPPED) for x in m or ())]
    raised = [t for t, m in failures if any(str(x).startswith("fill_partial raised") for x in (m or ()))]
    recorded = {t for rec in recs for t in rec["tiers"]} | \
        {t for t, r in failed if getattr(r, "pin_violations", None)}
    return {"label": str(label), "kernel": _sched._label_kernel(label), "mode": mode,
            "n": len(texts), "free": sorted(int(i) for i in free),
            "explicit": sorted(int(i) for i in explicit),
            "tiers": tiers, "raised": raised,
            "unrecorded": [t for t in tiers if t not in recorded],
            "infeasibilities": recs, "pin_violations": viol}


from kerneltools.sassedit import session as _session  # noqa: E402
from kerneltools.sassedit import common as _common  # noqa: E402
from kerneltools.sassedit import text as _text  # noqa: E402
from kerneltools.sassedit import asm as _asm  # noqa: E402
from kerneltools.sassedit import sched as _sched  # noqa: E402
