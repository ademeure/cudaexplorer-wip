"""The pipeline's one result shape (contract §9) and what it carries beyond the bytes: the refusal coding,
the ``unverified_schedule`` markers of raw-word and below-contract builds, the verification scope and
KernelBox's verdict stamp."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from . import patch as patch_mod
from .errors import STAGE_CODES, InlineSassError
from .syntax import FLOOR_SCHED_MODES, HARDWARE_SCHED_MODE, UNSAFE_SCHED_MODE, canonical_mode


@dataclass
class InlineSassResult:
    """The one result shape of the pipeline (contract §9)."""
    ok: bool
    code: str                       # PASS | REFUSED_*
    reason: str = ""
    detail: Dict[str, Any] = field(default_factory=dict)
    manifest: Dict[str, Any] = field(default_factory=dict)
    instances: List[Dict[str, Any]] = field(default_factory=list)
    marked_source: Optional[bytes] = field(default=None, repr=False)
    cubin_a: Optional[bytes] = field(default=None, repr=False)
    cubin_b: Optional[bytes] = field(default=None, repr=False)
    sha_a: Optional[str] = None
    sha_b: Optional[str] = None
    regcount: Dict[str, Any] = field(default_factory=dict)
    sched: Dict[str, Any] = field(default_factory=dict)
    line_map: Dict[str, Any] = field(default_factory=dict)  # PatchResult.line_map (contract §13)
    timings_ms: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    # "verified", or "pending" under verify="deferred": ``verify_cb()`` then runs the staged gates on
    # cubin_b (a plain attribute, so the result stays JSON-safe). The gates check bytes, never the schedule.
    verification: Dict[str, Any] = field(default_factory=dict)
    # each block's rows with the spans they shipped with (pin_notes.block_spans)
    spans: Dict[str, Any] = field(default_factory=dict)
    # a schedule nobody verified against the floors
    unverified_schedule: Optional[Dict[str, Any]] = None
    # KernelBox's verdict on cubin_b: {state, line, header} (stamp_verdict)
    verdict: Optional[Dict[str, Any]] = None
    # a functions=[...] build: each other function still holding marker loops -> its block ids
    unpatched_functions: Dict[str, List[int]] = field(default_factory=dict)
    # each function whose #NAME rows read a define -> {NAME: the value bound} (sass_defines.py)
    sass_defines: Dict[str, Dict[str, str]] = field(default_factory=dict)

    def explain(self) -> Optional[Dict[str, Any]]:
        """A scheduling refusal in the author's terms (sched_explain.explain_refusal), or None."""
        if self.ok or self.code != "REFUSED_SCHED":
            return None
        from .sched_explain import explain_refusal
        try:
            return explain_refusal(self.detail, self.reason,
                                   mode=str((self.sched or {}).get("mode") or ""),
                                   manifests=[self.manifest] if self.manifest else None)
        except Exception:               # the words must never hide the refusal
            return None

    def summary(self) -> str:
        """One line; a refusal names its cause (a lone ``...failed:`` line is joined to the next)."""
        if not self.ok:
            ex = self.explain()
            if ex and ex.get("headline"):
                return f"inline-sass {self.code}: {ex['headline']}"
            lines = [ln.strip() for ln in (self.reason or "").splitlines() if ln.strip()]
            head = lines[0] if lines else "(the engine gave no reason)"
            if head.endswith(":") and len(lines) > 1:
                nxt = lines[1]
                head = f"{head} {nxt[:400]}" + ("..." if len(nxt) > 400 else "")
            return f"inline-sass {self.code}: {head}"
        fns = sorted({i["function"] for i in self.instances})
        total = self.timings_ms.get("total")
        nvcc = self.timings_ms.get("nvcc")
        parts = [
            f"inline-sass PASS: {len(self.instances)} instance(s) in {len(fns)} function(s)",
            f"mode={self.sched.get('mode')} tier={self.sched.get('tier')}",
        ]
        if self.sha_a and self.sha_b:
            parts.append(f"sha {self.sha_a[:12]} -> {self.sha_b[:12]}")
        if total is not None:
            tail = f"total {total:.0f} ms"
            if nvcc is not None:
                tail += f" (nvcc {nvcc:.0f}, engine {total - nvcc:.0f})"
            parts.append(tail)
        return "; ".join(parts)

    def refusal_lines(self) -> List[str]:
        """What the CLI prints under :meth:`summary`: a refusal's explained dependencies and the engine's
        words, or an unverified PASS's findings."""
        out: List[str] = []
        if self.ok:
            u = self.unverified_schedule
            v = self.verdict
            if v and v.get("state") != "verified":
                out.append(f"  schedule: {v.get('line')}" + (f" ({v['why']})" if v.get("why") else ""))
            if u:
                out.append(f"  UNVERIFIED SCHEDULE ({u.get('kind')}): {u.get('reason')}")
                if u.get("kind") == "below_contract" and u.get("note"):
                    out.append(f"    {u['note']}")
                for d in u.get("deps") or []:
                    if isinstance(d, dict) and d.get("sentence"):
                        out.append(f"    - {d['sentence']}")
                        if d.get("fix"):
                            out.append(f"      fix: {d['fix']}")
            return out
        ex = self.explain()
        if ex:
            out.append("  why (the scheduler's records, in the source's terms):")
            for d in ex.get("deps") or []:
                out.append(f"    - {d.get('sentence')}")
                if d.get("fix"):
                    out.append(f"      fix: {d['fix']}")
            if ex.get("forceable"):
                out.append("    every dependency is a floor rule: --force builds it anyway, "
                           "marked unverified")
            elif ex.get("unforceable"):
                out.append(f"    --force cannot build it: {ex['unforceable']}")
        if self.reason:
            out.append("  reason (the engine's words):")
            out += [f"    {ln}" for ln in self.reason.rstrip().splitlines()]
        return out

    def to_json_dict(self) -> Dict[str, Any]:
        """JSON-safe view: bytes fields become sizes."""
        d = asdict(self)
        for k in ("marked_source", "cubin_a", "cubin_b"):
            v = d.pop(k)
            d[k + "_bytes"] = None if v is None else len(v)
        return d


def refusal_result(stage: str, err: BaseException, **ctx: Any
                   ) -> InlineSassResult:
    """One refusal coded by stage (contract §9); the error's own code wins when it maps. Words verbatim."""
    code = None
    detail: Dict[str, Any] = {"stage": stage}
    if isinstance(err, InlineSassError):
        code = STAGE_CODES.get(err.code)
        detail.update(err.to_payload())
    if code is None:
        code = STAGE_CODES.get(stage, "REFUSED_PATCH")
    detail.update(ctx)
    return InlineSassResult(ok=False, code=code, reason=str(err), detail=detail)


def verification_scope(status: str, sched: Dict[str, Any]) -> Dict[str, str]:
    """What a patch's verification covered: ``bytes`` is the redump byte-verify plus the
    oracle gate; ``schedule`` is floor-checked, below-contract or unchecked (exact), never re-verified."""
    by_status = {"verified": "verified", "passed": "verified", "pending": "pending", "failed": "failed"}
    sched = sched or {}
    layer = sched.get("floor_layer")
    if layer is None and canonical_mode(sched.get("mode")) in FLOOR_SCHED_MODES:
        layer = "conservative"
    # a floor layer we cannot see is not claimed
    return {"bytes": by_status.get(status, status),
            "schedule": ("floor-checked" if layer == "conservative" else
                         "below-contract" if layer == "below_contract" else "unchecked")}


def below_contract_marker(records: List[Dict[str, Any]],
                          base: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The ``unverified_schedule`` of a below-contract build (``sched(nvidia_mimicry+rows)`` or
    ``sched(hardware)``): KernelBox's below-contract pairs merged per (form, row), never guaranteed however
    clean a stress run. ``variant`` names the mode, so a reader tells the two apart. A ``base`` marker (raw
    words) keeps its kind and gains the label's fields: combined, never replaced."""
    pairs: Dict[Any, Dict[str, Any]] = {}
    digests = sorted({r.get("law_digest") for r in records if r.get("law_digest")})
    # a record from before hardware mode names no mode: it was nvidia_mimicry+rows' (unsafe_measured)
    variant = HARDWARE_SCHED_MODE if any(canonical_mode(r.get("mode")) == HARDWARE_SCHED_MODE
                                         for r in records) else UNSAFE_SCHED_MODE
    for rec in records:
        for p in rec.get("pairs") or ():
            # per (form, row): one pair may carry two rows (a WAW and a RAW)
            q = pairs.setdefault((p["form"], p.get("row")), {**p, "classes": [], "sites": 0})
            q["classes"] = sorted(set(q["classes"]) | set(p.get("classes") or ()))
            q["sites"] += int(p.get("sites") or 0)
            q["observed"] = min(q["observed"], p["observed"])
    rows = sorted(pairs.values(), key=lambda p: (p["form"], str(p.get("row"))))
    # The UI describes the schedule. The pairs retain the observed values for readers who need them.
    summary = "; ".join(f"{p['form']} {'/'.join(p['classes'])} spaced below NVIDIA's {p['contract']} "
                        f"cycles ({p['sites']} site(s))" for p in rows)
    changed = sum(int(r.get("changed_rows") or 0) for r in records)
    whole = any(r.get("scope") == "whole-kernel" for r in records)
    if whole:
        moved = ""
        reason = "The hardware preset can schedule the whole kernel below NVIDIA's spacing."
    elif variant == HARDWARE_SCHED_MODE:
        moved = (f"{changed} filled row(s) run tighter than the nvidia_mimicry fill. " if changed
                 else "No filled row went below the nvidia_mimicry fill. ")
        reason = "sched(hardware) may space the block's fixed-latency reads tighter than NVIDIA's contract"
    else:
        moved = f"{changed} row(s) pass nvidia_mimicry's floors only changed. " if changed else ""
        reason = f"sched({UNSAFE_SCHED_MODE}) runs rows tighter than NVIDIA's contract"
    note = ((f"{summary}. " if summary else "") + moved
            + "Not guaranteed: validate the kept build under stress (kbox climb "
              "validate --unsafe); a new timing law or driver needs a new validation.")
    label = {"guaranteed": False, "variant": variant, "pairs": rows,
             "sites": None if whole else sum(p["sites"] for p in rows),
             "law_digest": digests[0] if len(digests) == 1 else digests}
    if whole:
        census = next((r["reason"] for r in records if r.get("reason")), None)
        if census:
            label["summary"] = census
            reason += " " + census
    if base:
        out = dict(base, **label)
        out["note"] = " ".join(x for x in (base.get("note"), "Below NVIDIA's contract "
                               f"on purpose (sched({variant})): " + note) if x)
        return out
    return {"kind": "below_contract", "shipped_mode": variant, "reason": reason,
            **label, "deps": [], "note": note}


def raw_unverified(sched: Dict[str, Any], manifests: Any) -> Dict[str, Any]:
    """The ``unverified_schedule`` of a raw-word build (INLINE_SASS_RAW.md §7); the floor audit's findings
    are its deps."""
    out: Dict[str, Any] = {"kind": "raw_words", "reason": "raw words: schedule pinned as written", "deps": []}
    audit = (sched or {}).get("audit") or {}
    if audit.get("error"):
        raise InlineSassError(
            "raw_audit_incomplete",
            f"the read-only floor audit of the raw words did not complete: "
            f"{audit['error']}. A raw-word build never ships without its audit",
            detail={"error": audit["error"]})
    try:
        from .sched_explain import audit_unverified
        au = audit_unverified(sched, manifests)
    except Exception as e:               # fail closed
        raise InlineSassError(
            "raw_audit_incomplete",
            f"the read-only floor audit of the raw words could not be read: "
            f"{type(e).__name__}: {e}") from None
    if au:
        out["deps"] = list(au.get("deps") or [])
        for k in ("changes", "note"):
            if au.get(k):
                out[k] = au[k]
    return out


def marker_kinds(u: Any) -> List[str]:
    """The kinds a schedule marker carries, including a lowering combined with raw words or force."""
    if not isinstance(u, dict):
        return []
    kinds = [u.get("kind"), (u.get("also") or {}).get("kind") if isinstance(u.get("also"), dict) else None]
    if "pairs" in u or "law_digest" in u:
        kinds.append("below_contract")
    return list(dict.fromkeys(str(k) for k in kinds if k))


def stamp_verdict(res: Any, record: bool = True,
                  settled: Optional[Dict[str, Any]] = None) -> None:
    """Record a PASS's marker kinds as provenance in KernelBox's verdict store (information only: nothing
    here makes bytes verified) and set ``res.verdict`` to the store's word. ``settled``: a deferred check's
    result ({ok, error?}), which replaces the apply's "still running" reason."""
    if not getattr(res, "ok", False) or not getattr(res, "cubin_b", None):
        return
    try:
        se = patch_mod._kbox()
    except InlineSassError:
        res.verdict = {"state": "unverified", "line": "unverified (no kerneltools here: no verdict store)"}
        return
    from rsi_core.idwalk import Unusable     # kerneltools imports rsi_core, so it is here too
    u = res.unverified_schedule
    kinds = marker_kinds(u)
    try:
        if kinds and record:
            bc = (res.sched or {}).get("below_contract")
            se.record_write(res.cubin_b, kinds=kinds, sites=u.get("sites"),
                            law_digest=u.get("law_digest"), tool="inline SASS",
                            inputs=[res.cubin_a] if res.cubin_a else [],
                            below_contract=[{k: x[k] for k in ("kernel", "mode", "pairs", "sites",
                                                               "law_digest") if k in x}
                                            for x in bc or () if isinstance(x, dict)],
                            forced=[{k: f[k] for k in ("code", "message", "line", "block")
                                     if k in f} for f in u.get("forced") or ()
                                    if isinstance(f, dict)])
        v = se.cubin_verdict(res.cubin_b)
    except (OSError, ValueError, Unusable) as e:
        # a store that fails reads unverified, and so does a libidwalk that cannot walk the
        # verifier's trees, its text naming the fix
        res.verdict = {"state": "unverified", "line": "unverified (verdict store: %s)" % e,
                       **se.verdict_explain({"state": "unverified"},
                                            why="the verdict store could not be read: %s" % e)}
        return
    res.verdict = {"state": v["state"], "line": se.verdict_line(v), "header": se.verdict_header(v)}
    why = ((res.sched or {}).get("verdict") or {}).get("unverified_why")
    # not verified: apply-project's reason (else the store's) and the next step
    explained = se.verdict_explain(v, why=why or None) or {}
    if settled is not None and explained.get("pending"):
        why = ("the deferred check passed, but it did not record these bytes "
               "as verified here" if settled.get("ok") else
               "the deferred check failed: %s"
               % (settled.get("error") or "it returned no verdict"))
        explained = se.verdict_explain(v, why=why) or {}
    res.verdict.update(explained)
