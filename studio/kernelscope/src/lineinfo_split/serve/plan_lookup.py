"""The plan a GPU verb launches under: found by the kernel's spelling, fresh, evaluated in place
under the subject's lock, or refused before any build (docs/LAUNCH_PLAN.md "Stale evaluations").

``plan_for_launch`` is the entry: the plan's own evaluation first, then one ``[shapes.<name>]``
point of it when the ref names a shape. Hermetic callers (``evaluate=False``) never evaluate:
they get the knowable refusal, else the last evaluation with ``info["pending"]``. A ktime check
(``evaluate=EVALUATE_TOML``) evaluates a stale TOML plan alone, and gets every plan it leaves
unevaluated as ``info["pending"]``, never the 409.
"""
from __future__ import annotations

import contextlib
import os
import time
from dataclasses import dataclass
from typing import Optional

from .. import stages
from ..plan_eval import FORMAT_EXT
from ..seed_policy import FILL_RULES
from . import plan_files, plan_infile_layer, plan_inputs_proof
from .plan_names import (_eval_blocker, _fixes, _inherited_ref, _plan_dir_for, _read_json,
                         _read_text, EVAL_PHASE, is_own_ref, MAIN_PLAN, name_suffix, plan_owner,
                         PLAN_UNEVALUATED, ref_plan_name, ref_shape, shape_not_found,
                         unevaluated_cause, unevaluated_refusal)
from .plan_wire import _note_subject, rules_at_risk, stale_reasons
from .validate import _OpConfig, _ms, checked, Refusal

#: ``evaluate`` for a ktime check: a check is hermetic, so it evaluates a stale plan in place only when
#: the plan is TOML (plan_eval's hermetic rule, serve/op_table.py), and every plan it leaves unevaluated comes
#: back as ``info["pending"]`` with its ``cause``, which the check lists as a blocker (plan_for_launch).
EVALUATE_TOML = "toml"
#: ``evaluate`` for plan_eval of a shape point and for a program save's step plans: it evaluates as True does, and
#: while it waits for the plan's evaluation lock it announces the wait, so that a ktime check holding the lock gives
#: way to it (plan_files.eval_lock's ``announce``). A run, a GPU verb and a check never announce.
EVALUATE_ANNOUNCED = "announced"
#: the longest a check waits for another op's evaluation of the plan, in seconds
CHECK_LOCK_WAIT_S = 20.0
#: the seconds a check gives the plan's lock waits and evaluations together, from the start of its plan lookup:
#: its 60 s target (ktime/check.py CHECK_TARGET_S), which leaves 90 s of its 150 s limit (op_table._TIMEOUT_KTIME_CHECK)
CHECK_EVAL_BUDGET_S = 60.0


@dataclass(frozen=True)
class _CheckEvaluation:
    """``evaluate`` inside :func:`plan_for_launch` for a ktime check (EVALUATE_TOML): ``deadline``
    (time.monotonic) is when its lock waits and evaluations must end."""
    deadline: float


def evaluates(evaluate, fmt: Optional[str]) -> bool:
    """Whether a request whose ``evaluate`` is True, EVALUATE_ANNOUNCED, False or a check's evaluates a stale
    plan of format ``fmt`` in place."""
    if isinstance(evaluate, _CheckEvaluation):
        return fmt == "toml"
    return bool(evaluate)


def _eval_keywords(evaluate) -> dict:
    """What a check adds to plan_files.evaluate_subject_locked: keep the last evaluation when this one fails, and
    stop at the deadline. Every other caller adds nothing."""
    if not isinstance(evaluate, _CheckEvaluation):
        return {}
    return {"keep_on_failure": True, "deadline": evaluate.deadline}


@contextlib.contextmanager
def _plan_lock(evaluate, loc: dict, why: list, label: Optional[str] = None, on_wait=None):
    """The plan's evaluation lock (plan_files.eval_lock), yielding why it is unavailable, or None. A check waits for
    it at most CHECK_LOCK_WAIT_S and never past its deadline, and a wait that runs out, a deadline already passed or
    an unavailable lock is its blocker: on the ``#check`` lane, beside the artifact's own, the lock is all that
    orders it with a save, a build, a run or another check. Every other caller locks as before, and only
    EVALUATE_ANNOUNCED announces its wait."""
    wait_s = None
    if isinstance(evaluate, _CheckEvaluation):
        left = evaluate.deadline - time.monotonic()
        if left <= 0:
            raise _unevaluated(loc, why, label, blocker=_past_deadline(evaluate))
        wait_s = min(CHECK_LOCK_WAIT_S, left)
    with contextlib.ExitStack() as held:
        try:
            degraded = held.enter_context(plan_files.eval_lock(loc["dir"], loc["stem"], on_wait=on_wait,
                                                               wait_s=wait_s,
                                                               announce=evaluate == EVALUATE_ANNOUNCED))
        except plan_files.EvalLockBusy as e:        # only a check's bounded wait raises it
            blocker = (_past_deadline(evaluate) if time.monotonic() >= evaluate.deadline
                       else {"cause": "busy", "error": f"this check {e}"})
            raise _unevaluated(loc, why, label, blocker=blocker) from None
        if degraded and wait_s is not None:
            raise _unevaluated(loc, why, label, blocker={
                "cause": "no_lock", "error": f"{degraded}, and a check evaluates a plan only under that lock"})
        yield degraded


def _past_deadline(evaluate: _CheckEvaluation) -> dict:
    """The blocker of a check that reached its deadline with the plan unevaluated."""
    spent = time.monotonic() - (evaluate.deadline - CHECK_EVAL_BUDGET_S)
    return {"cause": "deadline",
            "error": f"this check had spent {spent:.1f} s of the {CHECK_EVAL_BUDGET_S:.0f} s it gives a plan's "
                     "evaluation, so it left the plan to a run, which evaluates it first under the run's own longer "
                     "time limit"}


class _Unevaluated(Refusal):
    """The 409 plan_unevaluated of a GPU verb, carrying the same facts as the ``pending`` row a ktime check
    takes instead (:func:`plan_for_launch`), and the ``evaluated`` row of a plan this request did evaluate
    before one of its shape points failed."""

    def __init__(self, reply, pending: dict):
        super().__init__(reply)
        self.pending = pending
        self.evaluated = None


def _spellings(function: str, art_fns) -> list:
    """The spellings a plan file may be stored under: the launch-spec symbol first, then as asked."""
    cands = [function]
    if art_fns:
        from .run import launch_spec_key
        key = launch_spec_key({}, art_fns, function)
        if key and key != function:
            cands.insert(0, key)
    return cands


def load_resolved(cfg: _OpConfig, name: str, function: str, plan_ref=None, art_fns=None):
    """The resolved plan -> ``(resolved, dir, refusal)``; the launch-spec symbol is tried first."""
    name = plan_owner(cfg, name)
    d, stem_fn, refusal = _plan_dir_for(cfg, name, plan_ref)
    if refusal is not None:
        return None, None, refusal
    if d is None:
        ref = _inherited_ref(cfg, name, plan_ref, None, None, ())
        if ref is not None:
            return load_resolved(cfg, name, function, ref, art_fns)
        return None, None, None
    cands = _spellings(function, art_fns)
    for fn in cands:
        path = os.path.join(d, stem_fn(fn) + ".resolved.json")
        doc, why = _read_json(path)
        if why is not None:
            return None, None, (500, {"ok": False, "stage": "plan",
                                      "error": f"{why} — re-evaluate or "
                                               "delete the plan"})
        if doc is not None:
            # the nested (target/kernel) layout keeps the plan's own files in the stem's dir
            return doc, os.path.dirname(path), None
    ref = _inherited_ref(cfg, name, plan_ref, d, stem_fn, cands)
    if ref is not None:
        return load_resolved(cfg, name, function, ref, art_fns)
    return None, None, None


def locate(cfg: _OpConfig, name: str, function: str, plan_ref=None, art_fns=None,
           _depth: int = 0):
    """The plan subject a GPU verb reads, found as :func:`load_resolved` finds it -> ``(loc, refusal)``.

    ``loc`` is None for a plan-less kernel; ``loc["body"]`` is the /api/plan_eval subject. A reference
    twin's plan is its kernel's (plan_names.plan_owner). ``loc["src"]`` is the plan file's text and
    ``loc["infile"]`` the kernel's in-file layer under it (serve/plan_infile_layer.py), either None.
    """
    name = plan_owner(cfg, name)
    d, stem_fn, refusal = _plan_dir_for(cfg, name, plan_ref)
    if refusal is not None:
        return None, refusal
    cands = _spellings(function, art_fns)
    places = []
    if d is not None:
        for fn in cands:
            stem = stem_fn(fn)
            sub = {"dir": d, "stem": stem, **_infile_place(cfg, fn, plan_ref)}
            places.append((fn, sub, plan_infile_layer.subject_layer(sub)))
        for fn, sub, layer in places:
            fmt = plan_files.plan_format_of(sub, with_layer=False)
            # an evaluation beside no file is the orphan a run refuses, unless a block is its plan
            if fmt is None and not (os.path.lexists(os.path.join(d, sub["stem"] + ".resolved.json"))
                                    and layer is None):
                continue
            return _loc(name, fn, plan_ref, sub, fmt, layer), None
    ref = _inherited_ref(cfg, name, plan_ref, d, stem_fn, cands)
    if ref is not None and _depth == 0:
        loc, refusal = locate(cfg, name, function, ref, art_fns, _depth + 1)
        if loc is not None or refusal is not None:
            return loc, refusal
    # a kernel whose plan is its #plan block alone: under no plan file, own or inherited
    for fn, sub, layer in places:
        if layer is not None:
            return _loc(name, fn, plan_ref, sub, "toml", layer), None
    return None, None


def _infile_place(cfg: _OpConfig, fn: str, plan_ref) -> dict:
    """Where the in-file layer under the plan a ref names is: the artifact's own plan directory (the
    default), the target's build for a project plan, nowhere for a program step's plan."""
    if is_own_ref(plan_ref):
        return {}
    if "program" in plan_ref:
        return {"infile_dir": None}
    return plan_files.project_infile_place(cfg, plan_ref["project"], plan_ref["target"], fn,
                                           name_suffix(ref_plan_name(plan_ref)))


def _loc(name: str, fn: str, plan_ref, sub: dict, fmt: Optional[str], layer: Optional[dict]) -> dict:
    d, stem = sub["dir"], sub["stem"]
    base = os.path.join(d, stem)
    rj = base + ".resolved.json"
    doc, why = _read_json(rj)
    body, label = _subject_body(name, fn, plan_ref)
    return {"dir": d, "stem": stem, "fmt": fmt,
            "path": base + FORMAT_EXT[fmt] if fmt else None,
            "src": _read_text(base + FORMAT_EXT[fmt]) if fmt else None,
            "infile": layer if fmt else None,
            "rj": rj, "doc": doc, "doc_why": why,
            "pdir": os.path.dirname(rj), "body": body,
            "label": label, "plan_name": ref_plan_name(plan_ref) or MAIN_PLAN}


def _subject_body(name: str, fn: str, plan_ref):
    """``(plan_eval body, label)`` of the plan a ref names."""
    pname = ref_plan_name(plan_ref)
    suffix = name_suffix(pname)
    if not is_own_ref(plan_ref):
        body = {"project": plan_ref["project"], "target": plan_ref["target"], "function": fn}
        label = f"{plan_ref['project']} · {plan_ref['target']} · {fn}{suffix}"
        if "program" in plan_ref:
            label = (f"{plan_ref['project']} · program "
                     f"{plan_ref['program']} · step {plan_ref['step']}")
    else:
        body = {"name": name, "function": fn}
        label = f"{name} · {fn}{suffix}"
    if pname:
        body["plan_name"] = pname
    return body, label


def plan_for_launch(cfg: _OpConfig, name: str, function: str, plan_ref=None,
                    art_fns=None, *, evaluate=True,
                    subject_out: Optional[dict] = None):
    """The plan a GPU verb launches under, at the ref's shape point.

    -> ``(resolved, plan_dir, refusal, info)``.

    ``evaluate``: True evaluates a missing or stale evaluation in place, False never does (a hermetic
    caller), EVALUATE_TOML (a ktime check) evaluates a TOML plan alone, within CHECK_EVAL_BUDGET_S, and
    EVALUATE_ANNOUNCED (plan_eval of a shape point, a program save) evaluates as True does and announces its wait.
    ``subject_out`` receives ``{project, target}`` of the plan the evaluation belongs to.
    """
    check = evaluate == EVALUATE_TOML
    if check:
        evaluate = _CheckEvaluation(deadline=time.monotonic() + CHECK_EVAL_BUDGET_S)
    try:
        doc, pdir, info = _plan_at_shape(cfg, name, function, plan_ref, art_fns, evaluate,
                                         subject_out)
    except _Unevaluated as r:
        if not check:
            return None, None, r.reply, None
        # a check lists the plan it could not evaluate and goes on, and says so of a plan it did evaluate
        # before that plan's shape point failed
        doc, pdir, info = None, None, {"pending": r.pending, **({"evaluated": r.evaluated} if r.evaluated else {})}
    except Refusal as r:
        return None, None, r.reply, None
    if check and info and info.get("pending"):
        # A check launches nothing from a plan it leaves unevaluated, since the plan's arguments are known only
        # once it is evaluated: its arguments are the signature's, and the blocker's fix names this plan's own
        # plan_eval body.
        pending = dict(info["pending"], plan_eval=_plan_eval_body(cfg, name, function, plan_ref, art_fns))
        return None, None, None, dict(info, pending=pending)
    return doc, pdir, None, info


def _plan_eval_body(cfg: _OpConfig, name: str, function: str, plan_ref, art_fns) -> dict:
    """The plan_eval body of the plan the lookup finds for ``plan_ref``, in that plan's own subject (``loc["body"]``:
    a reference twin's kernel, an inherited project plan, the spelling it is stored under), at the ref's shape
    point when it names one."""
    shape = ref_shape(plan_ref)
    base_ref = plan_ref if shape is None else ({k: v for k, v in plan_ref.items() if k != "shape"} or None)
    loc, _refusal = locate(cfg, name, function, base_ref, art_fns)
    body = dict(loc["body"]) if loc else _subject_body(plan_owner(cfg, name), function, base_ref)[0]
    return body if shape is None else dict(body, shape=shape)


def _plan_at_shape(cfg: _OpConfig, name: str, function: str, plan_ref, art_fns, evaluate,
                   subject_out: Optional[dict]):
    shape = ref_shape(plan_ref)
    if shape is None:
        return _plan_for_launch_main(cfg, (name, function, plan_ref, art_fns), evaluate,
                                     subject_out)
    base_ref = {k: v for k, v in plan_ref.items() if k != "shape"} or None
    where = (name, function, base_ref, art_fns)
    doc, pdir, info = _plan_for_launch_main(cfg, where, evaluate, subject_out)
    if info and info.get("pending"):
        # the plan itself is still to be evaluated, so its shapes are not known yet
        pend = dict(info["pending"], shape=shape)
        pend["note"] = (pend.get("note") or "a run evaluates the plan "
                        "first") + f", then its shape {shape!r}"
        return None, None, dict(info, pending=pend)
    if doc is None:
        return None, None, None        # no plan: the caller refuses
    try:
        return _shape_point(cfg, where, doc, pdir, info, shape, evaluate, subject_out)
    except _Unevaluated as r:
        r.evaluated = (info or {}).get("evaluated")
        raise


@contextlib.contextmanager
def _evaluating(text: str):
    """The evaluation is a phase of its own; the caller's phase resumes after it."""
    prev = stages.current_phase()
    stages.progress(EVAL_PHASE, text)
    try:
        yield
    finally:
        if prev is not None:
            stages.progress(prev[0], prev[1])
        else:
            stages.phase_end()
            # the phase closes without an event, so the pending row would name it on
            stages.signal("phase_end", {"stage": EVAL_PHASE, "sub": text},
                          tag=stages.current_tag())


def _eval_subject(cfg: _OpConfig, loc: dict, why: list, label: Optional[str] = None) -> dict:
    """The plan_eval subject of the file located, whatever spelling the subject resolution
    prefers."""
    sub, serr = plan_files.subject_of(cfg, dict(loc["body"]), op="plan_eval")
    if serr is not None:
        p = serr[1] if isinstance(serr, tuple) else {}
        raise _unevaluated(loc, why, label, blocker={
            "cause": "subject", "error": p.get("error") or "the plan's subject cannot be resolved"})
    sub["dir"], sub["stem"] = loc["dir"], loc["stem"]
    return sub


def _unevaluated(loc: dict, why: list, label: Optional[str] = None, *, blocker: Optional[dict] = None,
                 ev: Optional[dict] = None, evaluate=None) -> Refusal:
    """The 409 of a plan this request cannot use, with its ``pending`` row for a check: the plan, why its last
    evaluation is stale (``reasons``), and why this request could not evaluate it (``cause``, ``detail``, and
    ``eval_stage``, the stage a failed evaluation stopped in). A check's evaluation that stopped at the check's
    deadline (``evaluate``) is that blocker, which names the seconds spent, and one that gave way to another op is
    the busy blocker."""
    if ev and ev.get("stage") == "deadline" and isinstance(evaluate, _CheckEvaluation):
        blocker, ev = _past_deadline(evaluate), None
    elif ev and ev.get("stage") == "yield" and isinstance(evaluate, _CheckEvaluation):
        blocker, ev = _GAVE_WAY, None
    loc = dict(loc, label=label) if label else loc
    cause, detail = unevaluated_cause(blocker, ev)
    fmt = loc.get("fmt") or (loc.get("doc") or {}).get("format") or "?"
    pending = {"label": loc.get("label"), "format": fmt, "why": "; ".join(why),
               "reasons": list(why), "action": "refuse", "cause": cause, "detail": detail,
               "fixes": _fixes(cause), **({"eval_stage": ev.get("stage")} if ev else {})}
    return _Unevaluated(unevaluated_refusal(loc, why, blocker=blocker, ev=ev), pending)


def _plan_for_launch_main(cfg: _OpConfig, where: tuple, evaluate,
                          subject_out: Optional[dict]):
    """The plan a GPU verb launches under -> ``(resolved, plan_dir, info)``.

    No plan at all: all None, the verb runs the stored/default launch. A stale plan is evaluated
    in place under the subject's lock (``info["evaluated"]``), or refused before any build when
    this request cannot evaluate it (a check gets the refusal as ``info["pending"]``:
    :func:`plan_for_launch`). A request that does not evaluate this plan (:func:`evaluates`) gets
    its last evaluation with ``info["pending"]``, and ``info["at_risk"]`` as information.
    """
    loc = checked(*locate(cfg, *where))
    if loc is None:
        return None, None, None
    _note_subject(subject_out, loc)
    why = stale_reasons(cfg, loc["dir"], loc["fmt"], loc["src"], loc["doc"], loc["infile"], pdir=loc["pdir"])
    if loc["doc"] is None and loc["doc_why"]:
        why = [f"its resolved plan is unreadable ({loc['doc_why']})"]
    may = evaluates(evaluate, loc["fmt"])
    risk = None if may else rules_at_risk(loc["doc"])
    at_risk = {} if risk is None else {"at_risk": dict(risk, label=loc["label"], format=loc["fmt"])}
    if not why:
        return loc["doc"], loc["pdir"], (at_risk or None)
    blocker = _eval_blocker(cfg, loc)
    if blocker is not None:
        raise _unevaluated(loc, why, blocker=blocker)
    head = {"label": loc["label"], "format": loc["fmt"],
            "why": "; ".join(why), "reasons": list(why)}
    if not may:
        return loc["doc"], loc["pdir"], dict(at_risk, pending=dict(
            head, action="evaluate",
            note="a run evaluates the plan first, because " + head["why"]))
    sub = _eval_subject(cfg, loc, why)
    return _evaluate_in_place(cfg, where, loc, sub, head, why, subject_out, evaluate)


# why a check does not evaluate a plan that became python (a save or an editor) while it waited for the plan's lock
_BECAME_PYTHON = {"cause": "python",
                  "error": "the plan was made a python plan while this check waited, and a check runs no python plan"}
_MOVED = {"cause": "no_plan_file", "error": "the plan moved or was removed while this request waited"}
# why a check's evaluation stopped as the stage yield (plan_files._evaluate_declarative_kept)
_GAVE_WAY = {"cause": "busy",
             "error": "this check gave way to another op (a save, an evaluation or an edit of the plan) that waited "
                      "for the plan's evaluation lock, so it stopped its own evaluation"}


def _evaluate_in_place(cfg: _OpConfig, where: tuple, loc: dict, sub: dict, head: dict,
                       why: list, subject_out: Optional[dict], evaluate=True):
    """Evaluate the stale plan under its lock, unless another request did while this one waited.

    The result is read back before the lock is let go: a save waits on this lock, so the read is of the text just
    evaluated, never a later one. A check stops waiting at its deadline (:func:`_plan_lock`) and stops evaluating
    at the first fill or digest chunk past it, or at the first one after a save or another writer of the plan began to
    wait for the lock, and its failed or stopped evaluation leaves the last one's files.
    """
    t0 = time.monotonic()
    doc_before = loc["doc"]

    def _waiting():
        stages.progress_update(f"{loc['label']}: waiting for another "
                               "request's evaluation of this plan")
    with _evaluating(f"{loc['label']} ({loc['fmt']}): {why[0]}"), \
            _plan_lock(evaluate, loc, why, on_wait=_waiting) as degraded:
        loc2 = checked(*locate(cfg, *where))
        if loc2 is not None and loc2["dir"] == loc["dir"] and loc2["stem"] == loc["stem"]:
            loc = loc2
            _note_subject(subject_out, loc)
        elif isinstance(evaluate, _CheckEvaluation):
            raise _unevaluated(loc, why, blocker=_MOVED)
        why2 = stale_reasons(cfg, loc["dir"], loc["fmt"], loc["src"], loc["doc"], loc["infile"], pdir=loc["pdir"])
        if not why2:
            if loc["doc"] == doc_before:
                return loc["doc"], loc["pdir"], None      # fresh again with no evaluation (its text came back)
            info = dict(head, format=loc["fmt"], by="another request", elapsed_ms=_ms(t0))
            return loc["doc"], loc["pdir"], {"evaluated": info}
        if not evaluates(evaluate, loc["fmt"]):
            raise _unevaluated(loc, why2, blocker=_eval_blocker(cfg, loc) or _BECAME_PYTHON)
        t_eval = time.monotonic()
        with stages.span("plan_eval"):
            ev = plan_files.evaluate_subject_locked(cfg, sub, loc["fmt"], **_eval_keywords(evaluate))
        doc, doc_why = (_read_json(loc["rj"]) if ev.get("ok") else (None, None))
        # inputs the workspace rules removed, drawn again: the one check of their record, here, where every caller
        # hears its refusal (serve/plan_inputs_proof.py); other bytes from the same text stop this request, and the
        # next one uses them
        differ = plan_inputs_proof.check(plan_files.plan_paths(sub)[2]) if ev.get("ok") else None
    if differ:
        raise _unevaluated(loc, why2, blocker={"cause": "inputs_changed", "error": differ})
    if not ev.get("ok"):
        raise _unevaluated(loc, why2, ev=ev, evaluate=evaluate)
    if doc is None:
        raise _unevaluated(loc, why2, ev={"stage": "write", "error": doc_why or "the evaluation "
                                          "wrote no resolved plan"})
    info = dict(head, why="; ".join(why2), reasons=list(why2), elapsed_ms=_ms(t_eval),
                inputs=int(doc.get("h5") is not None))
    if degraded:
        info["lock"] = degraded
    return doc, os.path.dirname(loc["rj"]), {"evaluated": info}


def _shape_stale(cfg: _OpConfig, loc: dict, doc: Optional[dict], shape: str) -> list:
    """Why a cached shape point cannot be used; [] = fresh.

    Unlike the plan's own evaluation, a point cache is derived, so another fill rule set
    re-evaluates it whole.
    """
    why = stale_reasons(cfg, loc["dir"], loc["fmt"], loc["src"], doc, loc["infile"], pdir=loc["pdir"])
    if why or doc is None:
        return why
    if doc.get("shape_name") != shape:
        why.append(f"its evaluation is of shape {doc.get('shape_name')!r}")
    if doc.get("fill_rules") != FILL_RULES:
        why.append(f"it was evaluated under fill rules "
                   f"{doc.get('fill_rules')!r}, and today's are {FILL_RULES}")
    return why


def _read_point(cfg: _OpConfig, loc: dict, rj: str, shape: str):
    """``(cached point, why it cannot be used)``."""
    cdoc, cwhy = _read_json(rj)
    why = _shape_stale(cfg, loc, cdoc, shape)
    if cdoc is None and cwhy:
        why = [f"its resolved point is unreadable ({cwhy})"]
    return cdoc, why


def _shape_point(cfg: _OpConfig, where: tuple, doc: dict, pdir: str, info, shape: str,
                 evaluate, subject_out: Optional[dict] = None):
    """One ``[shapes.<name>]`` point of an evaluated plan: its cache, or a fresh evaluation."""
    name, function, base_ref, _art_fns = where
    shapes = list(doc.get("shapes") or [])
    loc = checked(*locate(cfg, *where))
    label = (loc or {}).get("label") or f"{name} · {function}"
    if shape not in shapes:
        raise Refusal(shape_not_found(shape, shapes, f"the plan of {label}",
                                      plan_name=ref_plan_name(base_ref), sweep=doc.get("sweep")))
    if shape == doc.get("shape_name") or loc is None:
        return doc, pdir, info              # the default point
    rj, _h5 = plan_files.shape_paths(loc["dir"], loc["stem"], shape)
    head_label = f"{label} shape {shape}"
    cdoc, why = _read_point(cfg, loc, rj, shape)
    if not why:
        _note_subject(subject_out, loc)
        return cdoc, os.path.dirname(rj), info
    blocker = _eval_blocker(cfg, loc)
    if blocker is not None:
        raise _unevaluated(loc, why, head_label, blocker=blocker)
    head = {"label": head_label, "format": loc["fmt"], "shape": shape,
            "why": "; ".join(why), "reasons": list(why)}
    if not evaluates(evaluate, loc["fmt"]):
        return None, None, dict(info or {}, pending=dict(
            head, action="evaluate",
            note=f"a run evaluates shape {shape!r} of the plan first, "
                 "because " + head["why"]))
    sub = _eval_subject(cfg, loc, why, label=head_label)
    return _evaluate_point(cfg, where, loc, sub, head, why, shape, rj, info, subject_out, evaluate)


def _evaluate_point(cfg: _OpConfig, where: tuple, loc: dict, sub: dict, head: dict, why: list,
                    shape: str, rj: str, info, subject_out: Optional[dict], evaluate=True):
    """Evaluate one shape point under the plan's lock; a point another holder evaluated from
    the old text is stale, so it is re-read under the lock. A check waits and fails as
    :func:`_evaluate_in_place` says."""
    head_label = head["label"]
    with _evaluating(f"{head_label} ({loc['fmt']}): {why[0]}"), \
            _plan_lock(evaluate, loc, why, head_label):
        loc2 = checked(*locate(cfg, *where))
        if loc2 is None or loc2["dir"] != loc["dir"] or loc2["stem"] != loc["stem"]:
            raise _unevaluated(loc, why, head_label, blocker=_MOVED)
        if loc2["fmt"] != loc["fmt"]:
            blocker = _eval_blocker(cfg, loc2)
            if blocker is not None:
                raise _unevaluated(loc2, why, head_label, blocker=blocker)
            if not evaluates(evaluate, loc2["fmt"]):
                raise _unevaluated(loc2, why, head_label, blocker=_BECAME_PYTHON)
        loc = loc2
        cdoc, why2 = _read_point(cfg, loc, rj, shape)
        if not why2:
            _note_subject(subject_out, loc)
            return cdoc, os.path.dirname(rj), info
        t_eval = time.monotonic()
        with stages.span("plan_eval"):
            ev = plan_files.evaluate_subject_locked(cfg, sub, loc["fmt"], shape=shape, **_eval_keywords(evaluate))
        cdoc, cwhy = (_read_json(rj) if ev.get("ok") else (None, None))
    if not ev.get("ok"):
        raise _unevaluated(loc, why2, head_label, ev=ev, evaluate=evaluate)
    if cdoc is None:
        raise _unevaluated(loc, why2, head_label, ev={
            "stage": "write", "error": cwhy or "the evaluation wrote no resolved point"})
    row = dict(head, why="; ".join(why2), reasons=list(why2), elapsed_ms=_ms(t_eval),
               inputs=int(cdoc.get("h5") is not None))
    main = (info or {}).get("evaluated")
    if main and not main.get("by"):
        # this request evaluated the plan and then the point (the point's own row stands alone when another
        # request evaluated the plan)
        row = dict(main, shape=shape,
                   why=f"{main.get('why')}; then shape {shape!r}",
                   reasons=list(main.get("reasons") or []) + [
                       f"shape {shape!r}: " + r for r in why2],
                   elapsed_ms=(main.get("elapsed_ms") or 0)
                   + row["elapsed_ms"],
                   plans=2, inputs=(main.get("inputs") or 0) + row["inputs"])
    _note_subject(subject_out, loc)
    return cdoc, os.path.dirname(rj), dict(info or {}, evaluated=row)


def on_run(cfg: _OpConfig, sub: dict, fmt: Optional[str], src: Optional[str],
           resolved: Optional[dict], infile: Optional[dict] = None):
    """What a GPU verb would do with this plan, answered hermetically -> ``(stale_why, on_run)``.

    ``on_run`` is ``{action: use | evaluate | refuse, ...}``, or None with neither a plan file, an
    in-file layer nor a resolved plan.
    """
    if src is None and infile is None and resolved is None:
        return [], None
    base = os.path.join(sub["dir"], sub["stem"])
    why = stale_reasons(cfg, sub["dir"], fmt, src, resolved, infile, pdir=os.path.dirname(base))
    if not why:
        return [], {"action": "use"}
    loc = {"dir": sub["dir"], "stem": sub["stem"], "fmt": fmt, "src": src, "infile": infile,
           "path": base + FORMAT_EXT[fmt] if fmt else None,
           "rj": base + ".resolved.json", "label": sub.get("label")}
    blocker = _eval_blocker(cfg, loc)
    if blocker is None:
        return why, {"action": "evaluate", "why": "; ".join(why)}
    out = {"action": "refuse", "code": PLAN_UNEVALUATED,
           "cause": blocker["cause"], "why": "; ".join(why),
           "error": blocker["error"], "fixes": _fixes(blocker["cause"])}
    # trust ask without a grant: the grant (plan_trust) for this exact text is the way on, as the 409 says
    if blocker.get("grant_required"):
        out["grant_required"] = blocker["grant_required"]
    return why, out
