"""Sweep points over a SASS define (docs/PLAN_DEFINES.md §5.2).

A SASS point is a sweep point whose ``[sweep]`` key or shape table sets a ``[sass_defines]`` value. A sweep
with none reads nothing here and runs as it always did. Otherwise the sweep reads the patch it runs once
(:func:`swept_patch`: the requested ``patch_id``, else the patch in force) and the values its inline SASS
bound, and refuses before any work a cubin no inline SASS apply patched (``sweep_sass_needs_apply``), then a
define no inline SASS row of the kernel reads (``sweep_sass_unread``).

A SASS point whose values that patch did not bind runs on a variant of it: the inline SASS engine's
body-only patch of the same marker build, with the apply's own settings (``EngineSettings``), the values
it bound, and the point's values in place of the ones it sets, with every check the engine makes
(``verify: inline``). nvcc never runs, and nothing is recorded: no patch history entry, no change to the
active patch, no stored version. The engine works on a private copy of the base cubin in a private
directory under the artifact's work dir, both removed once the variants are made. A fixed value of the
plan that the apply did not bind is never varied: its rows refuse ``plan_defines_mismatch`` as before.

A variant rides its points' exports as a pending cubin with the values it bound
(``run/prepare._launching``), so each point is held to its own variant's values, as a plain run is held
to its patch's. One variant serves every point of a kernel with the same values, and a point whose
values the apply bound runs on the apply exactly as before.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .. import stages
from .validate import refuse

#: the variants one sweep may patch: about 0.5 s of host time each, before the one dispatch
VARIANTS_MAX = 16
SWEEP_SASS_VARIANTS = "sweep_sass_variants"
SWEEP_SASS_PATCH = "sweep_sass_patch"
SWEEP_SASS_NEEDS_APPLY = "sweep_sass_needs_apply"
SWEEP_SASS_UNREAD = "sweep_sass_unread"
SWEEP_APPLY_CHANGED = "sweep_apply_changed"
SWEEP_SASS_WORKDIR = "sweep_sass_workdir"

#: ``(function, ((NAME, value), ...))``: the values a kernel's points set, the key of its variant
Key = Tuple[str, tuple]


@dataclass(frozen=True)
class SweptPatch:
    """The patch a sweep with SASS points runs, read once: ``pid`` (the requested ``patch_id``, else the patch
    in force; None or 0 for the build's own cubin), ``rec`` its history entry, ``named`` whether the request
    named it, ``applied`` whether an inline SASS patch is among the patches it was made from, and ``bound``,
    ``{symbol: {NAME: value}}`` that the newest of them bound from ``[sass_defines]``
    (plan_build_defines.bound_by), as a run of it is held to."""
    pid: Optional[int]
    rec: Optional[dict]
    named: bool
    applied: bool
    bound: dict

    def same_as(self, other: "SweptPatch") -> bool:
        """Whether ``other`` is still this patch: the same id, kind and cubin sha256."""
        return self.pid == other.pid and all((self.rec or {}).get(k) == (other.rec or {}).get(k)
                                             for k in ("kind", "sha256"))


def swept_patch(cfg, name: str, patch_id: Optional[int]) -> SweptPatch:
    from ..patch_stack import _load_patches
    from .plan_build_defines import bound_by, newest_inline_sass
    pj = _load_patches(cfg.workdir, name)
    stack = pj.get("stack") or []
    pid = patch_id if patch_id is not None else (stack[-1] if stack else None)
    rec = (pj.get("patches") or {}).get(str(pid)) if pid else None
    apply = newest_inline_sass(pj, patch_id)
    return SweptPatch(pid=pid, rec=rec if isinstance(rec, dict) else None, named=patch_id is not None,
                      applied=apply is not None, bound=bound_by(apply))


@dataclass(frozen=True)
class Variant:
    """One kernel's variant: its bytes, the facts its points' pending cubin carries (run/gates.py
    PENDING_PATCH_KEYS), and the patch id and sha256 of the apply it varies, the sweep's one build."""
    cubin: bytes
    facts: dict
    apply_id: int
    apply_sha256: str


def point_values(doc: dict) -> Tuple[Optional[dict], dict]:
    """A point's resolved plan -> ``(its [sass_defines] values, the ones its sweep key or shape sets)``: None
    and {} when the plan has no such table (plan_launch's ``defines.sass`` and ``defines.sass_point``)."""
    defines = doc.get("defines") if isinstance(doc.get("defines"), dict) else {}
    sass = defines.get("sass")
    if not isinstance(sass, dict):
        return None, {}
    return dict(sass), {nm: sass[nm] for nm in defines.get("sass_point") or () if nm in sass}


def _kernel_bound(fn: str, bound: dict) -> List[dict]:
    """The bound values of each symbol a run of ``fn`` may launch."""
    from .plan_build_defines import symbols_of
    return [bound[sym] if isinstance(bound[sym], dict) else {} for sym in symbols_of(fn, bound)]


def wanted(sets: Dict[Tuple[str, str], dict], swept: SweptPatch) -> Dict[Key, List[str]]:
    """``{key: its points}`` for the SASS points ``(function, point)`` of ``sets`` (the values each sets) that
    set a value the patch ``swept`` did not bind, so that they need a variant, in the order the points come."""
    of_kernel = {fn: _kernel_bound(fn, swept.bound) for fn in {fn for fn, _p in sets}}
    out: Dict[Key, List[str]] = {}
    for (fn, point), values in sets.items():
        if any(nm in b and b[nm] != v for b in of_kernel[fn] for nm, v in values.items()):
            out.setdefault((fn, tuple(sorted(values.items()))), []).append(point)
    return out


def _said(key: Key, points: List[str]) -> str:
    fn, pairs = key
    return (f"{fn}'s point {points[0]!r} (" + ", ".join(f"{k} = {v}" for k, v in pairs) + ")"
            + (f" and {len(points) - 1} more with the same values" if len(points) > 1 else ""))


def _cubin_said(swept: SweptPatch) -> str:
    if not swept.pid:
        return "the build's own cubin"
    kind = (swept.rec or {}).get("kind")
    return (f"p{swept.pid}" + (f", a {kind} edit" if kind and kind != "inline-sass" else "")
            + ("" if swept.named else ", the patch in force"))


def refusal(name: str, body: dict, sets: Dict[Tuple[str, str], dict], swept: SweptPatch,
            want: Dict[Key, List[str]]) -> Optional[tuple]:
    """Why the SASS points ``sets`` cannot run, before anything is patched or exported, or None: a cubin no
    inline SASS apply patched, then a define no inline SASS row of the kernel reads, then the variants ``want``
    names when none can be made."""
    if not swept.applied:
        (fn, point), values = next(iter(sets.items()))
        return refuse(409, "plan", SWEEP_SASS_NEEDS_APPLY,
                      f"{fn}'s point {point!r} sets " + ", ".join(f"{k} = {v}" for k, v in sorted(values.items()))
                      + f", but no inline SASS apply made the cubin this sweep runs ({_cubin_said(swept)}), so "
                      "a body-only patch has no apply to vary: nothing was run",
                      hint=f"inline_sass {{name: {name!r}}} applies the blocks; then sweep")
    for fn in dict.fromkeys(fn for fn, _p in sets):
        read = {nm for b in _kernel_bound(fn, swept.bound) for nm in b}
        unread = sorted({nm for (k, _p), values in sets.items() if k == fn for nm in values} - read)
        if unread:
            return refuse(409, "plan", SWEEP_SASS_UNREAD,
                          f"no inline SASS row of {fn} reads #{unread[0]} in the cubin this sweep runs "
                          f"({_cubin_said(swept)}), so sweeping {unread[0]} changes nothing: every point would "
                          "run the same bytes; nothing was run",
                          hint=f"write #{unread[0]} in a __sass__ row of {fn} and apply the inline SASS again "
                               f"(inline_sass {{name: {name!r}}}), or sweep a define its rows read",
                          detail={"function": fn, "define": unread[0]})
    if not want:
        return None
    first = _said(*next(iter(want.items())))
    if swept.named or body.get("compare"):
        return refuse(409, "plan", SWEEP_SASS_NEEDS_APPLY,
                      f"{first} sets SASS values the inline SASS apply did not bind, so it runs on a body-only "
                      "patch of the apply in force, and 'patch_id' and 'compare' name another build: nothing "
                      "was run",
                      hint="sweep it without patch_id and compare, and compare its rows with a reference "
                           "row instead (reference: {function, point})")
    rec = swept.rec
    if rec is None or rec.get("kind") != "inline-sass":
        what = (f"p{swept.pid}, a {rec.get('kind') or 'recorded'} edit," if rec is not None
                else "the build's own cubin,")
        return refuse(409, "plan", SWEEP_SASS_NEEDS_APPLY,
                      f"{first} sets SASS values the inline SASS apply did not bind, so it runs on a "
                      f"body-only patch of the build's __sass__ blocks; the patch in force is {what} not "
                      "an inline SASS apply, and a patch of the blocks would leave it out: nothing was run",
                      hint=f"inline_sass {{name: {name!r}}} applies the blocks again; then sweep")
    if len(want) > VARIANTS_MAX:
        return refuse(400, "request", SWEEP_SASS_VARIANTS,
                      f"the sweep's points set {len(want)} different sets of SASS values the inline SASS "
                      f"apply did not bind, and each needs a body-only patch of its own (about 0.5 s "
                      f"each): one sweep makes at most {VARIANTS_MAX}; nothing was patched or run",
                      hint="sweep fewer SASS values at once ('points' picks them)",
                      detail={"variants": len(want), "most": VARIANTS_MAX})
    return None


def changed(cfg, name: str, swept: SweptPatch) -> Optional[tuple]:
    """The refusal when the patch in force is no longer the one the variants were made from (a patch applied
    or undone while they were made), checked before any point runs; None while it is the same."""
    now = swept_patch(cfg, name, None)
    if swept.same_as(now):
        return None
    return refuse(409, "plan", SWEEP_APPLY_CHANGED,
                  f"the patch in force changed while the sweep made its variants (it was p{swept.pid}, it is "
                  f"{('p' + str(now.pid)) if now.pid else 'the build itself'} now), so they are no variants "
                  "of the build that would run: nothing was run",
                  hint="sweep again")


def build(cfg, name: str, want: Dict[Key, List[str]], swept: SweptPatch
          ) -> Tuple[Dict[Key, Variant], Optional[tuple]]:
    """One variant of the apply ``swept`` for each key of ``want`` -> ``(variants, None)``, or ``({}, refusal)``
    naming the kernel, the point and the engine's code of the first variant that does not patch. Nothing has
    run on a GPU yet when it refuses. The base cubin, the manifests and the active patch are read, never
    written."""
    from . import inline_sass_ops as ops
    from .patches import _find_cubin, _no_cubin_refusal
    t0 = time.monotonic()
    base_path = _find_cubin(cfg, name)
    if base_path is None:
        return {}, _no_cubin_refusal(name, cfg)
    base, err = ops._snapshot_base(cfg, name, base_path, t0)
    if err is not None:
        return {}, err
    try:
        if swept.rec.get("base_cubin_sha256") != base.sha256:
            return {}, refuse(409, "plan", SWEEP_SASS_NEEDS_APPLY,
                              f"the inline SASS apply in force (p{swept.pid}) was made on another build than "
                              "the one in force now, so a body-only patch of this build is no variant of it: "
                              "nothing was run",
                              hint=f"inline_sass {{name: {name!r}}} applies the blocks again; then sweep")
        inputs, err = ops.engine_inputs(cfg, name, base, t0)
        if err is not None and err[1].get("stage") == "persist":
            # the inline SASS directory, or a private work dir in it, could not be made: an apply answers this
            # without a code, a sweep with its own
            return {}, refuse(500, "persist", SWEEP_SASS_WORKDIR, str(err[1].get("error")))
        if err is not None:
            return {}, err
        try:
            return _patch_each(cfg, name, want, swept, base, inputs)
        finally:
            inputs.work.remove_unless_handed_off()
    finally:
        try:
            os.unlink(base.snap)
        except OSError:
            pass


def _patch_each(cfg, name: str, want: Dict[Key, List[str]], swept: SweptPatch, base, inputs
                ) -> Tuple[Dict[Key, Variant], Optional[tuple]]:
    """:func:`build`'s engine calls, with the apply's own settings: every kernel's values are the ones the
    apply bound over the build's C++ defines, and each key's values replace the swept kernel's."""
    from . import inline_sass_ops as ops
    from .plan_build_defines import build_cpp_values, symbols_of
    from .run import cubin_function_names
    settings = ops.EngineSettings.of_entry(swept.rec)
    cpp = build_cpp_values(cfg, name)
    symbols = cubin_function_names(base.snap)
    bound = {sym: b if isinstance(b := swept.bound.get(sym), dict) else {} for sym in symbols}
    out: Dict[Key, Variant] = {}
    for i, (key, points) in enumerate(want.items()):
        fn, pairs = key
        sass_values = {sym: {**cpp, **bound[sym]} for sym in symbols}
        planned = {sym: set(bound[sym]) for sym in symbols}
        for sym in symbols_of(fn, symbols):
            sass_values[sym].update(pairs)
            planned[sym] |= {nm for nm, _v in pairs}
        sub = os.path.join(inputs.work.path, str(i))
        os.mkdir(sub)
        stages.progress("patching", f"SASS-define variant {i + 1} of {len(want)}: " + _said(key, points))

        def patch(sub=sub, sass_values=sass_values):
            with stages.span("inline_sass"):
                return ops._engine_patch(
                    cfg, cubin_path=base.snap, manifests=inputs.store.manifests, arch=inputs.store.arch,
                    dry_run=False, workdir=sub, line_translation=inputs.translation, verify="inline",
                    sass_values={sym: v for sym, v in sass_values.items() if v}, **settings.engine_args())
        res, raised = ops.engine_call(patch)
        if raised is not None:
            return {}, _patch_refusal(key, points, "engine", raised, None)
        if not getattr(res, "ok", False) or getattr(res, "cubin_b", None) is None:
            detail = getattr(res, "detail", None) or {}
            return {}, _patch_refusal(key, points, str(getattr(res, "code", "") or "REFUSED"),
                                      str(getattr(res, "reason", "") or "no patched bytes"),
                                      detail.get("code") if isinstance(detail, dict) else None)
        read = ops._sass_bound(res, {sym: sorted(n) for sym, n in planned.items()})
        out[key] = Variant(cubin=bytes(res.cubin_b), apply_id=swept.pid,
                           apply_sha256=str(swept.rec.get("sha256") or ""),
                           facts={"kind": "inline-sass", "based_on": 0, "base_sha256": base.sha256,
                                  **({"sass_defines": read} if read else {})})
    return out, None


def _patch_refusal(key: Key, points: List[str], code: str, reason: str, detail_code: Optional[str]) -> tuple:
    fn, _pairs = key
    return refuse(409, "plan", SWEEP_SASS_PATCH,
                  f"the variant for {_said(key, points)} does not patch: the inline SASS engine refused it "
                  f"with {code}" + (f" ({detail_code})" if detail_code else "")
                  + f": {reason}; nothing was run",
                  hint="sweep values the row's encoding can hold, or fix the __sass__ row the engine names",
                  detail={"function": fn, "point": points[0], "engine_code": code,
                          **({"engine_detail_code": detail_code} if detail_code else {})})
