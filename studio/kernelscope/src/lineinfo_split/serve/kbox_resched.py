"""POST /api/kbox_reschedule: kernelbox's measured-table register rename and
reschedule of a live artifact's cubin, recorded as an immutable patch node (so
sassrun can A/B it and patch_history undo it).

The optimizer needs measured latency tables, the scheduler bundle, nvdisasm
and, for renaming, the assembler. Unless forced, a plan without a predicted gain
returns ``applied: false`` and persists nothing. Every patched slot must decode
back to the planned text before publication. A hardware reschedule also needs
a below_contract record for those bytes. Compare the outputs on a GPU.

Body: {name, function?, features?, rename?: true, regcount?, effort?, categories?, max_threads?, region?: [lo,hi], force?: false,
sched?}. Without ``region`` the optimizer plans the kernel's schedulable runs, or refills the active function's
control words in place when both switches are off. ``features`` switches the
optimizer's steps on and off (rsi_core.optimize_features; ``rename`` is the older spelling of ``features.rename``),
and the reply's ``features`` says which ran. A rename
uses at most ``regcount`` registers per thread, defaulting to the largest count that keeps
the kernel's warps per SM. Older clients may still send ``max_threads``. ``sched`` is this edit's scheduling preset
(serve/sched_setting.py: absent, the serve's sched_default, then kerneltools' own
levels); the reply's ``sched`` says what ran and where it came from.

POST /api/inline_sass_optimize (:func:`_op_inline_sass_optimize`) runs the same engine on the kernel's whole
shipped SASS with the region set to one ``__sass__`` block's rows, and writes the plan back as that block's source
(inline_sass/optimize.py) instead of a patch: it answers the new source and its diff and records nothing.
"""
from __future__ import annotations

import os
import time
import re
import types
from typing import Optional, Tuple

from . import sched_setting
from ..stamps import utc_stamp
from .patches import (_find_cubin, _history_payload, _load_patches,
                      _generation, _locked_patches_update,
                      _no_cubin_refusal, _record_prebuilt_patch,
                      _stack_top_src)
from .validate import (_OpConfig, _artifact_dir, _artifact_subdir,
                       _atomic_output, _ms, _req_name, _sanitize_name,
                       _symbol_part)

# reused working output; _record_prebuilt_patch copies it to the immutable
# <name>.pN.cubin under the history lock
_RESCHED_SUBDIR = "kboxresched"


def _kbox_modules():
    """``(se, rs, None)`` (kerneltools.sassedit and the reschedule engine's
    ``reschedule``/``rows_from_sass``) or ``(None, None, refusal)``; kerneltools
    must be importable."""
    from .validate import ensure_kerneltools_path
    ensure_kerneltools_path()
    try:
        import kerneltools.sassedit as se
    except ImportError as e:
        return None, None, (200, {
            "ok": False, "stage": "engine",
            "error": "kerneltools is not importable in the serve process "
                     f"({type(e).__name__}: {e}) — launch serve with "
                     "PYTHONPATH including studio/kerneltools/python "
                     "(the gateway start.sh does)"})
    rs = types.SimpleNamespace(reschedule=se.reschedule_cubin,
                               rows_from_sass=se.rows_from_sass)
    return se, rs, None


def _disasm_bytes(data: bytes, kernel):
    import kerneltools.sassedit as se
    # the bytes themselves: the nvdisasm door hands them over in a memfd, which a public serve's tool
    # sandbox lets nvdisasm read, where a temp file in /tmp is outside the op's roots
    return se.disasm_text(None, kernel, data=data)


def _decode_back_ok(rs, new_bytes: bytes, kernel, intended) -> bool:
    sass2 = _disasm_bytes(new_bytes, kernel)
    if not sass2:
        return False
    norm = lambda s: " ".join(s.split(";")[0].replace(".reuse", "").split())  # noqa: E731
    got = {i: d for i, d, _e in rs.rows_from_sass(sass2, new_bytes, kernel)}
    return all(norm(got.get(i, "")) == norm(w) for i, w in intended)


def _nothing_gained(rep: dict) -> Optional[str]:
    """Why a reordering plan whose bytes changed is still worth no new state, or None. It moved, renamed, folded
    and removed nothing, and its model predicts no fewer cycles, with fast or slow memory loads, so a new state
    would only invite a paid hardware verdict on a change predicted to be worth nothing (a megakernel's
    whole-kernel plan added two .reuse flags and moved nothing). The model does not price .reuse flags, so a
    plan of those alone is said in the reason and saved only by force. A local "obvious" plan and a load
    coalescing change bytes on purpose, so they count."""
    plan = rep.get("plan") or {}
    cycles = plan.get("predicted_cycles")
    changed = ("folded_retries", "hoisted", "uniform_uses_renamed", "removed_uniform")
    # Only a plan the model priced (its reorder search ran) can be said to gain nothing. A region the scheduler
    # could not reorder switches reorder off itself, and its identity refill may repair NVIDIA's broken control
    # words at a cost in cycles (reschedule.py, baseline_invalid), which prices nothing.
    # In an explicit region a fill rung on rows that did not move is that repair too, priced or not: there the
    # planner fills an unmoved order only when preserving NVIDIA's own words failed their check, or when the fill
    # is faster (sched.py plan_kernel_schedule). A whole-kernel plan (its facts count its
    # `runs`) always asks for the fill rung (reschedule.py _move_runs), so its tier says nothing: the megakernel's idle plan is one.
    filled = "runs" not in plan and str((rep.get("sched") or {}).get("tier") or "").startswith("fill")
    if (not isinstance(cycles, dict) or filled or rep.get("n_moved") or rep.get("n_renamed")
            or plan.get("coalesced") or plan.get("effort") == "obvious" or any(plan.get(k) for k in changed)):
        return None
    after, before = rep.get("model_makespan"), rep.get("static_stall_sum_before")
    fewer = lambda a, b: isinstance(a, int) and isinstance(b, int) and a < b  # noqa: E731
    if (fewer(after, before) or fewer(rep.get("stall_cycle_delta"), 0)
            or fewer(cycles.get("after"), cycles.get("before"))
            or fewer(cycles.get("after_miss"), cycles.get("before_miss"))):
        return None
    reuse = (f"; it would change .reuse flags {plan['reuse_before']} → {plan['reuse_after']}"
             if isinstance(plan.get("reuse_after"), int) and plan.get("reuse_after") != plan.get("reuse_before")
             else "; it would move .reuse flags, as many as before" if plan.get("reuse_added") else "")
    # Force asks the scheduler again with its gain checks off, so it may reorder rows the model calls no faster
    # rather than save this plan as it is
    return (f"it moved and renamed nothing, and its model predicts no gain (makespan {before} → {after})"
            f"{reuse}, so it saved no new state. Force schedules again without the gain checks, which may "
            f"reorder rows the model calls no faster")


def _kbox_sha256(data: bytes) -> str:
    import hashlib
    return hashlib.sha256(data).hexdigest()


RESCHEDULE_KEYS = frozenset({"name", "function", "rename", "force", "max_threads",
                             "region", "sched", "features", "regcount", "effort", "categories"})


def optimizer_features(body: dict):
    """``(switches, None)``: the optimizer's switches this request asks for (rsi_core.optimize_features), its
    older ``rename`` key winning over ``features.rename``; or ``(None, refusal)``."""
    from rsi_core import optimize_features
    try:
        feats = optimize_features.resolve(body.get("features"))
    except ValueError as e:
        return None, (400, {"ok": False, "stage": "request", "error": str(e)})
    if isinstance(body.get("rename"), bool):
        feats["rename"] = body["rename"]
    return feats, None


def _max_threads(body: dict):
    """``(max_threads, None)`` or ``(None, refusal)``."""
    max_threads = body.get("max_threads")
    if max_threads is not None and (not isinstance(max_threads, int) or isinstance(max_threads, bool)
                                    or not (1 <= max_threads <= 1024)):
        return None, (400, {"ok": False, "stage": "request",
                            "error": "'max_threads' must be an int in [1, 1024] — the "
                                     "largest blockDim this artifact launches with "
                                     "(caps the rename regcount at 65536//max_threads; "
                                     "omitted, a rename keeps the kernel's warps per SM)"})
    return max_threads, None


def _served_arch(cfg: _OpConfig, name: str, se, *, hardware=False):
    """Return the artifact's target and any refusal. Hardware can defer to the cubin's SM."""
    arch = None if hardware else cfg.arch
    try:
        from ..versions import read_artifact
        arch = read_artifact(cfg.data_dir, name).get("arch") or arch
    except Exception:
        pass
    if hardware and not arch:
        # Let the engine read the cubin's SM. The serve default cannot authorize hardware.
        return None, None
    # one spelling normaliser (SM120a -> sm_120a): a valid spelling is not unsupported
    from ..occupancy import canon_arch
    arch = canon_arch(arch) or arch
    try:
        se.require_known_arch(arch)
    except Exception:
        served = sorted(se.KNOWN_ARCHES)
        # what inline_sass's own arch gate accepts (inline_sass.errors)
        from ..inline_sass.errors import arch_supported
        alt = ("sass_textedit or inline_sass"
               if arch_supported(str(arch))[0] else "sass_textedit")
        return None, (200, {"ok": False, "stage": "engine", "code": "arch_unsupported",
                            "arch": arch, "supported_arches": served,
                            "error": f"kbox_reschedule has no measured latency tables "
                                     f"for this artifact's arch {arch!r}; it works on "
                                     f"{', '.join(served)} only. On {arch} use "
                                     f"{alt} to edit the SASS (neither needs the "
                                     f"tables), or rebuild the artifact with arch: "
                                     f"one of {', '.join(served)}"})
    return arch, None


def _op_kbox_reschedule(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """Reschedule a straight-line SASS region of the artifact's cubin through kernelbox's scheduler of record (rename + measured tables)."""
    t0 = time.monotonic()
    name, nerr = _req_name(body)
    if nerr is not None:
        return nerr
    base = _find_cubin(cfg, name)
    if base is None:
        return _no_cubin_refusal(name, cfg)
    artifact_dir, dir_err = _artifact_dir(cfg.workdir, name)
    if dir_err is not None:
        return 200, {"ok": False, "stage": "persist", "error": dir_err}

    # Validate before importing the optional engine: a typo is a 400 even where
    # kernelbox is missing.
    function = body.get("function")
    if function is not None and (not isinstance(function, str) or not function):
        return 400, {"ok": False, "stage": "request",
                     "error": "'function' must be a non-empty string when given "
                              "(the SASS function symbol; omit for a "
                              "single-kernel cubin)"}
    rename = body.get("rename", True)
    force = body.get("force", False)
    if not isinstance(rename, bool):
        return 400, {"ok": False, "stage": "request",
                     "error": "'rename' must be a boolean"}
    if not isinstance(force, bool):
        return 400, {"ok": False, "stage": "request",
                     "error": "'force' must be a boolean"}
    max_threads, refusal = _max_threads(body)
    if refusal is not None:
        return refusal
    feats, refusal = optimizer_features(body)
    if refusal is not None:
        return refusal
    rename = feats["rename"]
    from rsi_core.optimize_features import search_categories
    effort = body.get("effort", "balanced")
    regcount, region = body.get("regcount"), body.get("region")
    try:
        if "categories" in body and body["categories"] is None:
            raise ValueError("categories must be a list")
        categories = search_categories(effort, body.get("categories"), reorder=feats["reorder"],
                                       force=force, region=region, regcount=regcount, max_threads=max_threads)
    except ValueError as exc:
        return 400, {"ok": False, "stage": "request", "error": str(exc)}
    if region is not None and (
            not isinstance(region, list) or len(region) != 2
            or not all(isinstance(x, int) and not isinstance(x, bool)
                       for x in region)
            or region[0] < 0 or region[1] <= region[0]):
        return 400, {"ok": False, "stage": "request",
                     "error": "'region' must be increasing non-negative "
                              "[lo, hi] instruction indices"}

    # this edit's preset, else the serve's setting as kerneltools' global level (sched_setting.edit_level)
    try:
        sched_opts = sched_setting.edit_level(cfg.data_dir, body.get("sched"))
    except ValueError as e:
        return (400 if body.get("sched") is not None else 200), {
            "ok": False, "stage": "request", "code": "sched_mode", "name": name, "error": str(e)}

    se, rs, refusal = _kbox_modules()
    if refusal:
        return refusal
    hardware = sched_opts.get("sched", "").strip() == "hardware"
    if hardware:
        if "effort" in body:
            return 400, {"ok": False, "stage": "request",
                         "error": "Hardware uses its own whole-kernel planner. Omit effort or select another preset."}
        effort = None
    arch, refusal = _served_arch(cfg, name, se, hardware=hardware)
    if refusal is not None:
        return refusal

    # on top of the current stack, so a reschedule composes with applied patches
    pj = _load_patches(cfg.workdir, name)
    src, base_id, refusal = _stack_top_src(cfg, name, pj, base)
    if refusal is not None:
        return refusal
    # an inline SASS leaf must descend from its apply: the twin and its edits
    # have no blocks (edit_base.py)
    from .edit_base import twin_chain_refusal
    refusal = twin_chain_refusal(cfg, name, pj, verb="reschedule")
    if refusal is not None:
        return refusal
    base_gen = _generation(pj)
    cubin_bytes = open(src, "rb").read()
    if hardware and arch:
        from rsi_core.edit_suspension import cubin_sm
        if not cubin_sm(cubin_bytes):
            # Artifact metadata can check the cubin's target but cannot supply a missing SM.
            arch = None

    sass = _disasm_bytes(cubin_bytes, function)
    if not sass:
        return 200, {"ok": False, "stage": "engine",
                     "error": "nvdisasm unavailable — cannot decode the kernel"}
    degraded = None

    def sched_reply(answer) -> dict:
        got = sched_setting.edit_report((answer or {}).get("sched") if isinstance(answer, dict) else None)
        return {"sched": got} if got else {}

    def plan_order(rename):
        return rs.reschedule(cubin_bytes, sass, kernel=function, arch=arch, rename=rename,
                             reorder=feats["reorder"], max_threads=max_threads, regcount=regcount,
                             effort=effort, categories=categories, region=tuple(region) if region else None,
                             force=force, **sched_opts)

    try:
        if region is None and not categories and not hardware and not feats["reorder"] and not rename:
            # The displayed listing can be the original or a shard. Count the engine's rows in the active cubin.
            count = len(rs.rows_from_sass(sass, cubin_bytes, function))
            if not count:
                raise ValueError("no instructions decoded (empty sass_text or wrong kernel)")
            region = (0, count - 1)
        try:
            new_bytes, rep = plan_order(rename)
        except ValueError as exc:
            if not rename or "no free registers" not in str(exc):
                raise
            degraded = str(exc)
            new_bytes, rep = plan_order(False)
    except ValueError as exc:
        return 200, {"ok": False, "stage": "plan", "name": name, "error": str(exc), "elapsed_ms": _ms(t0)}

    summary = {"engine": "kernelbox.sass_reschedule",
               "features": dict(feats, rename=rename and not degraded),
               **sched_reply(rep),
               **{k: rep[k] for k in ("summary", "reason", "warnings") if k in rep},
               "region": list(rep["region"]), "n_region": rep["n_region"],
               "n_moved": rep["n_moved"], "n_renamed": rep["n_renamed"],
               "model_makespan": rep["model_makespan"],
               "static_stall_sum_before": rep["static_stall_sum_before"],
               "regcount": rep["regcount"],
               # the register budget, and for a whole-kernel plan its runs, regions, what ends runs and
               # predicted cycles
               **({"plan": rep["plan"]} if rep.get("plan") else {}),
               **({"stall_cycle_delta": rep["stall_cycle_delta"]}
                  if rep.get("stall_cycle_delta") is not None else {})}
    if rep.get("verification") is not None:
        # the scheduler of record's outcome is surfaced, never dropped
        summary["verification"] = rep["verification"]
    if degraded:
        summary["degraded_to_reorder_only"] = degraded
    if not rep.get("applied", True):
        hint = None
        if degraded or sched_opts.get("sched") != "nvidia_mimicry+rows":
            hint = ("If register budget hits 0 free regs at warps/SM, split accumulators or unroll "
                    "in CUDA source first (propose_version); for below_contract lowerings like "
                    "nvidia_mimicry+rows, use sass_textedit or __sass__(sched(nvidia_mimicry+rows)).")
        return 200, {"ok": True, "stage": "done", "name": name,
                     "applied": False, "reason": rep["reason"],
                     **({"hint": hint} if hint else {}),
                     "based_on": base_id, **summary,
                     "elapsed_ms": _ms(t0)}

    if not _decode_back_ok(rs, new_bytes, function, rep["intended"]):
        return 200, {"ok": False, "stage": "decode-back", "name": name,
                     "error": "decode-back gate FAILED: a patched slot does "
                              "not disassemble to the planned text — nothing "
                              "was persisted (assembler drift for this "
                              "kernel's instruction forms)", **summary,
                     "elapsed_ms": _ms(t0)}
    if new_bytes == cubin_bytes:
        # a forced refill can rebuild its base's words: recorded, they would name the base again under a
        # reply that says applied. After decode-back, so a plan whose moves did not land still fails.
        return 200, {"ok": True, "stage": "done", "name": name,
                     "applied": False, "reason": "the reschedule built the same bytes as its base, so it "
                                                 "saved no patch and did not move the active patch",
                     "based_on": base_id, **summary,
                     "elapsed_ms": _ms(t0)}
    idle = None if force or hardware or not feats["reorder"] else _nothing_gained(rep)
    if idle:
        # force saves the candidate anyway; the hardware preset's refill is the change it was asked for, and a
        # refill with reorder off may repair NVIDIA's broken words at a cost (reschedule.py, baseline_invalid)
        return 200, {"ok": True, "stage": "done", "name": name, "applied": False, "reason": idle,
                     "based_on": base_id, **summary, "elapsed_ms": _ms(t0)}

    from ..sasspatch import sha256_bytes
    # a reused working name: _record_prebuilt_patch allocates the id and copies
    # inside the cross-process lock, so two serves on one workdir cannot collide
    rs_dir, dir_err = _artifact_subdir(cfg.workdir, name, _RESCHED_SUBDIR)
    if dir_err is not None:
        return 200, {"ok": False, "stage": "persist", "name": name,
                     "error": dir_err, "elapsed_ms": _ms(t0)}
    wname = f"{name}.{_symbol_part(function or 'all')}.kboxresched.cubin"
    from .verdict import VERDICT_BRIEF, cubin_verdict
    sched = summary.get("sched") or {}
    lowered = sched.get("below_contract")
    # A later edit of another function must retain the verdict even if the output once passed a compile.
    inherited = cubin_verdict(cubin_bytes)["state"] == "below_contract"
    warning = {}
    recorded = False
    try:
        se.record_write(new_bytes, inputs=[cubin_bytes], tool="kbox reschedule", sched=sched,
                        kinds=["below_contract"] if inherited else [])
        recorded = True
    except OSError:
        # An ordinary refill can still ship unverified when the private store is full.
        pass
    verdict = cubin_verdict(new_bytes)
    summary["verdict"] = {k: verdict[k] for k in VERDICT_BRIEF if k in verdict}
    if lowered or inherited or verdict["state"] == "below_contract":
        if not recorded or verdict["state"] != "below_contract":
            return 200, {"ok": False, "stage": "persist", "name": name, "code": "verdict_store",
                         "error": "The verdict store could not confirm the below_contract label for this reschedule.",
                         "elapsed_ms": _ms(t0)}
        from ..inline_sass.result import below_contract_marker
        written = verdict.get("written") or {}
        records = lowered or written.get("below_contract") or [
            r for c in written.get("carried", []) for r in c.get("below_contract", [])]
        marker = below_contract_marker(records) if records else {
            "kind": "below_contract", "guaranteed": False, "reason": verdict["why"]}
        warning = {"unverified_schedule": marker}
        summary.update(verified=False, **warning)
        if marker.get("summary"):
            summary["summary"] = marker["summary"]
        if "verification" in summary:
            summary["verification"] = dict(summary["verification"], schedule="below_contract")
    with _atomic_output(os.path.join(rs_dir, wname), "wb") as f:
        f.write(new_bytes)
    sha = sha256_bytes(new_bytes)
    plan = rep.get("plan") or {}
    if wide := plan.get("coalesced"):
        description = (f"Guarded loads combine {wide['scalar_loads']} words into {wide['vector_loads']} "
                       f"vector loads with a scalar fallback.")
    elif plan.get("effort") == "obvious":
        labels = {"latency": "latency", "reuse_added": "register banks", "scoreboards": "scoreboard waits"}
        description = "Local improvements to " + ", ".join(label for k, label in labels.items() if plan.get(k))
    else:
        description = "kbox reschedule: %d moved / %d renamed, model %d <- %d" % (
            rep["n_moved"], rep["n_renamed"], rep["model_makespan"], rep["static_stall_sum_before"])
    entry = {"kind": "kbox-reschedule",
             "function": function or "", "addr": 0,
             "requested_sass": "<kbox_reschedule>",
             "canonical_sass": description,
             "original_sass": "", "control_preserved": False,
             "rescheduled": rep["n_moved"],
             "reschedule_code": "KBOX_APPLIED",
             # the preset that ran and where it came from, kept with the edit
             **sched_reply(rep),
             **warning,
             "reschedule_changes": [],
             # the decode-back gate above passed these bytes, so their pass goes on record with them
             "verification": "passed",
             "time": utc_stamp()}
    try:
        # rescheduled from p{base_id}: if another writer moved the leaf, a child
        # of p{base_id} would drop its edit, so refuse
        pj, entry = _record_prebuilt_patch(
            cfg, name, entry, os.path.join(_RESCHED_SUBDIR, wname),
            based_on=base_id, expect_active=base_id,
            expect_generation=base_gen,
            expect_base_sha=(_kbox_sha256(cubin_bytes)
                             if not base_id else None),
            expect_source_sha=sha)
    except Exception as exc:
        return 200, {"ok": False, "stage": "history", "name": name,
                     "error": "the rescheduled cubin passed its decode-back "
                              "gate, but activation/immutable history "
                              "persistence failed — it was NOT activated "
                              f"({type(exc).__name__}: {exc})",
                     **summary, "elapsed_ms": _ms(t0)}
    pid = entry["id"]
    fname = entry["cubin"]
    dest = os.path.join(artifact_dir, fname)
    version = None
    version_warning = None
    version_alias = f"patch:{name}:p{pid}"
    try:
        from ..versions import alias_version_id, descriptor_of, alias_kernel
        from .edit import _snapshot_cubin_variant, reused_version
        if entry.get("reused"):
            # bytes this kernel already holds: the reply names their existing version, and no version is saved
            version, evidence = reused_version(cfg, name, entry)
            version_alias = entry.get("version_alias") or version_alias
        else:
            parent_rec = (
                pj.get("patches", {}).get(str(base_id), {}) if base_id else {})
            parent_alias = (
                parent_rec.get("version_alias")
                or (f"patch:{name}:p{base_id}" if base_id
                    else f"current:{name}"))
            parent_id = (
                parent_rec.get("version_id")
                or alias_version_id(cfg.data_dir, parent_alias))
            if descriptor_of(cfg.data_dir, parent_id, kernel=alias_kernel(parent_alias)) is None:
                parent_id = None
            version, evidence = _snapshot_cubin_variant(
                cfg, name, dest, label=f"{name} kbox p{pid}",
                alias=version_alias,
                lineage={
                    "kind": "sass-patch", "parent_id": parent_id,
                    # the version edit.py judges the rows against: the patch rescheduled, else the build
                    "base_version_id": parent_id if base_id else None,
                    "base_alias": parent_alias, "patch_ids": list(pj["stack"]),
                    "patch_id": pid, "engine": "kernelbox.sass_reschedule",
                    **warning,
                })
            fields = {"version_id": version["id"],
                      "version_alias": version_alias,
                      "version_attribution": evidence}
            entry.update(fields)

            # locked and field-scoped: the whole document would republish stale history
            def _stamp(cur: dict):
                rec = (cur.get("patches") or {}).get(str(pid))
                if not isinstance(rec, dict):
                    return False
                rec.update(fields)
                return True
            _locked_patches_update(cfg.workdir, name, _stamp, cfg)
    except Exception as exc:
        evidence = None
        version_warning = (
            "immutable kbox-reschedule snapshot failed: "
            f"{type(exc).__name__}: {exc}")
    return 200, {"ok": True, "stage": "done", "name": name, "applied": True,
                 "patch_id": pid, "patched_cubin": fname, "cubin_sha256": sha,
                 **({"reused": True} if entry.get("reused") else {}),
                 "version_id": version.get("id") if version else None,
                 "version_alias": version_alias if version else None,
                 **({"version_attribution": evidence} if evidence else {}),
                 **({"version_warning": version_warning}
                    if version_warning else {}),
                 "based_on": base_id, "decode_back_gate": "PASS", **summary,
                 **_history_payload(pj),
                 "next": "MANDATORY hardware verdict: POST /api/sassrun "
                         f"{{name, patch_id: {pid}}} vs {{name, patch_id: "
                         f"{base_id}}} and require identical output buffers "
                         "(a static plan is never trusted on its own)",
                 "elapsed_ms": _ms(t0)}


INLINE_OPTIMIZE_KEYS = frozenset({"name", "line", "features", "force", "max_threads", "sched", "source"})


def _block_home(art: dict, label: str, block) -> Tuple[Optional[str], list, Optional[str]]:
    """``(function, rows, None)``: the one function that ships ``block`` and its rows of the block's lines, each
    ``(address, line)``; or ``(None, [], why)``."""
    base = os.path.basename(label)
    homes = []
    for fn, fdata in (art.get("functions") or {}).items():
        own = [(int(r["addr"]), r["src_line"]) for r in (fdata or {}).get("split_insns") or []
               if isinstance(r, dict) and "label" not in r and isinstance(r.get("addr"), int)
               and os.path.basename(str(r.get("file") or "")) == base and r.get("src_line") in block.rows]
        if own:
            homes.append((fn, own))
    if not homes:
        return None, [], "the build shipped no row of this block"
    if len(homes) > 1:
        return None, [], (f"the block ships in {len(homes)} functions ({', '.join(fn for fn, _ in homes)}); "
                          "optimize works on a block one function ships once")
    fn, own = homes[0]
    lines = [ln for _a, ln in own]
    if len(set(lines)) != len(lines):
        return None, [], ("a line of the block ships as several rows (a second copy of the block, or a guard row), "
                          "so its rows cannot move as lines")
    return fn, own, None


def _op_inline_sass_optimize(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """Optimize the order and registers of one Inline SASS block, planned on the kernel's whole shipped SASS,
    answering the block's new source and its diff."""
    t0 = time.monotonic()
    from .inline_words_ops import active_build
    from .validate import unknown_keys
    from ..inline_sass import optimize as _optimize, words as _words
    err = unknown_keys(body, INLINE_OPTIMIZE_KEYS, "inline_sass_optimize")
    if err is not None:
        return err
    name, nerr = _req_name(body)
    if nerr is not None:
        return nerr
    line = body.get("line")
    if not isinstance(line, int) or isinstance(line, bool) or line < 1:
        return 400, {"ok": False, "stage": "request", "error": "'line' must be a line of the block to optimize"}
    force = body.get("force", False)
    if not isinstance(force, bool):
        return 400, {"ok": False, "stage": "request", "error": "'force' must be a boolean"}
    source = body.get("source")
    if source is not None and not isinstance(source, str):
        return 400, {"ok": False, "stage": "request", "error": "'source' must be the source text"}
    max_threads, refusal = _max_threads(body)
    if refusal is not None:
        return refusal
    feats, refusal = optimizer_features(body)
    if refusal is not None:
        return refusal
    try:
        sched_opts = sched_setting.edit_level(cfg.data_dir, body.get("sched"))
        if "sched" in sched_opts:
            sched_setting.sched_spelling(sched_opts["sched"], allowed=sched_setting.SCHED_MODES,
                                         where="inline_sass_optimize sched")
    except ValueError as e:
        return (400 if body.get("sched") is not None else 200), {
            "ok": False, "stage": "request", "code": "sched_mode", "name": name, "error": str(e)}

    def refuse(code: str, error: str, **extra) -> Tuple[int, dict]:
        return 200, {"ok": False, "stage": "optimize", "code": code, "name": name, "error": error, **extra,
                     "elapsed_ms": _ms(t0)}

    build, refusal = active_build(cfg, name)
    if refusal is not None:
        return refusal
    refusal = build.shipped_refusal(cfg, name, source, "optimize")
    if refusal is not None:
        return refusal
    try:
        found = [b for b in _words.blocks(build.source, build.label) if b.open_line <= line <= b.close_line]
    except Exception as e:          # noqa: BLE001 — a source the scanner cannot read is the caller's to fix
        return refuse("unreadable", f"the source's __sass__ blocks could not be read: {e}")
    if not found:
        return refuse("no_block", f"no __sass__ block holds line {line}")
    block = found[-1]                # the innermost, should blocks ever nest
    # a written span pins a row's word, which a new order may not fit: under sched(exact) it ships as written, so the
    # optimizer plans only a block whose words the scheduler fills
    try:
        pinned = _optimize.written_spans(build.source, block)
    except ValueError as e:
        return refuse("unreadable", str(e))
    if pinned:
        return refuse("block_words", f"line {pinned[0]} carries a written control word ({len(pinned)} line(s) of "
                                     "the block do), and the optimizer fills the words itself: strip the block's "
                                     "words (Ctrl+. Strip words: this block, or inline_sass_words {action: strip, "
                                     "line}; a span on the block's brace line or beside a /* */ comment is "
                                     "removed by hand), build, then optimize")
    function, own, why = _block_home(build.art, build.label, block)
    if why:
        return refuse("block_rows", why)

    se, rs, refusal = _kbox_modules()
    if refusal:
        return refusal
    arch, refusal = _served_arch(cfg, name, se)
    if refusal is not None:
        return refusal
    base = _find_cubin(cfg, name)
    if base is None:
        return _no_cubin_refusal(name, cfg)
    pj = _load_patches(cfg.workdir, name)
    # the cubin must be the one the build read above shipped: a patch's cubin is immutable, so the same top patch
    # is the same bytes, and a build that landed in between refuses rather than map one build's rows onto another
    if ((pj.get("stack") or [0])[-1] or 0) != (build.based_on.get("patch") or 0):
        return refuse("state_moved", "the kernel was built again while the block was read; optimize again")
    src, _base_id, refusal = _stack_top_src(cfg, name, pj, base)
    if refusal is not None:
        return refusal
    cubin_bytes = open(src, "rb").read()
    sass = _disasm_bytes(cubin_bytes, function)
    if not sass:
        return refuse("engine", "nvdisasm unavailable — cannot decode the kernel")
    all_rows = rs.rows_from_sass(sass, cubin_bytes, function)
    place = {r[0]: p for p, r in enumerate(all_rows)}
    line_at = {place[a // 16]: ln for a, ln in own if a // 16 in place}
    if len(line_at) != len(own):
        return refuse("block_rows", "the build's rows of this block are not in the active cubin's listing; "
                                    "build again")
    lo, hi = min(line_at), max(line_at)

    def plan(rename: bool):
        """The engine's answer for the block's rows, ``(report, slots)``; slots None when it applied nothing."""
        _new, rep = rs.reschedule(cubin_bytes, sass, kernel=function, arch=arch, rename=rename,
                                  reorder=feats["reorder"], max_threads=max_threads, region=(lo, hi), force=force,
                                  **sched_opts)
        if not rep.get("applied", True):
            return rep, None
        # the engine's region is the one asked for; an answer with no order (an identity refill) moved nothing
        rlo, rhi = rep.get("region") or (lo, hi)
        order = rep.get("order") or list(range(rlo, rhi + 1))
        planned = {idx: text for idx, text in rep.get("intended") or ()}     # slot's instruction -> its new text
        slots = [{"line": line_at.get(j), "old": all_rows[j][1], "new": planned.get(all_rows[p][0], all_rows[j][1])}
                 for p, j in zip(range(rlo, rhi + 1), order)]
        return rep, slots

    # a region's renames exist to free a row to move, so with reordering off the engine renames nothing either
    notes = [] if feats["reorder"] else ["reordering is off, so every row keeps its line and no register is renamed"]
    ran = dict(feats, rename=feats["rename"] and feats["reorder"])
    try:
        try:
            rep, slots = plan(feats["rename"])
        except ValueError as e:
            if not (feats["rename"] and "no free registers" in str(e)):
                raise
            notes.append(f"renames skipped: {e}")
            ran["rename"] = False
            rep, slots = plan(False)
        written = None
        if slots is not None:
            try:
                written = _optimize.apply_plan(build.source, block, slots)
            except ValueError as e:
                if not ran["rename"] or not rep.get("n_renamed"):
                    return refuse("unwritable", f"the plan cannot be written as source: {e}")
                notes.append(f"renames skipped, since the source cannot spell them: {e}")
                ran["rename"] = False
                rep, slots = plan(False)
                written = _optimize.apply_plan(build.source, block, slots) if slots is not None else None
    except ValueError as e:
        return refuse("plan", str(e))
    counts = {"region": [lo, hi], "function": function, "features": ran,
              "model_makespan": rep.get("model_makespan"),
              "static_stall_sum_before": rep.get("static_stall_sum_before"),
              **({"verification": rep["verification"]} if rep.get("verification") is not None else {})}
    if written is None:
        return 200, {"ok": True, "stage": "done", "name": name, "applied": False, "changed": False,
                     "reason": rep.get("reason"), "source": build.source, "diff": "", "notes": notes, **counts,
                     "based_on": build.based_on, "elapsed_ms": _ms(t0)}
    if any(s["line"] is None and s["old"] != all_rows[p][1] for p, s in zip(range(lo, hi + 1), slots)):
        notes.append("bind's own rows and the scheduler's pads moved in the plan; a build puts them back where "
                     "it places them")
    after = written["source"]
    return 200, {"ok": True, "stage": "done", "name": name, "applied": True, "changed": after != build.source,
                 "source": after, "diff": _words.unified_diff(build.source, after, build.label),
                 "moved": written["moved"], "renamed": written["renamed"], "notes": notes, **counts,
                 "based_on": build.based_on,
                 "next": ("land source as one change (the page applies it to the editor; an agent sends it with "
                          "propose_version {name, source}), build, then A/B it on hardware against the build before "
                          "(run with compare): the model's makespan is a static plan"),
                 "elapsed_ms": _ms(t0)}


def reschedule_caps() -> dict:
    """``/api/status`` ``arch_support.kbox_reschedule``: the arches with measured
    tables, read from the engine so it cannot drift from the op's refusals, and the optimizer's switches."""
    from rsi_core import optimize_features
    from .page_surface import PUBLIC_REFUSED_SCHED
    # the presets a public serve refuses (page_surface.public_refusal), so the page greys exactly those
    public = sorted(PUBLIC_REFUSED_SCHED)
    se, _rs, refusal = _kbox_modules()
    if refusal:
        return {"arches": [], "why": "kerneltools is not importable here", "features": optimize_features.describe(),
                "public_refused_sched": public}
    return {"arches": sorted(se.KNOWN_ARCHES),
            "why": "needs measured latency tables; any other arch is "
                   "refused with code arch_unsupported",
            "features": optimize_features.describe(), "public_refused_sched": public}
