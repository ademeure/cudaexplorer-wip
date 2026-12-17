"""Plan subjects' names, stems, refs and paths, and the refusal words about them."""
from __future__ import annotations

import contextlib
import contextvars
import hashlib
import json
import os
import re
from typing import Optional, Tuple

from ..launch.wire import MAIN_PLAN
from ..plan_eval import FORMAT_EXT, FORMATS
from ..share_store import open_served_file
from . import providers
from .validate import _OpConfig, refuse


SCHEMA = "lineinfo-split/plan@1"


MAX_SOURCE_BYTES = 512 * 1024
_STEM_RE = re.compile(r"[^A-Za-z0-9_.-]+")
_TAGGED_RE = re.compile(r"_[0-9a-f]{8}$")


def _req400(msg: str, code: str = "bad_request") -> Tuple[int, dict]:
    return refuse(400, "request", code, msg)


def plan_stem(function: str) -> str:
    """One filename component for a kernel function.

    Mangled symbols pass through. Anything sanitized, or already ending in a tag shape, is
    hash-tagged so two spellings that sanitize alike cannot share a file.
    """
    clean = _STEM_RE.sub("_", function).strip("_.") or "kernel"
    if clean == function and len(clean) <= 120 and not _TAGGED_RE.search(clean):
        return clean
    h = hashlib.sha256(function.encode("utf-8")).hexdigest()[:8]
    return f"{clean[:100]}_{h}"


# A bare <stem>.toml is the main plan (MAIN_PLAN, launch/wire.py); a named one is
# <stem>@<name>.toml (docs/PLAN_SWEEPS.md S1). plan_stem never emits "@" or "+", so a file name
# splits back into (stem, plan name, shape).
_PLAN_NAME_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")  # always fullmatch: "$" passes a trailing newline
PLAN_NAME_SEP = "@"
SHAPE_SEP = "+"
# A build's in-file #plan layers: one sidecar beside the kernel's plan files, never a plan file itself
# (serve/plan_infile_layer.py, docs/PLAN_DEFINES.md §7.1).
INFILE_FILE = "infile_plans.json"


def infile_path(d: str) -> str:
    """The in-file layers' sidecar of the plan directory ``d``."""
    return os.path.join(d, INFILE_FILE)


def plan_name_arg(v, key: str = "plan_name"):
    """-> ``(name or None, None)`` or ``(None, refusal)``; None and "main" both mean the main plan."""
    if v is None:
        return None, None
    if not isinstance(v, str) or not _PLAN_NAME_RE.fullmatch(v):
        return None, _req400(
            f"'{key}' must be a plan name: 1-64 of [A-Za-z0-9_-] "
            f"(\"{MAIN_PLAN}\" is the function's main plan; got {v!r})")
    return (None if v == MAIN_PLAN else v), None


def name_suffix(plan_name: Optional[str]) -> str:
    return f"{PLAN_NAME_SEP}{plan_name}" if plan_name else ""


def base_stem(sub: dict) -> str:
    """The subject's stem without its plan name's suffix: the main plan's stem for every named plan."""
    stem = sub["stem"]
    pname = sub.get("plan_name")
    suffix = name_suffix(None if pname in (None, MAIN_PLAN) else pname)
    return stem[:-len(suffix)] if suffix and stem.endswith(suffix) else stem


def _stem_with_legacy(d: str, prefix: str, function: str, suffix: str = "") -> str:
    """The subject stem under plan dir ``d``, honoring an untagged plan file that already exists.

    Only passthrough spellings fall back to the untagged stem: a sanitized spelling was always
    tagged, so following its untagged stem could alias another kernel's file.
    """
    stem = prefix + plan_stem(function)
    if stem == prefix + function:
        return stem + suffix
    clean = _STEM_RE.sub("_", function).strip("_.")
    if clean != function or len(function) > 120:
        return stem + suffix
    legacy = prefix + function
    # A named plan with no file yet follows the base its main plan uses, so the two never split.
    for sfx in ((suffix, "") if suffix else ("",)):
        for base in (stem, legacy):
            if any(os.path.isfile(os.path.join(d, base + sfx + FORMAT_EXT[f])) for f in FORMATS):
                return base + suffix
    return stem + suffix


def _project_stem(d: str, tid: str, function: str, suffix: str = "") -> str:
    """``<tid>/<plan_stem(fn)>``: nesting, not a separator, keeps (target, kernel) unambiguous.

    An older flat ``<tid>__<stem>`` file keeps its name until a nested file exists. A symlinked
    ``<tid>`` directory is ignored on read and refused on write.
    """
    nested = os.path.join(tid, plan_stem(function)) + suffix
    if not os.path.islink(os.path.join(d, tid)) and \
            any(os.path.isfile(os.path.join(d, nested + FORMAT_EXT[f]))
                for f in FORMATS):
        return nested
    legacy = _stem_with_legacy(d, f"{tid}__", function, suffix)
    if any(os.path.isfile(os.path.join(d, legacy + FORMAT_EXT[f])) for f in FORMATS):
        return legacy
    return nested


def _project_plan_dir(cfg: _OpConfig, pid: str, create: bool = False):
    """``<data_dir>/projects/<pid>.plans``, symlink-refusing, created only for a writing request.

    Created here through the confinement check, never by a writer's makedirs, which would follow
    a symlink planted meanwhile.
    """
    from .project_ops import _projects_dir
    from .validate import _checked_dir
    return _checked_dir(_projects_dir(cfg), f"{pid}.plans", "plan directory",
                        "the projects directory", create=create)


def _writes(body: dict, op: str) -> bool:
    return (body.get("source") is not None
            or body.get("copy_from") is not None
            or body.get("write") is True
            or (op == "plan" and body.get("update") is not None)
            or op == "plan_header_clone")


# kernel_new's record that a plan's sizes are made up: a file of the kernel beside its plans, so it
# goes with the kernel. One entry per plan file, holding the sha256 of the text it describes.
from ..plan_eval import MADE_UP_FILE, MADE_UP_SCHEMA


def _made_up_doc(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
    except (OSError, ValueError):
        return {}
    return doc if isinstance(doc, dict) and doc.get("schema") == MADE_UP_SCHEMA else {}


def record_made_up(workdir: str, name: str, plan_file: str, plan_sha256: str,
                   placeholders) -> None:
    """Record that ``name``'s plan file ``plan_file``, whose text has sha256 ``plan_sha256``,
    holds values nothing stated (kernel_new's generated default). Raises OSError when the plan
    file is missing or the record cannot be written."""
    from rsi_core.io import atomic_write_json, locked
    from .validate import _artifact_subdir
    d, err = _artifact_subdir(workdir, name, "plans")
    if err is not None:
        raise OSError(err)
    if os.path.basename(plan_file) != plan_file or not os.path.isfile(os.path.join(d, plan_file)):
        raise OSError(f"no plan file {plan_file!r} of {name!r} to mark as made up")
    path = os.path.join(d, MADE_UP_FILE)
    with locked(path, mkdir=False):
        doc = _made_up_doc(path) or {"schema": MADE_UP_SCHEMA, "plans": {}}
        plans = doc["plans"] if isinstance(doc.get("plans"), dict) else {}
        plans[plan_file] = {"plan_sha256": plan_sha256,
                            "placeholders": [str(p) for p in placeholders]}
        doc["plans"] = plans
        atomic_write_json(path, doc, indent=1, sort_keys=True, mode=0o644)


def made_up_placeholders(workdir: str, name: str, plan_hash) -> Optional[list]:
    """The placeholders :func:`record_made_up` noted for the plan text whose sha256 starts with
    ``plan_hash`` (a plan wire's 16 hex), else None: an edited text has another sha."""
    if not (isinstance(plan_hash, str) and len(plan_hash) >= 16 and isinstance(workdir, str)
            and isinstance(name, str) and name and os.sep not in name):
        return None
    doc = _made_up_doc(os.path.join(workdir, name, "plans", MADE_UP_FILE))
    for rec in (doc.get("plans") or {}).values():
        if isinstance(rec, dict) and str(rec.get("plan_sha256", "")).startswith(plan_hash):
            ph = rec.get("placeholders")
            return [str(p) for p in ph] if isinstance(ph, list) else []
    return None


def _prev_path(sub: dict, fmt: str) -> str:
    return os.path.join(sub["dir"], sub["stem"]) + FORMAT_EXT[fmt] + ".prev"


def _retire_other(sub: dict, keep: str) -> Optional[str]:
    """Move the other format's file to ``<stem>.<ext>.prev`` so at most one plan file exists."""
    moved = None
    for f in FORMATS:
        if f == keep:
            continue
        path = os.path.join(sub["dir"], sub["stem"]) + FORMAT_EXT[f]
        if os.path.islink(path) or not os.path.isfile(path):
            continue
        prev = _prev_path(sub, f)
        os.replace(path, prev)       # OSError propagates: the save must refuse
        moved = prev
    return moved


def _unjudged_eval(ev: dict) -> bool:
    """No signature yet, no evaluator, or a python plan awaiting its grant: such a save lands."""
    return ev.get("stage") in ("subject", "spawn") or bool(ev.get("grant_required"))


def broken_refusal(ev: dict) -> Tuple[int, dict]:
    """A save whose plan does not evaluate: nothing saved, the previous plan untouched."""
    stage = ev.get("stage") or "eval"
    return 400, {"ok": False, "stage": stage, "code": "plan_broken",
                 "saved": False, "broken": True,
                 "error": f"the plan does not evaluate ({stage}: "
                          f"{ev.get('error') or '?'}) — not saved; the "
                          "previous plan is untouched and stays active: runs "
                          "use it",
                 "hint": "fix it and save again; allow_broken: true saves "
                         "it anyway (a GPU verb refuses a broken plan)",
                 "eval": ev}


class _HandBack(Exception):
    """A serve read found what it cannot answer here; the request goes to its lane instead
    (plan_ops._read_in_serve)."""


# The plan files a serve read reads (plan_ops._read_in_serve): {"left": bytes, "read": {path:
# bytes}} while one runs, else None. The read holds the serve's interpreter lock and nothing can
# cancel it, so each file is opened as nofollow.open_regular opens one (no link followed, no wait
# for a FIFO's writer, a regular file of at most the bytes left) and read at most the bytes left
# plus one from that descriptor: a file replaced or grown after the size check hands the read
# back. A path read twice gives the same bytes and counts once.
_SERVE_READ: contextvars.ContextVar = contextvars.ContextVar("plan_serve_read", default=None)


@contextlib.contextmanager
def serve_read_budget(cap: int):
    """Read the plan files under ``cap`` bytes together while the block runs (:data:`_SERVE_READ`)."""
    token = _SERVE_READ.set({"left": cap, "read": {}})
    try:
        yield
    finally:
        _SERVE_READ.reset(token)


def _budgeted(budget: dict, path: str, served: bool) -> Optional[str]:
    """``path``'s text within ``budget``, its lines ended as a text read ends them, or None where
    the unbounded readers below find no file (none there, a link, or for ``served``, a file of the
    share store, which share_store.open_served refuses)."""
    from ..nofollow import SymlinkRefused, open_regular
    from ..served_lifetimes import note_file
    from ..share_store import fd_in_share_dir
    if path not in budget["read"]:
        try:
            fd = open_regular(path, max_bytes=budget["left"])
        except (FileNotFoundError, SymlinkRefused):
            return None
        except OSError as e:                # not a regular file, or past the bytes left
            raise _HandBack(f"a plan file the serve read cannot take: {e}") from None
        with os.fdopen(fd, "rb") as f:
            try:
                if served and fd_in_share_dir(fd, path):
                    return None
                if served:
                    note_file(fd)
                data = f.read(budget["left"] + 1)
            except OSError as e:
                raise _HandBack(f"a plan file could not be read: {e}") from None
        if len(data) > budget["left"]:
            raise _HandBack("the plan's files grew past the serve read's cap")
        budget["left"] -= len(data)
        budget["read"][path] = data
    return budget["read"][path].decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")


def _read_text(path: str) -> Optional[str]:
    try:
        budget = _SERVE_READ.get()
        if budget is not None:
            return _budgeted(budget, path, served=True)
        if os.path.islink(path) or not os.path.isfile(path):
            return None
        with open_served_file(path, "r", encoding="utf-8") as f:
            return f.read()
    except (OSError, UnicodeDecodeError):
        return None


def is_own_ref(plan_ref) -> bool:
    """Is ``plan_ref`` the artifact's own plan (None/True, or a dict without project or program)?"""
    return plan_ref is None or plan_ref is True or (
        isinstance(plan_ref, dict) and "project" not in plan_ref
        and "program" not in plan_ref)


def ref_plan_name(plan_ref) -> Optional[str]:
    if isinstance(plan_ref, dict) and "program" not in plan_ref:
        return plan_ref.get("name") or None
    return None


def ref_shape(plan_ref) -> Optional[str]:
    if isinstance(plan_ref, dict) and "program" not in plan_ref:
        return plan_ref.get("shape") or None
    return None


def plan_owner(cfg, name):
    """The artifact whose plans ``name`` launches with: its kernel for a reference twin, else itself. A twin
    has no plans of its own, so a run of it by name and a compare's reference side launch the same
    (serve/ref_blocks_build.py:twin_of)."""
    if not isinstance(name, str) or getattr(cfg, "data_dir", None) is None:
        return name
    from .ref_blocks_build import twin_of
    return twin_of(cfg, name) or name


def _plan_dir_for(cfg: _OpConfig, name: str, plan_ref):
    """The plan directory for a run body's ``plan`` -> ``(dir, stem_fn, None)`` or ``(None, None, refusal)``.

    ``stem_fn`` maps a function spelling to the file stem.
    """
    if isinstance(plan_ref, dict) and "program" in plan_ref:
        from .program_ops import plan_dir_for_ref
        return plan_dir_for_ref(cfg, plan_ref)
    suffix = name_suffix(ref_plan_name(plan_ref))
    if isinstance(plan_ref, dict) and not is_own_ref(plan_ref):
        pid = plan_ref.get("project")
        tid = plan_ref.get("target")
        if not isinstance(pid, str) or not isinstance(tid, str):
            return None, None, _req400("'plan' must be true/false or {'project': id, 'target': id}")
        from .project_ops import _ID_RE
        if not _ID_RE.match(pid) or not _ID_RE.match(tid):
            return None, None, _req400("'plan.project'/'plan.target' must be valid ids")
        from .project2_store import unknown_project
        missing = unknown_project(cfg, pid)
        if missing is not None and not os.path.lexists(os.path.join(
                cfg.data_dir, "projects", f"{pid}.plans")):
            # project_delete keeps <pid>.plans, which still resolve read-only
            return None, None, missing
        d, derr = _project_plan_dir(cfg, pid)
        if derr is not None:
            return None, None, (200, {"ok": False, "stage": "persist", "error": derr})
        if not os.path.isdir(d):
            return None, None, None
        return d, (lambda fn: _project_stem(d, tid, fn, suffix)), None
    d = os.path.join(cfg.workdir, name, "plans")
    # a missing folder holds no plan, except for the GPU boot of a Run after its build's commit, which reads the
    # folder as that commit will leave it (plan_infile_layer.pending_layers' as_committed)
    if os.path.islink(d) or not (os.path.isdir(d) or _taken_as_committed(d)):
        return None, None, None
    return d, (lambda fn: _stem_with_legacy(d, "", fn, suffix)), None


def _taken_as_committed(d: str) -> bool:
    from .plan_infile_layer import taken_as_committed      # here, because that module imports this one
    return taken_as_committed(d)


def _inherited_ref(cfg: _OpConfig, name: str, plan_ref, d, stem_fn, cands):
    """The project plan ref of a project-built artifact with no plan file of its own, else None.

    A file that exists but is broken stays a refusal: a saved override is never silently replaced.
    """
    if not is_own_ref(plan_ref):
        return None
    if d is not None:
        for fn in cands:
            for f in FORMATS:
                if os.path.isfile(os.path.join(d, stem_fn(fn) + FORMAT_EXT[f])):
                    return None
    from .project2_store import artifact_project_of
    prov = artifact_project_of(cfg, name)
    if prov is None:
        return None
    extra = {k: plan_ref[k] for k in ("name", "shape")
             if isinstance(plan_ref, dict) and plan_ref.get(k)}
    return {"project": prov[0], "target": prov[1], **extra}


# The plan a GPU verb launches under: fresh, evaluated in place, or refused
# (docs/LAUNCH_PLAN.md "Stale evaluations").
PLAN_UNEVALUATED = "plan_unevaluated"
EVAL_PHASE = "evaluating the plan"
EVAL_LOCK_SUFFIX = ".eval.lock"
#: the lock beside it that an op which writes or evaluates the plan holds shared while it waits for the evaluation
#: lock, so that a ktime check holding that lock gives way to it (plan_files.eval_lock's ``announce``)
EVAL_WANT_SUFFIX = ".eval.want.lock"
_NO_EVALUATION = ("it has no valid evaluation (never evaluated, or its last evaluation failed)")
_NO_PLAN_FILE = ("its plan file is gone or unreadable, so the evaluation "
                 "left beside it belongs to no plan")
PLAN_NOT_FOUND = "plan_not_found"
SHAPE_NOT_FOUND = "shape_not_found"


def shape_not_found(shape: str, shapes, where: str, *, why: str = "",
                    plan_name: Optional[str] = None, sweep=None):
    """The refusal of a shape the plan lacks. ``sweep`` is the evaluated plan's ``sweep`` (its
    ``generated`` points): a name read as a point of its product says which dim's value is not
    in it. The error's words name a sample of a long shape list, and ``shapes`` keeps them all."""
    from ..plan_task import NAMES_SAMPLE, outside_sweep, sample_names
    have = list(shapes or [])
    outside = outside_sweep(shape, (sweep or {}).get("generated") if isinstance(sweep, dict) else None)
    off = "; ".join(f"its {o['dim']} = {o['value']} is not a value of the [sweep]'s {o['dim']} "
                    f"(nearest {' and '.join(map(str, o['nearest']))}; its values "
                    f"{sample_names(o['values'], total=o['values_total'])})" for o in outside)
    return 409, {
        "ok": False, "stage": "plan", "code": SHAPE_NOT_FOUND,
        "error": (f"shape {shape!r}: {why or ''}"
                  if why else
                  f"shape {shape!r} is not a [shapes.<name>] point of "
                  f"{where}") + (f": {off}" if off else "")
                 + (f" (its shapes: {sample_names(have)})" if have else
                    " (it declares no [shapes])")
                 + ": nothing was built or run",
        "hint": ("name one of its shapes, or drop 'shape' to run its "
                 "default point" if have else
                 "add [shapes.<name>] tables to the plan, or drop 'shape'")
                + ("; to sweep another value, add it to the plan's [sweep] product and save the plan"
                   if outside else ""),
        # the field keeps every name (callers may read it); only the error's words are sampled
        "shape": shape, "shapes": have,
        **({"not_in_sweep": outside} if outside else {}),
        **({"plan_name": plan_name} if plan_name else {})}


def named_plan_missing(plan_ref, function: str, named: bool = True):
    """``(409, refusal)`` when the request names a plan that is not there, else None.

    Running without it would be a silent substitution. ``named`` False: only a ``shape`` refuses.
    """
    if not isinstance(plan_ref, dict) or "program" in plan_ref:
        return None
    pname = ref_plan_name(plan_ref)
    own = is_own_ref(plan_ref)
    if own and not pname:
        named = False             # the artifact's own main plan is optional
    if not named:
        shape = ref_shape(plan_ref)
        if shape is None:
            return None
        return shape_not_found(
            shape, [], "", why=f"there is no launch plan for {function!r}"
            + (f" in project {plan_ref.get('project')!r} target "
               f"{plan_ref.get('target')!r}" if not own else "")
            + ", so there is no shape to pick")
    which = f"plan {pname!r}" if pname else "the plan"
    if own:
        error = (f"the request names {which}, and {function!r} has no plan "
                 f"of that name ({plan_stem(function)}{name_suffix(pname)}"
                 ".toml): nothing was built or run")
        hint = (f"save it first (plan {{name, function, plan_name: "
                f"{pname!r}, source}}; copy_from: {function!r} starts from "
                "the main plan), name another (plan {name, function} lists "
                "them), or drop 'plan' to use the main plan")
    else:
        error = (f"the request names {which} of project "
                 f"{plan_ref.get('project')!r} target "
                 f"{plan_ref.get('target')!r}, and it has no "
                 + ("plan" if not pname else "plan of that name")
                 + f" for {function!r}: nothing was built or run")
        hint = ("save that plan first (plan {project, target, function, "
                + ("plan_name, " if pname else "") + "source}), name "
                "another, or drop 'plan' to use this kernel's own")
    return 409, {
        "ok": False, "stage": "plan", "code": PLAN_NOT_FOUND,
        "error": error, "hint": hint,
        "plan": ({"name": pname} if own else
                 {k: v for k, v in plan_ref.items() if k != "shape"})}


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _read_json(path: str):
    budget = _SERVE_READ.get()
    try:
        if budget is not None:
            text = _budgeted(budget, path, served=False)
            if text is None:
                return None, None
            d = json.loads(text)
        else:
            if os.path.islink(path) or not os.path.isfile(path):
                return None, None
            with open(path, encoding="utf-8") as f:
                d = json.load(f)
    except (OSError, ValueError) as e:
        return None, f"resolved plan {path} is unreadable: {e}"
    if not isinstance(d, dict) or d.get("schema") != SCHEMA:
        return None, f"resolved plan {path} is not a {SCHEMA} document"
    return d, None


def _eval_blocker(cfg: _OpConfig, loc: dict) -> Optional[dict]:
    """Why this request cannot evaluate the plan, known without running anything: ``{cause, error}`` or None.

    A toml plan is data: only a missing plan file blocks it, and a kernel's in-file layer stands for one.
    """
    if (loc.get("infile") or {}).get("pre_stack"):
        # a sidecar from before blocks stacked, under which the kernel's plan, its plan file on top, would change
        # (plan_infile_layer.pre_stack_stale): only a build records its blocks again
        from .plan_infile_layer import explicit_of, pre_stack_stale
        stale = pre_stack_stale(loc["infile"], explicit_of(loc.get("fmt"), loc.get("src")))
        if stale:
            return {"cause": "infile_rebuild", "error": stale}
    if loc.get("src") is None and not (loc.get("fmt") == "toml" and loc.get("infile")):
        return {"cause": "no_plan_file",
                "error": f"no plan file is left beside {os.path.basename(loc['rj'])} "
                         "to evaluate"}
    if loc.get("fmt") != "python":
        return None
    from . import plan_header
    header_dirs = plan_header.eval_header_dirs(cfg, loc["dir"])
    material = (providers.plan_trust_material(loc["src"], header_dirs)
                if getattr(cfg, "trust_local_python", None) == "ask" else None)
    refusal = providers.require_local_python(
        cfg, what="the python plan", plan_dir=loc["dir"], stem=loc["stem"],
        plan_src=loc["src"], header_dirs=header_dirs, material=material)
    if refusal is None:
        return None
    out = {"cause": "trust", "error": refusal.get("error") or "refused"}
    if refusal.get("grant_required"):
        out["grant_required"] = refusal["grant_required"]
    return out


# the ways out of an unusable plan, by cause; every list ends with running without the plan
_FIXES = {
    # a TOML plan's inputs the workspace rules removed came back as other bytes (serve/plan_inputs_proof.py)
    "inputs_changed": ("run again: the plan's evaluation now holds the inputs drawn again, and the next run uses "
                       "them",),
    "trust": ("write the plan as toml (the launch pane's format select "
              "converts it; a toml plan is data and needs no trust)",
              'Allow this plan to run in the server trust settings.'),
    "no_plan_file": ("save the plan again in the Plan tab (it is evaluated on "
                     "save)", "delete the orphaned resolved plan"),
    "infile_rebuild": ("rebuild the artifact (the page's Build button, or POST /api/recompile) for the plan its "
                       "#plan blocks now give",
                       "put an empty /* #plan */ block just above the kernel's own block to keep the plan it had, "
                       "then rebuild"),
    "timeout": ("make init_once()/run() quicker, or raise "
                "KSCOPE_PLAN_EVAL_TIMEOUT_S",
                "write the plan as toml (recipe fills cost the evaluation "
                "nothing)"),
    # only a ktime check meets these three: its wait for the plan's evaluation lock is bounded
    # (plan_lookup.CHECK_LOCK_WAIT_S), so is its evaluation (plan_lookup.CHECK_EVAL_BUDGET_S), and it evaluates
    # only under that lock
    "busy": ("check again once the other op on the plan ends",),
    "deadline": ("evaluate the plan with plan_eval, which has the bulk ops' longer time limit, then check again",
                 "run the kernel, which evaluates the plan first, under the run's own time limit"),
    "no_lock": ("evaluate the plan with plan_eval, then check again",
                "run the kernel, which evaluates the plan first"),
}


PLAN_FALSE_FIX = "send \"plan\": false to run the stored/default launch on purpose"


def _fixes(cause: str) -> list:
    return [*_FIXES.get(cause, ("fix the plan in the Plan tab (the error names the stage and the key)",)),
            PLAN_FALSE_FIX]


NOTHING_BUILT_OR_RUN = "Nothing was built or run"


def after_build(refusal):
    """A plan refusal given after the subject was built (a project op builds its target first), with
    its words saying so."""
    code, body = refusal
    if isinstance(body, dict) and isinstance(body.get("error"), str) and NOTHING_BUILT_OR_RUN in body["error"]:
        body = dict(body, error=body["error"].replace(
            NOTHING_BUILT_OR_RUN, "The target is built, but nothing was run"))
    return code, body


def unevaluated_cause(blocker: Optional[dict], ev: Optional[dict]) -> Tuple[str, str]:
    """``(cause, detail)`` of a plan with no usable evaluation: the blocker's, else the failed evaluation's."""
    if blocker is not None:
        return blocker["cause"], blocker["error"]
    ev = ev or {}
    return ("timeout" if ev.get("stage") == "timeout" else "eval_error",
            f"{ev.get('stage') or 'eval'}: {ev.get('error') or 'failed'}")


def unevaluated_refusal(loc: dict, why: list, *, blocker: Optional[dict] = None,
                        ev: Optional[dict] = None):
    """The 409 of a GPU verb whose plan has no usable evaluation and cannot get one here."""
    fmt = loc.get("fmt") or (loc.get("doc") or {}).get("format") or "?"
    cause, detail = unevaluated_cause(blocker, ev)
    if blocker is not None:
        cannot = "this request cannot evaluate it"
    else:
        ev, cannot = ev or {}, "evaluating it failed"
    fixes = _fixes(cause)
    extra = {"cause": cause, "fixes": fixes,
             "plan": {"label": loc.get("label"), "format": fmt,
                      "path": loc.get("path") or loc.get("rj"),
                      "stale": list(why)}}
    if blocker is not None and blocker.get("grant_required"):
        extra["grant_required"] = blocker["grant_required"]
    if ev is not None:
        extra["eval"] = {k: ev[k] for k in ("stage", "error", "tb", "stderr",
                                            "elapsed_ms", "code")
                         if ev.get(k) is not None}
    return refuse(
        409, "plan", PLAN_UNEVALUATED,
        f"the launch plan of {loc.get('label')} ({fmt}) cannot be used: "
        f"{'; '.join(why)} — and {cannot} ({detail}). {NOTHING_BUILT_OR_RUN}: a GPU verb runs the "
        "kernel's plan, never a stand-in launch",
        hint="Fix: " + "; or ".join(fixes), **extra)
