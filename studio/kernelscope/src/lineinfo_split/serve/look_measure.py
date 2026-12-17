"""Measure-only runs of a saved state (look mode;
docs/ux/HISTORY_STATE_CONTRACTS.md decision (g), §1.6).

A run, ktime or profile naming ``version_id: v_…`` dispatches that state's frozen
cubin, never the working copy's build, and writes nothing of the working copy
(no artifact, patches, remembered launch, draft or undo step); the launch is the
working copy's plan as it is. The record names the measured state
(``version_id``, ``measured_version_id``, ``cubin_sha256``, ``measured_from:
"look"``). The state must be this target's, with its frozen files here, runnable
(not a marker twin, unless the verb compiles its source instead), and launchable
with the working copy's arguments exactly; anything else refuses in words before
GPU work. A state a SASS patch made runs only once that patch's verification
passed (run/prepare.py takes it through patches.frozen_version_gate). ``patch_id``,
``compare``, ``ref``, ``ref_launch`` and ``phase_a`` refuse beside it. Each op keeps its own wiring; this module owns resolution, the
byte read and the record fields."""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from typing import Optional, Tuple

# the one rule for a build's mode, kept in the item store (versions.py) so the store's readers and
# the engines read it too; every reader in serve/ takes it from here
from ..versions import is_verbatim

MEASURED_FROM = "look"
KEY = "version_id"
CONFLICTS = ("patch_id", "compare", "ref", "ref_launch", "phase_a",
             "early_run_token", "_pending_cubin", "_early_cubin")
INSTEAD = "to change and measure it, use Work from here"


@dataclass(frozen=True)
class LookSubject:
    """A saved state resolved for a measure-only dispatch: id, descriptor,
    frozen artifact, frozen cubin path and sha256."""
    vid: str
    desc: dict
    art: dict
    path: str
    sha: str

    def record(self) -> dict:
        return {"version_id": self.vid, "measured_version_id": self.vid,
                "cubin_sha256": self.sha, "measured_from": MEASURED_FROM}


def _defines_of_build(build) -> Optional[dict]:
    """``launch_spec.defines_provenance`` that never raises on a malformed build
    half: provenance must not break a measurement."""
    from . import launch_spec as ls
    try:
        return ls.defines_provenance(build)
    except Exception:
        return None


def measured_defines(cfg, name: str, look: Optional["LookSubject"]
                     ) -> Optional[dict]:
    """The active define provenance for a measurement of ``name``
    (``{"defines", "defines_from": "launch_spec"}``), or None when there were
    none (omitted from the record). Read from the frozen state in look mode,
    else the working copy's stored build record; never raises. The working-copy
    set is the last saved build config, so an unsaved propose_version lags
    (a known issue); frozen versions are exact."""
    from . import launch_spec as ls
    try:
        if look is not None:
            build = (look.desc or {}).get("build") or {}
        else:
            build = ls.build_view(ls.load_store(cfg.workdir, name)) or {}
    except Exception:
        return None
    return _defines_of_build(build)


def version_defines(desc) -> Optional[list]:
    """A frozen version's sorted define tokens (a compare's reference side, which has no
    LookSubject), ``[]`` when its build record names none, or None when it has no build
    record or the record cannot be read. Never raises."""
    from . import launch_spec as ls
    build = (desc or {}).get("build")
    if not isinstance(build, dict) or not build:
        return None
    try:
        # a build with no defines records no key (buildmemo.build_block); a bad record raises
        blk = ls.defines_provenance(build)
    except Exception:
        return None
    return blk["defines"] if blk else []


#: when verbatim builds began (landed on main at 2026-11-08T16:47Z): a build made before
#: then is never one, whatever its record says or leaves out
VERBATIM_BEGAN = "2026-11-08T16:40:00Z"
#: (data dir, version id) -> (is_verbatim, shed) of that version's artifact, for a build record
#: that does not say: a version never changes, so each artifact is read once in a process
_ARTIFACT_MODE: dict = {}
_ARTIFACT_MODE_MAX = 4096


def _artifact_mode(data_dir: str, desc: dict, kernel: str) -> Optional[Tuple[bool, bool]]:
    """``(is_verbatim, shed)`` of the artifact of build descriptor ``desc``, or None when it
    cannot be read."""
    key = (data_dir, desc.get("id"))
    if key in _ARTIFACT_MODE:
        return _ARTIFACT_MODE[key]
    try:
        from ..versions import resolve_snapshot
        _desc, art = resolve_snapshot(data_dir, desc["id"], require_cubin=False, kernel=kernel)
    except Exception:                       # noqa: BLE001 — an unreadable build says nothing
        return None
    if not isinstance(art, dict):
        return None
    if len(_ARTIFACT_MODE) >= _ARTIFACT_MODE_MAX:
        _ARTIFACT_MODE.clear()
    _ARTIFACT_MODE[key] = got = (is_verbatim(art), bool(art.get("shed")))
    return got


def _built_mode(data_dir: str, desc: dict, kernel: str) -> Optional[Tuple[bool, bool]]:
    """``(verbatim, shed)`` of build descriptor ``desc`` (built_version's), or None when unknown.
    A record says both since buildmemo.build_block wrote ``verbatim`` either way (``shed`` beside
    a True one), so it is read alone. A record from before says ``verbatim: true`` alone
    or nothing (the reported case's builds, and any build an install running older code makes), so its
    artifact decides, by is_verbatim's rule, once per version (_artifact_mode). A build from
    before verbatim builds began (VERBATIM_BEGAN) is never one."""
    build = desc["build"]
    said = build.get("verbatim")
    if said is False:
        return False, False
    if said is True and isinstance(build.get("shed"), bool):
        return True, build["shed"]
    if said is None and str(desc.get("created_at") or "") < VERBATIM_BEGAN:
        return False, False
    got = _artifact_mode(data_dir, desc, kernel)
    if said is True:
        return True, bool(got and got[1])
    return got


def built_verbatim(data_dir: str, vid: Optional[str], kernel: str) -> Optional[bool]:
    """Was version ``vid`` (a derived version: the build it stands on) built verbatim, with verify
    "off" and every statement whole? The rule is :func:`is_verbatim`'s, read from the build record
    where it says and from the build's artifact where it does not (_built_mode). None when no
    build record says, or that artifact cannot be read. Never raises."""
    from ..versions import built_version
    desc = built_version(data_dir, vid, kernel)
    if desc is None:
        return None
    said = desc["build"].get("verbatim")
    if isinstance(said, bool):              # the record says it: no artifact read for its shed
        return said
    mode = _built_mode(data_dir, desc, kernel)
    return None if mode is None else mode[0]


def defines_of_version(data_dir: str, vid: Optional[str], kernel: str) -> Optional[list]:
    """Version ``vid``'s define tokens (:func:`version_defines` of versions.built_version), or
    None when unknown. Never raises."""
    from ..versions import built_version
    desc = built_version(data_dir, vid, kernel)
    return version_defines(desc) if desc is not None else None


#: what a timing or build reply says when its cubin is an unproven line-split build
SPLIT_UNPROVEN = ("built with verify \"off\": this cubin is CUDA Explorer's line-split rewrite of "
                  "the source, not nvcc's compile of it, and no proof says they match, so its "
                  "SASS, times and outputs can differ from what nvcc builds. Build with verify "
                  "\"full\" for anything you time or cite")


#: what a build reply says when no line-split rewrite was proven to match the source, so the
#: source as written is served unsplit
SPLIT_DIFFERS = ("no line-split rewrite was proven to match the source's machine code and line "
                 "table, so this build is the source as written, nvcc's compile, with its "
                 "statement-level line map")


def split_differs(art) -> str:
    """SPLIT_DIFFERS, and whether a background refine was planned. The reply is written before
    the refine starts, which may still refuse (a cap, KSCOPE_SPLIT_REFINE_S=0), so it says "may"."""
    plan = (art.get("split_search") or {}) if isinstance(art, dict) else {}
    return SPLIT_DIFFERS + ("; a background refine may look for a split that does"
                            if plan.get("refine_from") is not None else "")


def build_mode(art) -> str:
    """The proof a build's cubin stands on, as its build record keeps it: "off" (verify "off",
    the unproven split), "scoped" (a proof over verify_kernels only, the TU's other kernels
    unproven) or "full". Only "off" makes a reply warn: a scoped proof covers the kernel the page
    scoped it to, and which function a reply ran is not read yet."""
    if is_split_unproven(art):
        return "off"
    scope = art.get("verify_scope") if isinstance(art, dict) else None
    return "scoped" if isinstance(scope, list) and scope else "full"


def is_split_unproven(art) -> bool:
    """Is this artifact an unproven line-split build (verify "off" before the reported case's fix)?"""
    return isinstance(art, dict) and art.get("verify_mode") == "off"


def stored_verify(data_dir: str, vid: Optional[str], kernel: str) -> Optional[str]:
    """The verify mode version ``vid`` (a derived version: the build it stands on) was built in,
    from its build record: "off" for a verbatim build (built_verbatim), "quick" for a quick build, "scoped" for a proof over
    verify_kernels only, which leaves the TU's other kernels the unproven split, "full" for a proof
    of every kernel, and None when the record does not say (an unproven split from before the reported case, a
    record from before ``verify_mode``, an unknown version). Never raises."""
    from ..versions import built_version
    return _stored(data_dir, built_version(data_dir, vid, kernel), kernel)[0]


def _stored(data_dir: str, desc: Optional[dict], kernel: str) -> Tuple[Optional[str], bool]:
    """stored_verify of build descriptor ``desc``, and whether a busy box shed that build's proof."""
    mode = _built_mode(data_dir, desc, kernel) if desc is not None else None
    if mode is None:
        return None, False
    if mode[0]:
        return "off", mode[1]
    if desc["build"].get("quick"):
        return "quick", False
    have = desc["build"].get("verify_mode")
    return (have if have in ("full", "scoped") else None), False


def verify_of(art) -> str:
    """The verify mode that builds ``art``'s source again the way it was built: "off" for a
    verbatim build, "quick" for a quick one, else "full". A build that must match a stored one (the
    ``__ref`` twin, a checkout or reset that rebuilds a state) asks for it, so it never takes the
    serve's default."""
    return "off" if is_verbatim(art) else "quick" if isinstance(art, dict) and art.get("quick") else "full"


def kept_verify(data_dir: str, name: str, vid: Optional[str] = None) -> Optional[str]:
    """The verify mode a build of a stored version of kernel or project target ``name`` asks for
    when its request names none, so it never takes the serve's default: a rebuild, a project
    target's build (a stale one, one by hand, a program's or project_run's automatic one), a plan
    edit's, a climb's, propose_version's (with edits, or with no source), kernel_new's copy, and a
    reset to a tutorial's shipped text. ``vid`` is the version the build starts from (the
    base_version edits apply to), else ``name``'s current one. It is the mode that version's build
    was asked for (stored_verify): "quick" for a quick build, "off" for a verbatim build, except that a build a busy box shed
    (serve/recompile.py:_shed_if_busy) asks again for the mode it was asked for, which its record
    keeps ("full" for a record from before it did); "full" for any proven build. None when there is
    no build, or none that says, so its first build takes the serve's default."""
    from ..versions import alias_version_id, built_version
    if vid is None:
        try:
            vid = alias_version_id(data_dir, name + ".json")
        except Exception:                   # noqa: BLE001 — no current build to keep
            return None
    desc = built_version(data_dir, vid, name)
    mode, shed = _stored(data_dir, desc, name)
    if mode == "off":
        return (desc["build"].get("shed_from") or "full") if shed else "off"
    return None if mode is None else "quick" if mode == "quick" else "full"


def unproven_note(cfg, name: str, sides) -> Optional[dict]:
    """A reply's ``split_unproven`` ({sides, why}) over ``sides`` [(side name, version id or
    None)], naming each side whose cubin is an unproven line-split build; else None. Each
    version is read once."""
    seen = {}
    for _s, vid in sides:
        if vid and vid not in seen:
            seen[vid] = unproven_mode(cfg.data_dir, vid, name)
    hit = [s for s, vid in sides if vid and seen[vid]]
    return {"sides": hit, "why": SPLIT_UNPROVEN} if hit else None


def split_unproven(data_dir: str, vid: Optional[str], kernel: str) -> bool:
    """Is version ``vid``'s cubin, or part of it, an unproven line-split build?"""
    return unproven_mode(data_dir, vid, kernel) is not None


def unproven_mode(data_dir: str, vid: Optional[str], kernel: str) -> Optional[str]:
    """"off" when version ``vid``'s cubin (a derived version: its build's) is the unproven split
    of a verify "off" build (:func:`build_mode`), else None. Read from the build record's ``verify_mode``,
    or, for a version whose build record predates it, from the build version's artifact; None
    when neither can be read. Never raises."""
    import json
    from .. import items
    from ..versions import built_version, resource_path
    desc = built_version(data_dir, vid, kernel)
    if desc is None:
        return None
    if isinstance(desc["build"].get("verify_mode"), str):
        return "off" if desc["build"]["verify_mode"] == "off" else None
    try:
        path = resource_path(data_dir, desc, "artifact")
        # a version's artifact is an item payload (stored gzip-encoded), never read as a plain file
        return "off" if path and is_split_unproven(json.loads(items.read_payload(path))) else None
    except Exception:
        return None


def built_defines(cfg, name: str, ref_vid: Optional[str],
                  build_vid: Optional[str]) -> Optional[dict]:
    """``{"ref", "build"}``: a compare's two define sets when both are known from frozen build
    records (:func:`defines_of_version`) and differ, else None. ``build_vid`` is the version the
    working artifact was aliased to when the run read it before its dispatch, so a rebuild that
    lands during the dispatch changes nothing; never the working copy's stored record, which
    lags an unsaved propose_version. A look-mode run takes no compare (CONFLICTS)."""
    if not ref_vid or not build_vid:
        return None
    ref = defines_of_version(cfg.data_dir, ref_vid, name)
    build = defines_of_version(cfg.data_dir, build_vid, name) if ref is not None else None
    if build is None or build == ref:
        return None
    return {"ref": ref, "build": build}


def _refuse(status: int, code: str, why: str, name: str) -> Tuple[int, dict]:
    return status, {"ok": False, "stage": "request", "code": code,
                    "name": name, "error": why}


def members(data_dir: str, workdir: Optional[str], name: str) -> list:
    """The artifacts whose states are states of ``name``: its agent-copy family (with ``workdir``)
    and each member's reference twin, since the twin is part of its kernel
    (serve/ref_blocks_build.py). An import named like a twin is a kernel of its own
    (ref_blocks_build.twin_of), never a member."""
    from types import SimpleNamespace
    from .agent_copy import family
    from ..names import is_twin, twin_name
    from .ref_blocks_build import twin_of
    names = family(workdir, name) if workdir else [name]
    at = SimpleNamespace(data_dir=data_dir, workdir=workdir)
    return names + [twin_name(n) for n in names
                    if not is_twin(n) and twin_of(at, twin_name(n)) == n]


def version_of(data_dir: str, name: str, vid: str, desc: dict,
               workdir: Optional[str] = None) -> bool:
    """Whether ``vid`` is a state of ``name``: its descriptor or one of the
    target's aliases names the artifact; with ``workdir``, agent copies' states
    count too (checkout_ops ``_state_of``'s rule). The states of a kernel's reference
    twin are its own: the twin is part of the kernel (serve/ref_blocks_build.py)."""
    from ..versions import alias_names
    from .agent_copy import family_aliases
    names = members(data_dir, workdir, name)
    if (desc.get("resources") or {}).get("original_artifact") in {
            n + ".json" for n in names}:
        return True
    # an alias of the family names exactly the instance ``desc`` was read from
    al = family_aliases(data_dir, names)
    return any(alias_names(data_dir, a, desc) for n in names
               for a in (n + ".json", "current:" + n, *(k for k in al if k.startswith(f"patch:{n}:p"))))


def resolve(cfg, name: str, body: dict, *, pending=None, early=None,
            compiles_source: bool = False
            ) -> Tuple[Optional[LookSubject],
                                                  Optional[Tuple[int, dict]]]:
    """``(None, None)`` without a state, ``(subject, None)`` for one this request
    may measure, else ``(None, refusal)``. Reads only. ``compiles_source``: the
    verb compiles the state's source and never runs its cubin (the CUDA trace),
    so a cubin whose __sass__ blocks are still marker loops does not refuse it;
    the trace's own scan refuses a marker loop in the kernel it compiles."""
    vid = body.get(KEY)
    if vid is None:
        return None, None
    from ..versions import is_version_id
    if not is_version_id(vid):
        return None, _refuse(400, "bad_request", "'version_id' must be a saved "
                             "state's id (v_ and 24 hex): its frozen build is "
                             "measured, never the working copy's", name)
    for k in CONFLICTS:
        v = (pending if k == "_pending_cubin" and pending is not None else
             early if k == "_early_cubin" and early is not None else body.get(k))
        if v is not None and v is not False and not (k == "patch_id" and v == 0):
            return None, _refuse(400, "look_measure_conflict",
                                 f"'{k}' cannot go with 'version_id': a saved "
                                 "state is measured from its own frozen build, "
                                 "alone", name)
    from ..versions import artifact_of, descriptor_in, holders, resolve_snapshot
    # the state of one member of the family: that member's own instance of it
    desc = descriptor_in(cfg.data_dir, vid, members(cfg.data_dir, cfg.workdir, name))
    if not isinstance(desc, dict) and not holders(cfg.data_dir, vid):
        return None, _refuse(404, "unknown_version",
                             f"{vid} is not a saved state on this server", name)
    if not isinstance(desc, dict) or not version_of(cfg.data_dir, name, vid, desc, cfg.workdir):
        return None, _refuse(409, "not_this_target",
                             f"{vid} is not a state of {name}", name)
    from ..versions import resource_path
    sha = (desc.get("hashes") or {}).get("cubin_sha256")
    base = os.path.realpath(cfg.data_dir)
    path = resource_path(cfg.data_dir, desc, "cubin")
    if not path or not path.startswith(base + os.sep) or not os.path.isfile(path) \
            or not (isinstance(sha, str) and len(sha) == 64):
        return None, _refuse(409, "build_not_here",
                             f"{vid}'s frozen build is not on this server (an "
                             "imported pack carries its results only), so "
                             "there is nothing to measure", name)
    _d, art = resolve_snapshot(cfg.data_dir, vid, kernel=artifact_of(desc))
    from ..versions import is_slim, slim_error
    if not isinstance(art, dict) and is_slim(desc):
        return None, _refuse(409, "slim", slim_error(desc), name)
    if not isinstance(art, dict):
        return None, _refuse(409, "snapshot_invalid",
                             f"{vid}'s frozen files do not match its recorded "
                             "hashes; nothing unverifiable is run", name)
    # A saved measure reads this immutable snapshot even if the working target changed.
    from .validate import advanced_arch_refusal
    if refusal := advanced_arch_refusal("measure", art.get("arch"), (desc.get("target") or {}).get("arch")):
        return None, refusal
    if art.get("origin") == "import":
        return None, _refuse(409, "imported",
                             f"{vid} is an imported binary: its launch is a "
                             "captured parameter buffer of the working copy; "
                             + INSTEAD, name)
    from .ref_stamp import marker_twin_why
    twin = None if compiles_source else marker_twin_why(cfg, desc, art, body.get("function"))
    if twin is not None:
        return None, _refuse(409, "marker_twin_not_runnable",
                             f"{vid} may be the inline-SASS marker twin "
                             f"({twin[0]}), not a runnable kernel; " + INSTEAD,
                             name)
    return LookSubject(vid, desc, art, path, sha.lower()), None


def earlier(cfg, name: str, look: Optional[LookSubject]) -> bool:
    """A saved state that is not the working copy's. A plan's GPU lock is the working copy's, so it holds for the
    current build and for the SASS patch active on it (patch_stack.working_state), and not for an earlier state
    (run/gpu.py gpu_arch_lock_refusal). A state is the working copy's when its content id is one of theirs, so either
    form of its id (v_X or v_X.<tag>) and a family member's instance of the same bytes (its twin's, an agent copy's)
    count as current. Heads or a patch stack that cannot be read keep the lock."""
    if look is None:
        return False
    from ..items import ItemError
    from ..patch_stack import PatchesCorrupt, working_state
    from ..versions import alias_version_id, content_id
    try:
        ws = working_state(cfg.data_dir, cfg.workdir, name)
        # "<name>.json" too: working_state takes "current:<name>" first, and the two heads can name different builds;
        # the active patch's alias too, as its record's version_id is taken first and may not be an id
        current = (ws["version"], ws["patch_version"], alias_version_id(cfg.data_dir, name + ".json"),
                   ws["patch"] and alias_version_id(cfg.data_dir, f"patch:{name}:p{ws['patch']}"))
    except (PatchesCorrupt, ItemError, ValueError):
        return False
    return content_id(look.vid) not in {content_id(v) for v in current} - {None}


def read(ls: LookSubject, name: str) -> Tuple[Optional[bytes],
                                               Optional[Tuple[int, dict]]]:
    """The frozen cubin, read once and held to its descriptor's sha256."""
    try:
        with open(ls.path, "rb") as f:
            data = f.read()
    except OSError:
        data = None
    if data is None or hashlib.sha256(data).hexdigest() != ls.sha:
        return None, _refuse(409, "snapshot_invalid",
                             f"{ls.vid}'s frozen cubin on disk is not the one "
                             "its descriptor names; nothing was run", name)
    return data, None


def signature_refusal(ls: LookSubject, cfg, name: str, entry, symbol: str,
                      function: str, args_spec: list, meta: list,
                      expected) -> Optional[Tuple[int, dict]]:
    """None when the state's kernel launches with the working copy's arguments
    as they are (ref_signature's positional binding), else the refusal."""
    from .ref_signature import resolve as _resolve
    sym, order, _binding, err = _resolve(
        ls.path, ls.art, (ls.desc.get("hashes") or {}).get("artifact_sha256"),
        entry, symbol, function, args_spec, meta, expected, build=ls.desc.get("build"))
    if err is None and order is None and sym == symbol:
        return None
    why = (err[1].get("error") if err is not None else
           "its parameters sit in another order than the working copy's")
    return 409, {"ok": False, "stage": "request", "code": "look_signature_differs",
                 "name": name,
                 "error": f"{ls.vid}'s kernel does not take the working copy's "
                          f"arguments as they are: {why}; " + INSTEAD}


def plan_refusal(res, name: str, function: Optional[str] = None) -> Optional[Tuple[int, dict]]:
    """A measure-only run evaluates no plan (its evaluation files are the
    working copy's): None when the resolution is current or absent, else the
    refusal (``res`` from run.resolve_launch with ``evaluate_plan=False``), whose
    hint is the call that unblocks it."""
    pending = getattr(res, "plan_pending", None)
    if not pending:
        return None
    fn = f', function: "{function}"' if function else ""
    return 409, {"ok": False, "stage": "plan", "code": "plan_pending",
                 "name": name,
                 "error": "the launch plan's evaluation is out of date "
                          f"({pending}), and a run with version_id measures the saved "
                          "state with the working copy's evaluated launch and writes "
                          "nothing of the working copy, its plan evaluation included: "
                          "evaluate the plan in the working copy first, then send the "
                          "same request again",
                 "hint": f'plan_eval {{name: "{name}"{fn}}} (or any run of {name} '
                         "without version_id), then the same request with version_id"}


def timing_note() -> dict:
    """``timing.prev`` of a measure-only run: none, since its time is the
    state's; compare it with a state (B) instead."""
    return {"prev": None,
            "prev_why": "measured from look: compare it with a state "
                        "(B, the working copy while you look) instead"}
