"""An MCP measurement whose build is not up to date builds it first, then measures (lane AUTO-BUILD-GB).

run, ktime, profile, sass_trace and trace measure a kernel's working build, and the serve refuses a build that is
stale or not whole: stale_build, build_unfinished, no_cubin, and an inline SASS build whose blocks were never patched
in (marker_twin_not_runnable). Each of those told the agent to build again. Now such a tool builds once, exactly as
``propose_version {name}`` would: the latest version's text with its recorded settings and arch, refused where that
would change the saved work, and its ``__sass__`` blocks patched in again with the serve's defaults. Then it
sends the measurement again, and the reply says so in ``built_first: {reason, version_id}`` (version_id null when
nothing was built). A build that fails or is refused answers with its own reply, carrying the same ``built_first``.

It builds only when nobody else is about to. While a build or inline SASS patch of the kernel is on its way
(patch_wait's watch: another client's build, a phased build's pending upgrade, a page's patch in the seconds after its
build), or this tool is building it for another call, it waits (at most WAIT_MAX_S, and not past a release's drain)
and then sends the measurement again. After a build or patch that was really admitted, or this tool's build for
another call, that answer stands: a refusal left after someone else's build, a cancelled one included, is never built
over. After the seconds' grace alone, with nothing admitted, a refusal still cured goes on to the build. It never
builds while another request that may change the kernel is admitted (a SASS edit, a climb, a person's run, a
tutorial's restore; never a read), and a build_unfinished
refusal is sent again once first, since "the kernel was rebuilt while this run started" is cured by that alone.
The patch history and the admitted requests are read just before the build, so the one gap left is the moment
between that read and the build's admission: a SASS edit saved then is retired to its version (the history slice
"Work from here" adopts again), and another client's build admitted then is superseded by this one, as either is by
any other build pressed in that moment.

It never builds:

- when the call sends ``build: false``, ``expect_version`` (the agent asked to measure the version it saw),
  ``patch_id`` (an id the rebuild would renumber), a ``gpu_type`` or ``arch`` of another arch than the kernel's or
  one the cached catalog cannot place (the rebuild keeps the kernel's arch), or measures no working build
  (staleness._measures_working, and any dry_run);
- when the build's patch history holds anything the rebuild's own patch step would not make again: a SASS edit, or
  an inline SASS apply scoped to one function, forced past its schedule check, or made with options other than the
  serve's defaults, on the stack or undone (a ktime measurement's shard is no edit, and does not count);
- for a refusal that names its own route in a hint (a phased build's pending upgrade, a patch to run instead), that
  names another kernel, or that is stale for another GPU;
- for a reference twin, a project target (project_build builds those) or a batch listing;
- on a person's serve behind the personal front (``server.person``), which charged the call a run and no build
  (person_budget.py), so the hour's build budget stays the front's to spend;
- while the serve drains for a release.

Guests never reach /mcp (guests.PATHS), and a public serve has no /mcp (LiveServer.mcp_on), so neither changes.
"""
from __future__ import annotations

import threading
import time
from typing import Callable, Tuple

from .run_pending import WAIT_DEFAULT_S

TOOLS = frozenset({"run", "ktime", "profile", "sass_trace", "trace"})
KEY = "build"
# a refusal a build cures -> the reason built_first gives
CURES = {"stale_build": "the build is out of date",
         "build_unfinished": "the last build did not finish",
         "no_cubin": "the kernel has no compiled cubin",
         "marker_twin_not_runnable": "inline SASS is not applied to this build"}
# ops that build kernels named in their body's lists, not its name (a tutorial's restore, an install, an import)
NAMELESS_BUILDERS = frozenset({"rebuild", "tutorial_offer", "import_ir", "import_binary", "import_launch",
                               "store_import", "checkout", "reset", "checkout_repair"})
# the longest a call waits for someone else's build: an MCP run's own default wait
WAIT_MAX_S = WAIT_DEFAULT_S
# the caller's keys the build takes too: where it runs, how long it waits for its lane, and its cancel
_BUILD_KEYS = ("boundary", "lock_wait", "cancel_id")
_POLL_S = 0.1
# one build at a time per kernel, of this tool's own, and when it last ended (time.monotonic), so two stale calls
# never both build: a call that finds a build newer than its own start measures again instead
_BUILDING: dict = {}
_BUILDING_GUARD = threading.Lock()
_BUILT: dict = {}


def measure(handler, op: str, args: dict, call: Callable[[dict], Tuple[int, dict]]) -> Tuple[int, dict]:
    """``call(args)``, the tool's own dispatch of ``op``; when its refusal is one a build cures, a build and the
    measurement again, or after someone else's build the measurement again alone."""
    from . import patch_wait
    from .drain import draining
    want = args.pop(KEY, None)
    if want is not None and not isinstance(want, bool):
        from .validate import refuse
        return refuse(400, "request", "bad_build",
                      f"'{KEY}' must be true (build first when the build is not up to date, the default) "
                      "or false (refuse instead)")
    t0 = time.monotonic()
    code, payload = call(dict(args))
    if want is False or not _cured(handler, op, args, payload):
        return code, payload
    srv, name = handler.server, args["name"]
    end = time.monotonic() + min(patch_wait.wait_s(), WAIT_MAX_S)
    # waited: for anything patch_wait's watch sees, the seconds after a build included; someone: for a build or patch
    # really admitted, or a phased upgrade pending, whose answer then stands
    watch, waited, someone = patch_wait._Watch(), False, False
    while True:
        # sampled before the watch looks, so a build the watch sees is one this has seen too, even if it is
        # cancelled the next moment
        someone = someone or _on_its_way(srv, name)
        if watch.coming(srv, name, None) is None:
            break
        if time.monotonic() >= end or draining(srv.workdir):
            return code, payload
        waited = True
        time.sleep(_POLL_S)
    if waited or someone or payload.get("code") == "build_unfinished":
        code, payload = call(dict(args))
        if someone or not _cured(handler, op, args, payload):
            return code, payload
    lock = _build_lock(name)
    while not lock.acquire(timeout=_POLL_S):
        if time.monotonic() >= end or draining(srv.workdir):
            return code, payload
    from .mcp_versions import _artifact_arch, _head_insert, _tool_propose_version
    try:
        if _BUILT.get(name, -1.0) >= t0:
            built = None                    # this tool built the kernel for another call since this call began
        elif _admitted(srv, name) or not _may_build(handler, op, args):
            # read last, just before the build: anything admitted on the kernel, and its patch history
            return code, payload
        else:
            why = reason(payload, name)
            # the kernel's own arch, named: propose_version {name} would fill in the same, but on a boundary that
            # cannot build it would fall back to that boundary's GPU, and so retarget the kernel; named, it refuses
            had = _artifact_arch(srv, name)
            bcode, built = _tool_propose_version(handler, {"name": name, **({"arch": had} if had else {}),
                                                           **{k: args[k] for k in _BUILD_KEYS if k in args}})
            # a build that compiled, its blocks patched or not; a refused one leaves the next call free to try its own
            if isinstance(built, dict) and (built.get("ok") is True or built.get("build_ok") is True):
                _BUILT[name] = time.monotonic()
    finally:
        lock.release()
    if built is None:
        return call(dict(args))             # that build is this call's too, whatever it answered
    if not isinstance(built, dict):
        return bcode, built
    first = {"built_first": {"reason": why, "version_id": built.get("version_id")}}
    if built.get("ok") is not True:
        return bcode, _head_insert(built, first)
    code, payload = call(dict(args))
    return code, (_head_insert(payload, first) if isinstance(payload, dict) else payload)


def reason(payload, name: str) -> str:
    """Why a build of ``name`` would cure the refusal ``payload``, or "" for an answer that is no such refusal."""
    from ..names import _sanitize_name
    if not isinstance(payload, dict) or payload.get("ok") is not False:
        return ""
    why = CURES.get(payload.get("code"))
    if not why or payload.get("hint") or payload.get("compare"):
        return ""
    said = payload.get("name")
    if said is not None and (not isinstance(said, str) or _sanitize_name(said) != name):
        return ""
    if payload.get("code") == "marker_twin_not_runnable" and payload.get("patch_id"):
        return ""                       # a patch made on the twin: a SASS edit, which a rebuild retires
    detail = payload.get("detail")
    if isinstance(detail, dict) and detail.get("batch_artifact"):
        return ""
    fresh = payload.get("freshness")
    reasons = fresh.get("reasons") if isinstance(fresh, dict) else None
    if isinstance(reasons, list) and any(isinstance(r, dict) and r.get("code") == "arch_changed" for r in reasons):
        return ""
    return why


def _cured(handler, op: str, args: dict, payload) -> bool:
    """Whether a build would cure ``payload`` and this caller's call may have one."""
    return bool(reason(payload, args.get("name"))) and _may_build(handler, op, args)


def _may_build(handler, op: str, args: dict) -> bool:
    from ..names import _sanitize_name, is_twin
    from .drain import draining
    from .mcp_versions import _project_artifact_refusal
    from .staleness import _measures_working
    name = args.get("name")
    if not isinstance(name, str) or not name or _sanitize_name(name) != name or is_twin(name):
        return False
    if any(k in args for k in ("expect_version", "patch_id")) \
            or args.get("dry_run") not in (None, False) or not _measures_working(op, args):
        return False
    srv = handler.server
    if getattr(srv, "person", None) is not None or draining(srv.workdir) or not _its_own_gpu(srv, name, args):
        return False
    return _project_artifact_refusal(srv, name) is None and not _held_work(srv, name)


def _its_own_gpu(srv, name: str, args: dict) -> bool:
    """Whether the GPU the call names, if any (``gpu_type``, as the server's instructions ask on every call, or
    ``arch``), is one of the arch the kernel is built for, as the cached catalog says: the rebuild keeps the kernel's
    own arch, so it cures nothing for another GPU, and the dispatcher's early refusal cannot say arch_changed."""
    gpu_type, arch = args.get("gpu_type"), args.get("arch")
    if gpu_type is None and arch is None:
        return True
    from .. import kbox_client
    from ..kbox_shapes import catalog_row
    from ..occupancy import canon_arch
    from .mcp_versions import _artifact_arch
    have = canon_arch(_artifact_arch(srv, name))
    if not have or (arch is not None and canon_arch(arch) != have):
        return False
    if gpu_type is None:
        return True
    cat = (kbox_client.cached_probe() or {}).get("gpu_catalog")
    row = catalog_row(cat.get("gpus"), gpu_type) if isinstance(cat, dict) else None
    return bool(row) and canon_arch(row.get("sm_arch")) == have


def _held_work(srv, name: str) -> bool:
    """Whether ``name``'s patch history, on the stack or undone, holds a record the rebuild's own patch step would
    not make again; an unreadable history counts as one."""
    from ..patch_stack import SHARD_PATCH_KIND
    from .patches import _load_patches
    pj = _load_patches(srv.workdir, name)
    if pj.get("_load_error"):
        return True
    mode = None
    for rec in (pj.get("patches") or {}).values():
        if not isinstance(rec, dict):
            return True
        kind = rec.get("kind")
        if kind == SHARD_PATCH_KIND:
            continue                    # a ktime measurement's shard of the build, no edit of it
        if kind != "inline-sass":
            return True
        mode = _default_mode(srv.data_dir) if mode is None else mode
        if not _plain_apply(rec, mode):
            return True
    return False


def _default_mode(data_dir) -> str:
    """The scheduling preset an inline SASS apply that names none uses now, or "" when it cannot be read."""
    from .sched_setting import resolve
    try:
        return resolve(data_dir)[0].spelling
    except Exception:
        return ""


def _plain_apply(rec: dict, mode: str) -> bool:
    """Whether the inline SASS apply ``rec`` is the one the rebuild's patch step makes: every kernel, the serve's
    preset ``mode`` and the engine's defaults, its schedule checked."""
    from .inline_sass_ops import EngineSettings
    s = EngineSettings.of_entry(rec)
    return (bool(mode) and s.mode == mode and s.functions is None and s.sb_scope == "block" and not s.entry()
            and not rec.get("unverified_schedule"))


def _on_its_way(srv, name: str) -> bool:
    """Whether a build or inline SASS patch of ``name`` is admitted now, or a phased build's upgrade is pending."""
    from . import patch_wait, phased
    if any(patch_wait._producers(srv, name, None)):
        return True
    try:
        return phased.read_pending(srv.workdir, name) is not None
    except Exception:
        return False


def _admitted(srv, name: str) -> bool:
    """Whether a request that may change ``name`` is admitted on this serve now: a write of its working copy
    (exptree.WORKING_WRITES: a build, an edit, a patch activation), one of NAMELESS_BUILDERS naming it or no kernel,
    or a run of it (an op the op table does not mark hermetic). Reads never count. The hermetic mark alone does not
    make a read, because an import is hermetic too."""
    from ..names import _sanitize_name
    from .exptree import WORKING_WRITES
    from .op_table import _op_is_hermetic
    with srv._pending_lock:
        recs = list(srv._pending.values())
    for r in recs:
        if not isinstance(r, dict):
            continue
        said, op = r.get("name"), r.get("op")
        mine = isinstance(said, str) and _sanitize_name(said) == name
        if (mine or said is None) and op in (WORKING_WRITES | NAMELESS_BUILDERS):
            return True
        if mine and not _op_is_hermetic(op, {}):
            return True
    return False


def _build_lock(name: str) -> threading.Lock:
    with _BUILDING_GUARD:
        return _BUILDING.setdefault(name, threading.Lock())
