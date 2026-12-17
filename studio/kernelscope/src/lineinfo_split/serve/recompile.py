"""POST /api/recompile and /api/recompile_upgrade: build a posted source into its verified artifact.

A build runs under the per-name build lock (items/buildlock.py) as a pipeline: prepare the request
(recompile_prepare.py), replay a proven memo hit or build (phased, the eager fast path, or the
plain pipeline), then commit through the shared transactional tail (recompile_persist.py).
``phased: true`` replies with phase A and /api/recompile_upgrade commits phase B
(recompile_phased.py).

A phased recompile looks at its cooperative stop (serve/op_stop.py): under the build lock, after
prepare, inside its builds (their cancel) and at the commit before its first published byte. A
stop that wins answers ``stage: "cancelled"`` (recompile_phased.stopped_reply) and never falls
through to the plain build.
"""
from __future__ import annotations

import contextlib
import os
import re
import time
from typing import Optional, Tuple

from .. import box_level, cuda_shim, items, pipeline, stages, verify, versions
from ..source_text import refusal_fields
from . import artifact_slice, buildmemo, compile_cost, inline_sass_build, launch_spec, op_stop, phased
from . import ref_blocks_build, run_preboot, source_stamps
from .op_schema_keys import NO_PROOF_MODES
from ..items import buildlock
from ..items.buildlock import BuildLockHandle
from .recompile_persist import DeclineReplay, artifact_or_error, persist_artifact
from .recompile_phased import start_phased, stopped_reply, upgrade
from .recompile_prepare import prepare_build, reserved_refusal
from .staleness import note_build
from .validate import _OpConfig, _exc_payload, _ms, _req_name, _sanitize_name, refuse

Reply = Tuple[int, dict]

# Every key /api/recompile reads (documented in serve/op_schemas.py). `need_ptx` and `early_run`
# act only on a phased build; the dispatcher pops `preempt`. `run_follows` says a Run follows the
# reply (serve/run_preboot.py).
RECOMPILE_KEYS = frozenset({"name", "source", "files", "main", "include_dirs", "project_root", "arch",
                            "gpu_type", "nvcc_flags", "defines", "split", "lineinfo_mode", "lineinfo_files",
                            "verify", "inline_artifact", "phased", "need_ptx", "early_run", "run_follows",
                            "preempt", "fast_function", "fast_sections", "inline_slice", "expect_version"})

RECOMPILE_UPGRADE_KEYS = frozenset({"name", "upgrade_token", "inline_artifact", "panes_if_changed",
                                    "inline_slice"})


def _note_pinned_slots() -> None:
    """The nvdisasm slot count this serve pinned at its start ($NVDISASM_SLOTS: a person's serve pins the box's,
    personal_backend.pin_nvdisasm_slots) as the build's counter, so its STAGE lines say it. The
    variable's value is what nvdisasm's own slots() reads, with no read of the box while it is set; a serve
    that pinned none says nothing here, and its inline SASS apply's warm notes the count it reads
    (edit._warm_with_room)."""
    try:                                    # a pin as nvdisasm parses it; anything else would read the box
        int(os.environ.get("NVDISASM_SLOTS", "").strip())
    except ValueError:
        return
    from rsi_core import nvdisasm as nvd
    stages.note_first(nvdisasm_slots=nvd.slots())


def build(cfg: _OpConfig, body: dict, publish=None, claim: bool = False,
          after_prepare=None) -> Tuple[int, dict]:
    """Build ``name`` from the posted source and persist the verified artifact.

    ``phased: true`` replies with phase A (the source compiled as written) and the caller finishes
    with /api/recompile_upgrade; phase B is never skipped. A phased verify "off" build replies with
    its finished verbatim artifact as the view, and its upgrade only saves it. ``need_ptx: false``
    skips phase A's PTX pass. Any unavailable fast path falls through to the ordinary synchronous
    build.
    ``claim``: a request's own build, which records who made a target it creates
    (serve/agent_copy.py:note_made) under the same lock. ``after_prepare(prep)`` runs once the
    source is on disk and no memo replay answers, just before the compile (advisory: its
    exceptions are swallowed).

    A build whose own compiler the front killed to make room (box_level.stopped_for_room: the box
    ran short of memory, design section 5, step 3) is built once more, from the start, so its first
    build's phase B and locks are let go as after any failed build. That second build waits for the
    box to be no longer very busy (_wait_for_room). One that cannot start then, or is stopped
    again, answers ``heavy_build_stopped``. It is not built again when a cancel stopped it or a
    newer request for the kernel has come since (the supersede stamp): that one builds instead.
    Each build keeps its own record of a stop for room (box_level.begin_build), and puts back the
    one of the build around it when it ends, so one target of a project build never refuses or
    retries the next. A limit's stop still holds for the whole op.
    """
    # the parse shim, remade here only if a temp cleaner removed it (cuda_shim.write_early), so the
    # builds after this one parse through a settled shim. This build's own background parse starts
    # soon after and may still find the shim inside the settle window, and then it is not kept
    cuda_shim.write_early()
    name = _req_name(body)[0]
    stop = op_stop.of(cfg)
    seen = phased.read_supersede(cfg.workdir, name) if name else 0
    outer = box_level.begin_build()
    first = source_stamps.mark()
    try:
        reply = _build_once(cfg, body, publish, claim, after_prepare)
        if _built(reply) or not box_level.stopped_for_room() or op_stop.asked(stop) \
                or (name and phased.read_supersede(cfg.workdir, name) != seen):
            return reply
        if stop is not None and not stop.reopen():  # a phased reply committed the stop; a cancel since applies
            return stopped_reply(stop, name)
        box_level.begin_build()                     # so the second build's compiles may start
        again, guard = _again_for_room(body, first)
        with guard:
            reply = _build_once(cfg, again, publish, claim, after_prepare)
        if _built(reply) or op_stop.asked(stop) or not box_level.stopped_for_room():
            return reply                            # its result, or its cancel's own answer
        return _heavy_build_stopped()
    finally:
        box_level.end_build(outer)


def _again_for_room(body: dict, first: int):
    """The body of a build stopped for room, built once more, and the guard it runs under. A
    fallback (``_fallback_of``) that wrote its files before the stop would see its own write as a
    save of phase A's files, so it is built again without that key, under the stamps of what it
    wrote itself (source_stamps.unless_saved): a save since still refuses. One stopped before
    it wrote keeps its key. ``first`` is the source_stamps.mark before the first build."""
    again = dict(body, _stopped_for_room=True)
    own = source_stamps.stamps_here(after=first) if body.get("_fallback_of") is not None else {}
    if not own:
        return again, contextlib.nullcontext()
    again.pop("_fallback_of")
    return again, source_stamps.unless_saved(_req_name(body)[0], own)


def _built(reply: Reply) -> bool:
    return isinstance(reply[1], dict) and reply[1].get("ok") is True


def _heavy_build_stopped() -> Reply:
    return refuse(503, "busy", "heavy_build_stopped",
                  "The machine ran short of memory, so your heavy build was stopped before it could run everyone "
                  "out, and there was still no room to start it again. Nothing else of yours was stopped. Try "
                  "again in a minute.", retry=True, retry_after_s=int(box_level.HEAVY_QUEUE_S))


def _build_once(cfg: _OpConfig, body: dict, publish, claim: bool, after_prepare) -> Tuple[int, dict]:
    name, nerr = _req_name(body)
    if nerr is not None:
        return nerr
    refused = reserved_refusal(name, cfg.data_dir)       # before the lock file and the supersede stamp
    if refused is not None:
        return refused
    bad = artifact_slice.view_keys_error(body)
    if bad:
        return refuse(400, "request", "bad_request", bad)
    with buildlock.build_lock(cfg.data_dir, name) as lk:
        if 'expect_version' in body:
            if not items.heads.alive(cfg.data_dir, name):
                return _kernel_gone(f"Nothing was built, because expect_version asks for an existing kernel and no "
                                    f"kernel named {name!r} exists here (it was never built, or it was deleted).")
            expected = body['expect_version']
            if expected is not None and versions.content_id(expected) is None:
                return refuse(400, 'request', 'bad_request', 'expect_version must be a saved version or null for an existing kernel.')
            if expected is not None:
                current = versions.alias_version_id(cfg.data_dir, name + '.json')
                shown = versions.version_item(cfg.data_dir, expected, kernel=name)
                live = versions.version_item(cfg.data_dir, current, kernel=name) if current else None
                if shown is None or live is None or shown['id'] != live['id']:
                    return refuse(409, 'request', 'subject_moved', 'This kernel changed since it was opened. Refresh before building it.')
        if "_if_version" in body and versions.alias_version_id(
                cfg.data_dir, name + ".json") != body["_if_version"]:
            return refuse(409, "request", "subject_moved",
                          "This item changed while the rebuild was waiting. Refresh and try again.")
        if body.get("_rebuild_existing") and not versions.alias_version_id(cfg.data_dir, name + ".json"):
            from .demo_state import artifact
            from .patches import _find_cubin
            from ..launch.records import index_row
            previous = artifact(cfg.data_dir, name)
            if previous:
                versions.snapshot_version(cfg.data_dir, previous, artifact_file=name + ".json",
                                          label=name, index_entry=index_row(cfg.data_dir, name),
                                          cubin_path=_find_cubin(cfg, name))
        # a first phased build in phase B has only its fast artifact: not fresh for another
        fresh = claim and not (versions.artifact_claimed(cfg.data_dir, name) or os.path.exists(
            os.path.join(cfg.data_dir, name + phased.FAST_SUFFIX)))
        code, payload = _op_recompile_locked(cfg, body, lk, publish=publish,
                                             after_prepare=after_prepare)
        project = body.get("_project")
        note_build(cfg, name, payload, project.get("revision") if isinstance(project, dict) else None)
        if fresh and isinstance(payload, dict) and payload.get("ok") is True:
            # a first phased build has only its fast artifact here: the work dir decides
            from .catalog_ops import _note_made
            _note_made(cfg, name, payload)
    return code, payload


def _op_recompile(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """Build the posted source and persist its verified artifact. The request's own nvcc_flags
    keep the fast-math default here, at the boundary; internal rebuilds pass theirs literally."""
    refused = (_project_artifact_refusal(cfg, body.get("name"))
               or _twin_refusal(cfg, body.get("name")))
    if refused is not None:
        return refused
    if body.get("nvcc_flags") is not None:
        flags, why = launch_spec.request_nvcc_flags(body["nvcc_flags"])
        if why is not None:
            return refuse(400, "request", "bad_request", why)
        body = dict(body, nvcc_flags=flags)
    return build(cfg, body, claim=True)


# every project target's artifact name ends so (project2_store.artifact_name): an ordinary name
# never reads the project documents
_TARGET_NAME_TAIL = re.compile(r"_[0-9a-f]{8}\Z")


def _project_artifact_refusal(cfg: _OpConfig, name) -> Optional[Reply]:
    """A project target's artifact builds through its project: a recompile of it would detach it
    into one file named after the artifact, its provenance off the project paths and the project's
    headers unresolved. None for any other name."""
    name = _sanitize_name(name) if isinstance(name, str) else None   # as _req_name builds it
    if not (name and _TARGET_NAME_TAIL.search(name)):
        return None
    from .project2_store import artifact_project_of
    prov = artifact_project_of(cfg, name)
    if prov is None:
        return None
    pid, tid = prov
    return refuse(409, "request", "project_artifact",
                  f"{name!r} is the build of project {pid!r}'s target {tid!r}: a recompile would "
                  "rebuild it detached from the project, as one file named after the artifact",
                  hint=f'build it through the project: project_build {{id: "{pid}", target: "{tid}"}} '
                       'rebuilds it; add files: {"<path>": "<new text>"} to edit it')


def _twin_refusal(cfg: _OpConfig, name) -> Optional[Reply]:
    """``<kernel>__ref`` beside an existing kernel is that kernel's reference, built from the kernel's source
    (serve/ref_blocks_build.py): a build by that name would pass for it, hidden and deleted with the kernel.
    None for any other name, an import named like a twin included."""
    name = _sanitize_name(name) if isinstance(name, str) else None
    if not name:
        return None
    kernel = ref_blocks_build.twin_of(cfg, name)
    if kernel is None:
        return None
    return refuse(409, "request", "part_of_kernel",
                  f"{name!r} is the reference of kernel {kernel!r}, built from {kernel!r}'s source",
                  hint=f"change {kernel!r}'s source to change its reference, or name this kernel without the "
                       "'__ref' ending")


def _op_recompile_upgrade(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """Collect and verify phase B for a parked phase-A build, then commit it. A GPU boot the build
    carried for the Run that follows stops as that Run dispatches (run_preboot.dispatching)."""
    return upgrade(cfg, body)


def _op_recompile_locked(cfg: _OpConfig, body: dict,
                         lk: Optional[BuildLockHandle] = None, publish=None, after_prepare=None
                         ) -> Tuple[int, dict]:
    # here, not in build(): kernel_new (the host's person_build) and a checkout's base build come here directly
    _note_pinned_slots()
    code, payload = _recompile_locked(cfg, body, lk, publish=publish, after_prepare=after_prepare)
    _after_commit(cfg, body, payload)
    return code, payload


def _after_commit(cfg: _OpConfig, body: dict, payload) -> None:
    """Every committed build under its build lock (a recompile, a project build, a checkout, kernel_new;
    a phased build commits in recompile_phased.upgrade, which calls it there): the reference pin as it stands,
    in the reply (serve/ref_blocks_build.py:after_commit). A build never builds the source's reference and never
    changes the pin."""
    name, _ = _req_name(body)
    if name:
        ref_blocks_build.after_commit(cfg, name, payload)


def _recompile_locked(cfg: _OpConfig, body: dict, lk: Optional[BuildLockHandle] = None, publish=None,
                      after_prepare=None) -> Tuple[int, dict]:
    """Keep the family's writer lease continuously through the build's final writes. A request that
    names the kernel it shows (``expect_version``) never makes that kernel again after a delete; one
    without it creates the name, as a first build does."""
    name, _ = _req_name(body)
    if not name:
        return _recompile_written(cfg, body, lk, publish=publish, after_prepare=after_prepare)
    maker = 'expect_version' not in body
    try:
        # A first build claims its name only at prepare's first write, so a request that prepare
        # refuses leaves no empty claim behind (_recompile_written).
        with (items.heads.kernel_lock(cfg.data_dir, name) if maker
              else items.heads.kernel_write(cfg.data_dir, name)):
            return _recompile_written(cfg, body, lk, publish=publish, after_prepare=after_prepare,
                                      claim=maker)
    except items.ItemError as e:
        if e.code != "kernel_gone":
            raise
        return _kernel_gone(f"The kernel {name!r} was deleted while this build ran, so nothing was built.")


def _kernel_gone(error: str) -> Reply:
    """The page shows its own sentence and a Recreate button for it (webui/livestatus.js renderOpError).
    An agent reads these words. build() checks a sent expect_version before anything else, and there the
    serve cannot tell a name never built from a deleted one, so that sentence names both rather than plant
    a delete that never happened; later, the kernel existed when the build began."""
    return refuse(409, "request", "kernel_gone", error,
                  hint="build it again, without expect_version if you sent one, to make it as a new kernel")


def _recompile_written(cfg: _OpConfig, body: dict, lk: Optional[BuildLockHandle] = None,
                       publish=None, after_prepare=None, claim=False) -> Tuple[int, dict]:
    """The build, and what becomes of an upgrade its write gate stopped (:func:`_retire_stopped`)."""
    gate = _GateRecord()
    reply = _recompile_steps(cfg, body, lk, publish, after_prepare, claim, gate)
    return _retire_stopped(cfg, _req_name(body)[0], gate, reply)


class _GateRecord:
    """What a build's write gate did: whether it ran, and the upgrade token of the parked phased
    build it stopped (phased.stop_parked), whose upgrade can never land after that."""

    def __init__(self):
        self.ran = False
        self.stopped: Optional[str] = None


# The refusals that keep a person's work (serve/source_stamps.py, recompile_prepare._unbuilt_work)
# a sweep save's refusal of a source saved while its build waited (recompile_prepare._write_single_source) is
# one too
KEPT_WORK = ("saved_during_build", "unbuilt_work", "fallback_unverified", "saved_source_moved")


def _retire_stopped(cfg: _OpConfig, name, gate: _GateRecord, reply: Reply) -> Reply:
    """A build that refused to keep a person's work after its gate stopped a parked build leaves
    that build's pending marker with nothing to land it, so every op gated on the upgrade would
    refuse until another build lands. That upgrade is retired
    (recompile_phased.retire_upgrade), and the refusal says so."""
    code, payload = reply
    # a build its own stop reached in the gate's wait ("cancelled") lands nothing either
    if not isinstance(payload, dict) or not name or (payload.get("code") not in KEPT_WORK
                                                     and payload.get("stage") != "cancelled"):
        return reply
    if gate.stopped is not None:
        from .recompile_phased import retire_upgrade
        fields = retire_upgrade(cfg, name, gate.stopped,
                                "a newer build stopped it and then refused, to keep a person's work")
        if fields:
            payload.update(fields)
            payload["error"] += (" To make room for this build, the background verify of the "
                                 "kernel's last build was stopped first, and it cannot finish now, "
                                 "so it was dropped: the kernel's artifact is its last verified "
                                 "build again, and the operations that waited on that verify answer "
                                 "about it.")
            return reply
    if gate.ran and payload.get("code") == "unbuilt_work" and phased.read_pending(cfg.workdir, name):
        payload["error"] += " An upgrade of its last build is still pending, so build the saved text next."
    return reply


def _recompile_steps(cfg: _OpConfig, body: dict, lk: Optional[BuildLockHandle], publish,
                     after_prepare, claim: bool, gate: _GateRecord) -> Tuple[int, dict]:
    t_prep = time.monotonic()
    # The supersede stamp as of this request, read before prepare: any strictly newer stamp during
    # the build means a newer edit is waiting and the background proof builds a dead source.
    name, _ = _req_name(body)
    stop = op_stop.of(cfg)
    if op_stop.asked(stop):
        return stopped_reply(stop, name)       # stopped before it wrote anything
    my_supersede_seq = phased.read_supersede(cfg.workdir, name) if name else 0
    # prepare refuses a bad name before its first write, so the hook always has one

    def before_write():
        if claim:
            items.heads.claim(cfg.data_dir, name)
        reply, gate.stopped = _take_the_tree(cfg, name, stop)
        gate.ran = True
        return reply
    prep, err = prepare_build(cfg, body, before_write=before_write)
    if err is not None:
        return err
    return _steps_after_prepare(cfg, body, lk, publish, after_prepare, stop, name, prep, my_supersede_seq, t_prep)


def _steps_after_prepare(cfg: _OpConfig, body: dict, lk: Optional[BuildLockHandle], publish, after_prepare,
                         stop: Optional[op_stop.OpStop], name: str, prep: dict, my_supersede_seq: int,
                         t_prep: float) -> Tuple[int, dict]:
    if op_stop.asked(stop):
        return stopped_reply(stop, name, prep)
    prep["_publish"] = publish
    prep["prepare_ms"] = _ms(t_prep)
    prep["supersede_seq"] = my_supersede_seq
    t0 = time.monotonic()

    # The memo comes before the phased branch: a proven hit already has the proof, so phase A would
    # trade a verified artifact for an unverified view.
    replay = _proven_memo_hit(cfg, prep)
    prep["memo_state"] = "hit" if replay is not None else ("miss" if prep["memo_ok"] else "off")
    stages.note(memo=prep["memo_state"])    # "hit", "miss" and "off" are three different facts
    if replay is not None:
        art, memo_cubin, desc = replay
        if stop is not None and not stop.commit():
            return stopped_reply(stop, name, prep)
        # A hit does not skip the transactional tail: its order is about the state on disk.
        try:
            with stages.span(stages.PERSIST):
                return persist_artifact(cfg, prep, art, _ms(t0), memo_cubin=memo_cubin, memo_version=desc)
        except DeclineReplay as decline:
            # the refresh failed: nothing was written, so build for real; the memo entry stays
            prep["body_only_blocked_why"] = decline.why
            prep["memo_state"] = "miss"
            stages.note(memo="miss")
            # the commit was the replay's, which wrote nothing: a stop asked since applies now
            if stop is not None and not stop.reopen():
                return stopped_reply(stop, name, prep)
    if after_prepare is not None:
        with contextlib.suppress(Exception):
            after_prepare(prep)
    refused = _wait_for_room(cfg, prep, bool(body.get("_stopped_for_room")), stop)
    if refused is not None:
        return refused
    _shed_if_busy(cfg, prep)
    # the compile begins: the GPU of a Run this build arms starts now, off by default
    # (serve/run_preboot.py); its early run stops the boot as it dispatches, the reply at the latest,
    # except for a __sass__ source, whose Run stops it as that Run dispatches
    prep["run_boot"] = boot = run_preboot.begin(cfg, body, prep)
    reply = None
    try:
        reply = _build(cfg, body, prep, pipeline, lk, t0)
    finally:
        run_preboot.answered(cfg, boot, body, prep, reply)
    if reply[0] == 200 and isinstance(reply[1], dict) and reply[1].get("ok"):
        compile_cost.note(cfg.workdir, prep["name"])     # what a busy box reads before this kernel's next build
    elif box_level.needed_more_memory():                 # a heavy kernel, whatever its compiles took
        compile_cost.note(cfg.workdir, prep["name"], heavy=True)
    return reply


def _wait_for_room(cfg: _OpConfig, prep: dict, stopped_before: bool,
                   stop: Optional[op_stop.OpStop], what: str = "your heavy build") -> Optional[Reply]:
    """A heavy build does not start on a very busy box (design section 8): it waits here, before its first
    compile, until the front says the box is no longer very busy, and then builds under the level it sees.
    It waits for up to box_level.HEAVY_QUEUE_S, and is refused if the box is still very busy then. None: build.

    A heavy build is one whose last compile took over box_level.HEAVY_COMPILE_S (compile_cost.py), or one the
    front stopped for room once (``stopped_before``, from build()). A light build never waits, so the first
    build of a heavy kernel does not either, and is limited as any build is on a very busy box. Decided after
    the memo, as _shed_if_busy is: a replay compiles nothing. A cancel of a phased build (``stop``) ends the
    wait at once; any other build's cancel kills its worker, the wait with it. A collect that compiles its
    build's proof waits here too (recompile_phased.proof_refusal), and its refusal names that proof
    (``what``)."""
    if box_level.current() != box_level.VERY_BUSY:
        return None
    last_s = compile_cost.last_s(cfg.workdir, prep["name"])
    if not stopped_before and (last_s is None or last_s <= box_level.HEAVY_COMPILE_S):
        return None
    if stop is not None:
        stop.on_stop(box_level.wake)
    with stages.span("heavy_queue"):
        room = box_level.wait_while_very_busy(box_level.HEAVY_QUEUE_S, lambda: op_stop.asked(stop), cfg.workdir)
    if op_stop.asked(stop):
        return stopped_reply(stop, prep["name"], prep)
    if room:
        return None
    if stopped_before:
        return _heavy_build_stopped()
    return refuse(503, "busy", "heavy_build_queued",
                  f"The machine is very busy, so {what} could not start: this kernel's last compile "
                  f"took {last_s:.0f} s. Nothing else of yours was stopped. Try again in a minute.",
                  retry=True, retry_after_s=int(box_level.HEAVY_QUEUE_S))


def _shed_if_busy(cfg: _OpConfig, prep: dict) -> None:
    """A busy box drops this build's optional compiles (box_level.shed): it runs as verify "off" does, one
    compile of the source as written, and says so (``prep["shed"]`` reaches the reply and the artifact).

    Decided here, after the memo: a source that was already built and proven replays with no compile at all,
    which is cheaper for the box than any build and leaves the person their mapping and proof. A shed build
    is not put in the memo, so it never answers a later request for the "off" build someone asked for, and
    its word never travels with a replay.

    What a busy box knows of a kernel is its last build (compile_cost.py), so the first build of a heavy
    kernel on a busy box is not shed; a very busy box sheds every build."""
    if prep.get("verify_mode") == "off" or box_level.current() in (None, box_level.QUIET):
        return                      # nothing to drop, or no reason to: the cost record is not even read
    shed = box_level.shed(compile_cost.last_s(cfg.workdir, prep["name"]))
    if shed is None:
        return
    # The version keeps the key of the "off" build it is, so a trace or a reference twin reads how it was built;
    # memo_ok keeps it out of the memo all the same. A deferred dependency scan makes that key at its end
    # (finalize_memo), a finished one here.
    material = prep.get("memo_material")
    key = None
    if material is not None:
        prep["memo_material"] = material = dict(material, verify_mode="off")
        if prep.get("memo_key"):
            key = buildmemo.memo_key(material)
    # the mode it was asked for stays in its record, so a build made from it asks for that again
    # (look_measure.kept_verify)
    prep.update(shed=shed, shed_from=prep.get("verify_mode") or "full", verify_mode="off", memo_key=key,
                memo_ok=False, memo_state="off",
                memo_skip_why="the machine was busy, so this build went without its mapping and proof")
    stages.note(memo="off")


def _take_the_tree(cfg: _OpConfig, name: str, stop: Optional[op_stop.OpStop] = None):
    """Stop a background phase B that compiles out of <workdir>/<name>, just before prepare rewrites
    the source there; if it will not stop, refuse rather than run two builds over one tree. A
    phased recompile whose own stop came during that wait writes nothing (``stop``). -> ``(refusal
    or None, the upgrade token of the parked build it stopped or None)``."""
    with stages.span("cancel"):          # bounded by KSCOPE_BUILD_CANCEL_WAIT_S (120 s)
        stopped, why, token = phased.stop_parked(name, cfg.workdir)
    run_preboot.release(token)           # its upgrade, and the Run a boot was carried for, never come
    if op_stop.asked(stop):
        return stopped_reply(stop, name), token
    if stopped:
        return None, token
    # the busy build may be an error-path phase B that parked nothing
    return (409, {"ok": False, "stage": "build_busy", "name": name,
                  "upgrade_pending": phased.read_pending(cfg.workdir, name) is not None,
                  "retry": True, "error": why}), None


def _proven_memo_hit(cfg: _OpConfig, prep: dict):
    """A memo entry this exact build can replay -> ``(art, frozen cubin, descriptor)``, or None.

    build_memo.json is not evidence by itself: the immutable version must carry this exact
    build.memo_key, or own a later build's key that made the same bytes (versions.memo_proven). A
    replay whose display cannot be compared to the posted text would publish a stale pane, so it
    builds instead.
    """
    with stages.span("memolookup"):
        # a deferred key (scan still running) is a proven miss
        hit = (buildmemo.lookup(buildmemo.kernel_dir(cfg.workdir, prep["name"]), prep["memo_key"])
               if prep["memo_ok"] and prep.get("memo_key") else None)
    if hit is None:
        return None
    with stages.span("memolookup"):
        # the kernel's own instance: its memo replays its own version, never another kernel's
        desc, art = versions.resolve_snapshot(cfg.data_dir, hit["version_id"],
                                              kernel=prep["name"])
    cubin = versions.resource_path(cfg.data_dir, desc, "cubin")
    block = (desc or {}).get("build")
    proven = (isinstance(block, dict) and versions.memo_proven(cfg.data_dir, desc, prep["memo_key"])
              and versions.focus_of(desc) is None)
    if not (proven and isinstance(art, dict) and art.get("compiled") and cubin and os.path.isfile(cubin)):
        buildmemo.forget(buildmemo.kernel_dir(cfg.workdir, prep["name"]), prep["memo_key"])
        return None
    blocked_why = inline_sass_build.replay_texts(prep, art)[2] if prep.get("inline_sass") else None
    if blocked_why is not None:
        prep["body_only_blocked_why"] = blocked_why
        return None
    # a build whose split was still being refined, with no refine running now: replaying it
    # would show the coarse split for ever, while one proof of the memory shows the finer one
    from .split_refine import replay_blocked
    if not _verified_here(cubin) or replay_blocked(cfg, prep["name"], art):
        return None
    return art, cubin, desc


def _verified_here(cubin: str) -> bool:
    """Whether the kernel's own verdict store reads the hit's cubin verified, as the nvcc run that made it recorded it
    (nvtools._record_compiled). A hit runs no nvcc, so where that record is missing (its build ran in an op that held
    more than one kernel, or the store lost it) every inline SASS apply on the kernel read its base as "not verified
    here" (an UNVERIFIED schedule). Then the build runs for real and nvcc records it. A hit's bytes
    are never recorded on the memo's word, since an entry is no proof that this machine's ptxas made them. Outside a
    kernel's own store (no sole owner, a request that keeps nothing) nothing would keep the record, so the hit stands,
    as it does for bytes that are not a cubin. Only a missing record declines, and only once a process for each store
    and cubin: a record that reads unverified for another reason, a full store, or a rebuild whose record did not land
    would decline every hit for good, and a rebuild cannot change those."""
    from rsi_core import serve_mode
    owner = serve_mode.local_memo_owner()
    if owner is None or owner[0] is None or serve_mode.keep_nothing():
        return True
    try:
        import kerneltools.sassedit as se
        from rsi_core.idwalk import Unusable
        with open(cubin, "rb") as f:
            data = f.read()
    except (ImportError, OSError):
        return True
    if not data.startswith(b"\x7fELF"):
        return True
    try:
        verdict = se.cubin_verdict(data)
    except Unusable:
        return True     # a record libidwalk cannot confirm: a rebuild cannot change that either
    if verdict.get("record") is not None or "store is full" in str(verdict.get("why") or ""):
        return True
    once = (owner[0], verdict.get("sha256"))
    if once in _DECLINED:
        return True
    if len(_DECLINED) >= 4096:
        _DECLINED.clear()
    _DECLINED.add(once)
    return False


#: (owner directory, cubin sha256) whose hit was declined once in this process: _verified_here declines each once
_DECLINED: set = set()


def _build(cfg: _OpConfig, body: dict, prep: dict, pipeline, lk, t0: float) -> Reply:
    """No replay: build by the mode the request asked for, falling back to the plain pipeline."""
    stop = op_stop.of(cfg)
    if prep.get("verify_mode") == "manual" and not body.get("phased"):
        # manual defers only phased proofs; a synchronous request demands the proof
        prep["verify_mode"] = "full"
    no_proof = prep.get("verify_mode") in NO_PROOF_MODES
    if no_proof and not body.get("phased"):
        # an agent times the code it wrote, so "off" skips the proof and the split, never
        # the verbatim compile: the source as written, nvcc's own compile with its statement-level
        # line map (verify._split_tree_verified verbatim); the fine map is a "full" feature. A
        # synchronous request gets one reply, with the saved version.
        phased.drop_name(prep["name"])
        return _build_plain(cfg, prep, pipeline, t0, stop=stop)
    if body.get("phased"):
        # A phased "off" build replies with its finished verbatim artifact before the save, which
        # its collect makes, so the page paints that much sooner (recompile_phased.start_phased).
        prep["early_run"] = (body.get("early_run") if isinstance(body.get("early_run"), dict) else None)
        # a hint: the function on screen, which phase A's view may hold alone (recompile_phased._parts_first)
        prep["fast_function"] = body.get("fast_function")
        # the sections of it the client shows: the view of it alone keeps only those (_publish)
        prep["fast_sections"] = artifact_slice.section_list(body.get("fast_sections"), "fast_sections")[0]
        # only an explicit false skips the PTX pass, so older clients keep it
        reply = start_phased(cfg, prep, pipeline, t0, want_ptx=body.get("need_ptx") is not False, lk=lk,
                             stop=stop)
    else:
        # The A-beside-B machinery replying once: a compile error costs phase A's time instead of
        # the split machinery's (1.05 s vs 0.26 s measured). None: unavailable, build plainly.
        reply = start_phased(cfg, prep, pipeline, t0, want_ptx=False, lk=lk, _synchronous=True)
    if reply is not None:
        return reply
    if op_stop.asked(stop):
        return stopped_reply(stop, prep["name"], prep)    # never the fallback build
    t0 = time.monotonic()      # the fast path produced nothing usable: re-time
    return _build_plain(cfg, prep, pipeline, t0, stop=stop)


def _build_plain(cfg: _OpConfig, prep: dict, pipeline, t0: float, *,
                 stop: Optional[op_stop.OpStop] = None) -> Reply:
    """The plain pipeline build, proven; a verify "off" or "quick" build (NO_PROOF_MODES) proves
    nothing, so the cubin is nvcc's compile of the posted file. ``stop`` (a phased recompile's) is
    the build's cancel and is committed before the persist."""
    mode = prep.get("verify_mode")
    skip = {"verify_identity": False, NO_PROOF_MODES[mode]: True} if mode in NO_PROOF_MODES else {}
    if stop is not None:
        # its compilers die by process group and the build raises at its next checkpoint
        skip["cancel"] = stop.is_set
    try:
        # one span: the pipeline's stages overlap, so per-stage spans would measure overlap
        with stages.span("build"):
            art = pipeline.build_artifact(prep["src_path"], **skip, **prep["build_kw"])
    except verify.BuildCancelled as e:
        if op_stop.asked(stop):
            return stopped_reply(stop, prep["name"], prep)
        return 200, _exc_payload("pipeline", e)
    except ValueError as e:
        # a named refusal (a source that is not UTF-8, say) keeps its code and file
        return 200, {"ok": False, "stage": "pipeline", "error": str(e), **refusal_fields(e)}
    except Exception as e:
        return 200, _exc_payload("pipeline", e)
    elapsed_ms = _ms(t0)
    art, err = artifact_or_error(art, elapsed_ms, cfg, prep)
    if err is not None:
        return err
    if stop is not None and not stop.commit():
        return stopped_reply(stop, prep["name"], prep)
    with stages.span(stages.PERSIST):
        return persist_artifact(cfg, prep, art, elapsed_ms)


def _replay_frozen_locked(cfg: _OpConfig, body: dict, desc: dict, art: dict) -> Tuple[int, dict]:
    """Put one frozen version back exactly, under the caller's build lock, as a memo hit would.

    For a rollback (serve/checkout_ops.py): it must not depend on the toolchain reproducing the
    bytes or the memo LRU still naming them. No compile ran, so no memo mapping is recorded.
    """
    code, payload = _replay_frozen(cfg, body, desc, art)
    _after_commit(cfg, body, payload)
    return code, payload


def _replay_frozen(cfg: _OpConfig, body: dict, desc: dict, art: dict) -> Tuple[int, dict]:
    name, err = _req_name(body)
    if err is not None:
        return err
    gate = _GateRecord()
    return _retire_stopped(cfg, name, gate, _replay_frozen_steps(cfg, body, desc, art, name, gate))


def _replay_frozen_steps(cfg: _OpConfig, body: dict, desc: dict, art: dict, name: str,
                         gate: _GateRecord) -> Tuple[int, dict]:
    def take_the_tree():
        stopped, why, gate.stopped = phased.stop_parked(name, cfg.workdir)
        run_preboot.release(gate.stopped)        # as _take_the_tree does
        gate.ran = True
        return None if stopped else (409, {
            "ok": False, "stage": "build_busy", "name": name, "retry": True,
            "error": why})
    prep, err = prepare_build(cfg, body, before_write=take_the_tree, frozen_replay=True)
    if err is not None:
        return err
    prep["unroll1"] = None              # no unroll view rewrite either
    prep["_frozen_replay"] = True       # serve/recompile_persist.py:_files_beside
    prep["_frozen_build"] = desc.get("build") or {}
    u = art.get("unroll1")
    if isinstance(u, dict) and u.get("enabled") and any(
            u.get(k, 1) for k in ("applied", "rewritten", "files_applied", "files_rewritten")):
        # that build compiled a forced-unroll rewrite of this text, which the saved state does
        # not keep, so the readers that compile the source again refuse until a build writes
        # one; a count it lacks counts as a rewrite
        prep["_source_refusal"] = ("it was put back from a saved build, which compiled a "
                                   "forced-unroll rewrite of it that the saved state does not keep")
    holder = prep.pop("deps_async", None)
    if holder is not None:
        with contextlib.suppress(Exception):      # joined only so no scan outlives the op
            holder.result()
    saved = prep["_frozen_build"]
    if isinstance(saved.get("beside"), dict) or saved.get("beside_unknown"):
        with contextlib.suppress(Exception):      # the saved build's record stands instead
            prep.pop("beside_scan").result()
    prep.pop("memo_material", None)
    prep.update(memo_key=None, memo_ok=False, memo_state="off",
                memo_skip_why="a frozen version put back as it was: no compile ran, so no memo key")
    cubin = versions.resource_path(cfg.data_dir, desc, "cubin")
    if not (cubin and os.path.isfile(cubin)):
        return 409, {"ok": False, "stage": "replay",
                     "error": f"the frozen cubin of {desc.get('id')} is missing"}
    try:
        with stages.span(stages.PERSIST):
            return persist_artifact(cfg, prep, art, 0, memo_cubin=cubin, memo_version=desc)
    except DeclineReplay as d:
        return 409, {"ok": False, "stage": "replay",
                     "error": f"the frozen build cannot be shown as it was: {d.why}"}
