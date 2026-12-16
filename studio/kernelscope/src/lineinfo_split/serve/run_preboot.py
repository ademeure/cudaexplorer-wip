"""Start a Run's GPU while its build compiles, when ``KSCOPE_RUN_PREBOOT=1`` (off by default).

A Run on a Modal GPU with no container up waits for one to be placed, restored and started after
its build: a cold B300 Run took a median of 8.4 s against 2.5 s warm on the shared app
(docs/plans/MODAL_COLD_START.md). ktime and the traces already ask for their GPU while they build
(ktime/preboot.py); this does the same for a Run, with the same boot and the same rules: the trusted
posture only, a named GPU type, a boundary whose cached capabilities offer ``gpu_warm_boot``, every
failure silent, and ``KTIME_GPU_PREBOOT=0`` still turns every boot off. The boot's thread runs in a copy
of the op's context (ktime/preboot.py _Boot), so each boot goes to KernelBox as the op's own calls do and
as the Run will: as the op's user, and under a private operation's call guard and form. Since a boot
can outlive its private operation, each send also needs a form an operation starting then could send
GPU work in (ktime/preboot.py _Boot._call_for_run, kbox_client.private_send_stopped). The copy would also
hold the op's deadline, but no build op sets one today. All of this is a Run's boot's alone (_Boot
for_run): ktime's and the traces' boots run as they did before Run boots existed.

When: the moment a compile begins for a build that a Run will follow (serve/recompile.py, after the
memo lookup and the wait for room). The request says a Run follows by arming one:

- ``run_follows`` (``{function, gpu_type?, stored_launch?}``): the page or an agent sends the Run after
  the reply, as the page does for a project build and for a source with ``__sass__`` blocks.
  ``stored_launch: false`` says the Run leaves the kernel's launch record out, so the boot does too.
- ``early_run`` on a phased recompile: the serve runs the build's first cubin itself. That Run starts
  as soon as the original compiles, so a boot hides at most that compile and then risks a second
  container (docs/COMPILE_LATENCY.md). It boots only when the early run will really start
  (:func:`_early_run_starts`) and the kernel's last build had a compile longer than ``COLD_START_S``
  (serve/compile_cost.py).

A bare build arms neither and boots nothing. A memo replay compiles nothing and boots nothing either:
its Run follows within about 0.2 s.

Which GPU: the Run's, resolved through the run op's own layers (:func:`run_gpu_type`). A boot of any
other pool is pure cost, so a Run whose GPU cannot be resolved here as the Run will resolve it, or
that runs on several GPUs, boots nothing. That includes a Run that names no function, a project's
too: the plan and the launch record are kept by function, and project_run refuses a Run without one.

Until when: the boot renews the pool's idle window while the build runs, and stops at the Run's
dispatch (the early run, serve/early_run.py) or at the build's reply, and after ``HOLD_S`` at most.
The container then stays up for the pool's window, long enough for the page's Run that follows a
reply. When the build's prepass finds ``__sass__`` blocks, the Run waits for the proof, the reload and
the inline patch, so such a phased build carries its boot past the reply until the Run dispatches
(:func:`answered`, :func:`dispatching`), until its token is spent without an upgrade (:func:`release`),
or until a new build of the kernel (:func:`superseded`) or its delete, HOLD_S at most. Nothing stops it at
the upgrade's reply: every step between such a release and the reply on the wire (the ``__ref__`` twin's
build, a project's stamp, the dispatcher's tail) was a window for the container to go before the Run
.

The Run need not run in the build's worker, and often does not: the page's Run after a project build is a
sassrun of the target's artifact, in the artifact's worker, while the build ran in the project target's.
So the Run's batch, just before it is sent, stamps its kernel, its pool, its KernelBox and the time in the
person's workdir (:func:`stamping_send`, :func:`dispatching`), and a Run's boot reads that stamp last before
each send and stops once a Run of its kernel on its pool at its KernelBox, or on a pool not known at the
dispatch, has dispatched since the boot began (:func:`_dispatched_since`, ktime/preboot.py _Boot._may_send).
It costs the Run one small file write right before its request is written. Before each send the boot
resolves its pinned boundary's KernelBox URL (rsi_core.mcp.resolve_boundary, as each of its sends does).
Then, for that KernelBox and each one an earlier check resolved (usually the same one), it opens the
workdir and its stamps' folder and reads up to two stamps, its pool's and that of a Run that named no pool
(:func:`_dispatched_since`). A Run refused or stopped before its stamp, for example by its preparation
(serve/run/execute.py:_ready_to_send), a gate or the private mode fact, stamps nothing, so the boot renews to
its hold beside it. What stops a Run's call before its stamp, and what can leave a stamp with no Run sent,
is as rsi_core.mcp.call's docstring says. A Run that KernelBox's rate limit refuses stamped as its first
attempt went, and its retry goes up to 60 s later, so it can start cold. Each check reads the stamps of
the KernelBox the boot's next send goes to and of every one an earlier check resolved, so a boundary that
comes to name another KernelBox takes the boot and its Run there alike, a Run that stamped just before such
a move still stops the boot, and another spelling of the same KernelBox's URL, such as one with a slash at
its end, names the same stamps (:func:`_kernelbox`).

What it costs (docs/COMPILE_LATENCY.md, "The GPU boot beside a Run's build"): a build of d seconds
that fails, or whose Run never comes, bills the container from its restore to the end of its stop,
about d + 12.5 s on B300 (17 s at least, 0.033 USD) and about 20 s or 0.0044 USD on L4 for a short
build. A carried boot whose Run never comes, or is refused or stopped before its stamp, renews to its hold:
about 72.5 s and 0.14 USD on B300 at most. A Run whose build is shorter than the cold start may also make
Modal start a second container, which is not measured. That is why it is off until the owner, who pays,
turns it on."""
from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import stat
import threading
import time
import urllib.parse
from typing import NamedTuple, Optional

from rsi_core import forksafe, io as _rio, mcp as _mcp

from ..ktime import preboot
from ..names import _NAME_RE, _sanitize_name
from . import compile_cost, early_run
from .op_schema_keys import NO_PROOF_MODES

ENV = "KSCOPE_RUN_PREBOOT"           # read by its literal name below (the env registry)
# A Run's cold start is about 6 s on B300, so a boot renewed past a minute of build saves no more
# than that while it bills the whole minute; no page build went past 53 s in six days of the live
# serve's call log.
HOLD_S = 60.0
# A cold B300 Run's wait for its container (8.4 s cold against 2.5 s warm, docs/plans/MODAL_COLD_START.md).
# L4's is longer, so an early run's boot that clears this bar clears L4's too.
COLD_START_S = 5.9


class _Carry(NamedTuple):
    """The boot a phased build of a __sass__ source carries to its Run: the kernel's name, the workdir it was
    built in, and the boot."""
    name: str
    workdir: Optional[str]
    boot: object


# upgrade token -> _Carry
_CARRIED: dict = {}
_CARRIED_LOCK = forksafe.fresh(threading.Lock())    # free again in a forked child


def enabled() -> bool:
    """``KSCOPE_RUN_PREBOOT=1``, as the serve's other switches read theirs; any other value is off."""
    return os.environ.get("KSCOPE_RUN_PREBOOT", "").strip() == "1"


def armed_run(body: dict):
    """``(kind, run)`` of the Run this build's request arms: ``("early", bag)`` for its ``early_run``
    (which acts only on a phased build), else ``("follows", run)`` for its ``run_follows``, else
    ``(None, None)`` for a bare build."""
    early = body.get("early_run")
    if isinstance(early, dict) and body.get("phased"):
        return "early", early
    follows = body.get("run_follows")
    return ("follows", follows) if isinstance(follows, dict) else (None, None)


def _early_run_starts(cfg, prep: dict, bag: dict) -> bool:
    """Whether the build will start this early run, and early enough to be worth a boot. verify "off"
    builds plainly (recompile._build) and a manual build attaches no early run (recompile_phased),
    and early_run.eligible says the rest. Its Run starts once the original compiles, so the boot
    hides that compile alone: worth it only when the kernel's last build had a compile longer than
    the cold start. No record means no boot, and only a serve that a front tells a box level writes
    one (compile_cost.note), so elsewhere an early run never boots."""
    if prep.get("verify_mode") in ("off", "quick", "manual"):
        return False
    if early_run.eligible(dict(prep, early_run=bag))[0] is None:
        return False
    last = compile_cost.last_s(cfg.workdir, prep["name"])
    return last is not None and last > COLD_START_S


def _several_gpus(launch: dict) -> bool:
    """A Run on several GPUs uses another pool than the one-GPU pool a boot starts."""
    return bool(launch.get("multi_gpu")) or launch.get("gpu_count") not in (None, 1)


def _record_layers(cfg, name: str, run: dict):
    """``(gpu_type, launch)`` of a kernel's Run as /api/sassrun resolves it (run/resolve.py: the request,
    then the plan, then the kernel's launch record), from the Run's whole request, without evaluating a
    plan; ``(None, None)`` when that cannot be told here: no function to look the layers up by, a refusal,
    or a plan still to be evaluated."""
    fn = run.get("function")
    if not isinstance(fn, str) or not fn:
        return None, None
    from .run.resolve import resolve_launch
    # a phase-A Run reads its build's pending marker, which this build has not written yet: _build_plans
    body = {k: v for k, v in run.items() if k not in ("name", "phase_a", "dry_run")}
    res, refusal = resolve_launch(cfg, name, body, verb="run", use_stored=run.get("stored_launch") is not False,
                                  evaluate_plan=False)
    if refusal is not None or res is None or res.plan_pending:
        return None, None
    return res.body.get("gpu_type"), dict(res.body, allowed_arches=(res.plan or {}).get("allowed_arches"))


def _runs_after_commit(body: dict, prep: dict) -> bool:
    """Whether the Run this build arms launches the build's commit rather than phase A's cubin: a
    ``run_follows`` of a synchronous build, of a verify "off" build, which builds plainly (recompile._build),
    or of a phased build whose prepass found ``__sass__`` blocks (:func:`_sass_blocks`), whose Run the page
    sends after the upgrade and the inline patch. An early run, and the page's Run after a phased build with
    no such block, run phase A's cubin before the commit: each is a phase-A Run."""
    kind, _run = armed_run(body)
    if kind != "follows":
        return False
    return not body.get("phased") or prep.get("verify_mode") in NO_PROOF_MODES or _sass_blocks(prep)


def _build_plans(cfg, name: str, prep: dict, run: dict, *, after_commit: bool):
    """Inside, the plan readers of ``name`` read this build's own ``#plan`` blocks, not the ones its last
    build left (plan_infile_layer.pending_layers, as a phase-A Run reads its build's), because the Run
    after the build launches what it compiles: a block it adds, edits or removes counts. A new or edited
    block has no evaluation yet, which leaves the plan pending, so nothing boots. A build that read no
    blocks, or a reference twin, whose blocks are never its plans, changes none
    (recompile_persist._swap_infile_plans).

    They read the blocks as the armed Run will. A kernel has no plans folder until a plan write, or the
    commit of a build with a block, makes one (plan_infile_layer.swap_sidecar), and the plan lookup reads a
    missing folder as no plan. A Run after the build's commit (``after_commit``, :func:`_runs_after_commit`)
    comes once that commit has made the folder, so it reads a kernel's first block, and the boot reads the
    blocks so too (``as_committed``): that block has no evaluation yet, so nothing boots. For a phase-A
    Run, which runs before the commit, the boot reads the build's blocks only where the folder already is
    (plan_names._plan_dir_for), so a kernel's first block reads as no plan. The page's Run after a phased
    build with no ``__sass__`` blocks reads them the same way, since it resolves after phase A has left its
    pending marker (run/resolve._pending_blocks). An early run does not: it starts when the original cubin
    compiles, before that marker exists, so it reads the last committed blocks. Where the kernel already
    has a plans folder and the build removes or edits a block, its boot can go to another pool than the
    early run and bill for it (which must be closed before KSCOPE_RUN_PREBOOT is switched on).

    The blocks are found by the kernel symbols of the last build, which are all there is before this one
    compiles, and by the function the Run names: a C++ kernel whose signature this build changes has a new
    mangled symbol, which the last build's symbols lack."""
    from .plan_names import plan_owner
    if "infile_plans" not in prep or plan_owner(cfg, name) != name:
        return contextlib.nullcontext()
    from . import plan_infile_layer
    from .run.kernel_source import artifact_function_names
    symbols = list(artifact_function_names(cfg, name) or [])
    fn = run.get("function")
    if isinstance(fn, str) and fn and fn not in symbols:
        symbols.append(fn)
    return plan_infile_layer.pending_layers(os.path.join(cfg.workdir, name, "plans"), prep["infile_plans"],
                                            symbols, as_committed=after_commit)


def run_gpu_type(cfg, body: dict, prep: dict, run: dict) -> Optional[str]:
    """The GPU the armed ``run`` goes to, through the run op's own layers, or None to boot nothing.

    A project build's Run is project_run's (project2.follows_run_layers: the request, the target's plan,
    the project), any other build's is /api/sassrun's (the request, the plan, the launch record), each
    with the plans of the build's own ``#plan`` blocks (:func:`_build_plans`). A launch the Run will
    refuse for its geometry (run/prepare.py launch_geometry: a dimension, the thread or grid caps, the
    shared memory cap) or for its plan's ``allowed_arches`` boots nothing. With no layer naming a GPU, the
    Run goes where run/gpu.py sends the cubin this build makes: the serve's default GPU when its arch loads
    it, else the cached catalog's fit (gpu_for_built_arch)."""
    project = body.get("_project")
    with _build_plans(cfg, prep["name"], prep, run, after_commit=_runs_after_commit(body, prep)):
        if isinstance(project, dict):
            from .project2 import follows_run_layers
            gpu_type, wire = follows_run_layers(cfg, project.get("project"), project.get("target"), prep["name"],
                                                run)
            # the plan alone says which GPUs it is locked to, never the request
            launch = None if wire is None else dict(wire, **{**run, "allowed_arches": wire.get("allowed_arches")})
        else:
            gpu_type, launch = _record_layers(cfg, prep["name"], run)
    if launch is None or _several_gpus(launch):
        return None
    from .run.prepare import launch_geometry
    if launch_geometry(launch)[1] is not None:
        return None
    from .run.gpu import gpu_arch_lock_refusal, gpu_for_built_arch
    if gpu_type is None:
        gpu_type = gpu_for_built_arch(cfg.gpu_type, prep.get("arch"), getattr(cfg, "arch", None))
    elif isinstance(gpu_type, str) and gpu_type.strip() and len(gpu_type) <= 64:
        gpu_type = gpu_type.strip()
    else:
        return None
    return None if gpu_arch_lock_refusal(gpu_type, launch.get("allowed_arches")) else gpu_type


def begin(cfg, body: dict, prep: dict):
    """Boot the GPU of the Run this build arms, as its compile begins -> the boot, which the
    caller stops when the Run dispatches or the build answers, or None: the setting is off, no Run
    is armed, or a boot does not apply."""
    if not enabled():
        return None
    kind, run = armed_run(body)
    if run is None:
        return None
    try:
        if kind == "early" and not _early_run_starts(cfg, prep, run):
            return None
        gpu_type = run_gpu_type(cfg, body, prep, run)
    except Exception:                                # noqa: BLE001 - only an optimization
        return None
    if gpu_type is None:
        return None
    workdir, name = getattr(cfg, "workdir", None), prep["name"]
    # where the boot goes, read once: the boot pins this boundary by name. A second read could find another
    # boundary selected by then, and the boot would go to one KernelBox while it listened for Runs at another
    #.
    pinned = preboot.pinned_boundary()
    began_ns = time.monotonic_ns()
    resolved: dict = {}         # each KernelBox a check resolved the boot's next send to, by its one spelling

    def stop_when() -> bool:
        # read last before each send (ktime/preboot.py _Boot._may_send): whether a Run of the kernel has
        # dispatched to the KernelBox this send goes to, as the boundary resolves now, or to one an earlier check
        # resolved. A boundary whose configuration came to name another KernelBox sends the boot's renewals and
        # the Run there alike, so a Run there stops the boot. So does a Run that
        # stamped where an earlier check resolved, as one just before the move did: the Run the boot is for has
        # gone, and renewals at the new KernelBox would be for nothing. A Run at a
        # KernelBox no check resolved does not stop it. Two spellings of one KernelBox are read once
        # (:func:`_kernelbox`), and a URL that does not parse names no stamp, so it is not kept.
        url = _boundary_url(pinned)
        with contextlib.suppress(ValueError):
            resolved.setdefault(_kernelbox(url), url)
        return any(_dispatched_since(workdir, name, gpu_type, where, began_ns) for where in resolved.values())
    return preboot.begin(gpu_type, hold_s=HOLD_S, pinned=pinned, stop_when=stop_when)


def _boundary_url(pinned: str) -> Optional[str]:
    """The KernelBox URL calls under boundary ``pinned`` go to (rsi_core.mcp.resolve_boundary, as
    kbox_client.call_throttled reads it for each send), or None when none resolves."""
    try:
        with _mcp.using(pinned):
            return _mcp.resolve_boundary()[0]
    except Exception:                                # noqa: BLE001 - only an optimization
        return None


def _sass_blocks(prep: dict) -> bool:
    """Whether the build's inline-SASS prepass found blocks (the phase-A reply's ``inline_sass_blocks``,
    which the page reads): the page then sends the Run after the upgrade and the inline patch, and
    otherwise as it takes in phase A's reply. A ``__sass__`` the prepass did not count, such as one in a
    comment, is no block."""
    blocks = (prep.get("inline_sass") or {}).get("blocks")
    return isinstance(blocks, int) and not isinstance(blocks, bool) and blocks > 0


def answered(cfg, boot, body: dict, prep: dict, reply) -> None:
    """The build answered ``reply`` (None: it raised), so its boot stops, unless its Run comes only after
    the upgrade the reply names: a phased build whose prepass found inline-SASS blocks
    (:func:`_sass_blocks`), whose page Run waits for the proof, the reload and the inline patch. That boot
    renews on until a Run of the kernel on its pool at its KernelBox dispatches (:func:`dispatching`),
    HOLD_S at most, or until its token is spent without a commit (:func:`release`): an upgrade that refuses
    it for good (recompile_phased._upgrade_lost), an upgrade whose collect found the build and then
    committed nothing (a pipeline error, a cancel, a phase-B compile failure, a wait given up or a failed
    save; recompile_phased._upgrade_taken), a new build that takes the tree,
    project2_store.cancel_parked_build or recompile_phased.retire_upgrade. A new build of the kernel stops
    it too, its upgrade collected or not (:func:`superseded`, from phased.stop_name), and so does a delete,
    which stops the kernel's lane workers with their boots (kernel_delete._stop_workers; :func:`superseded`
    holds the exceptions). The cap and the reaper stop it as they close a parked build
    (phased._close_parked). The upgrade's own commit does not: that is when the Run is closest.

    A manual-verify build carries its boot too. The page still arms its Run and sends the inline patch right
    after phase A, and the patch is a gated op whose prelude collects the build and runs the whole proof
    (dispatch._auto_verify_manual, phased.AUTO_VERIFY_OPS), so the Run follows that
    collect."""
    if boot is None:
        return
    try:
        payload = reply[1] if reply is not None and reply[0] == 200 else None
        token = payload.get("upgrade_token") if isinstance(payload, dict) and payload.get("ok") else None
        if isinstance(token, str) and token and payload.get("upgrade_pending") and body.get("phased") \
                and isinstance(body.get("run_follows"), dict) and _sass_blocks(prep):
            with _CARRIED_LOCK:
                for t in [t for t, c in _CARRIED.items() if c.boot.done.is_set()]:
                    del _CARRIED[t]                  # ended at its hold: its Run never came
                _CARRIED[token] = _Carry(prep["name"], getattr(cfg, "workdir", None), boot)
            return
    except Exception:                                # noqa: BLE001 - only an optimization
        pass
    boot.stop()


def release(token) -> None:
    """``token`` is spent without an upgrade, so no Run follows its build: the boot it carried stops."""
    with _CARRIED_LOCK:
        carried = _CARRIED.pop(token, None) if isinstance(token, str) else None
    if carried is not None:
        carried.boot.stop()


def superseded(name, workdir) -> None:
    """A new build of kernel ``name`` in ``workdir`` takes its tree (phased.stop_name), or the kernel is
    deleted there (kernel_delete._before): a Run after that runs the new build, or nothing, so every boot
    this process carries for that kernel stops, whatever its pool. That includes a boot whose upgrade
    already committed, which has no parked token left for :func:`release` to find.
    A kernel of the same name in another workdir keeps its boots; ``workdir`` None, a caller
    that cannot say which, stops them all. A commit, the upgrade's own included, is no reason.
    With the switch off it returns at once and takes no lock, and it never raises: a boot
    only saves time.

    A delete calls this in the serve's own process, which carries boots only when it runs builds itself (a
    serve with no lane workers). Otherwise the carries live in the kernel's lane workers, and the delete
    stops those workers, boot threads and all (kernel_delete._stop_workers). It leaves alone a project build
    with no target, which runs on the lane project:<id>, so that build's boot renews to its hold, HOLD_S
    (60 s) at most."""
    if not enabled():
        return
    try:
        with _CARRIED_LOCK:
            ends = [t for t, c in _CARRIED.items() if c.name == name and _same_workdir(c.workdir, workdir)]
            boots = [_CARRIED.pop(t).boot for t in ends]
        for boot in boots:
            boot.stop()
    except Exception:                                # noqa: BLE001 - only an optimization
        logging.getLogger("kscope.run_preboot").exception("could not stop the boot carried for %r", name)


def _same_workdir(carried: Optional[str], asked: Optional[str]) -> bool:
    """Whether a carry built in ``carried`` is one of workdir ``asked`` (None: any)."""
    if asked is None:
        return True
    return carried is not None and os.path.realpath(carried) == os.path.realpath(asked)


# Where a Run's dispatch says so: one small JSON file per kernel, pool and KernelBox, in the serve's own
# folder of the person's workdir (beside .tool-scratch and .climb), which every worker of the serve shares.
# Not in the kernel's own directory, which is also its source's, where a new file name costs the kernel's
# next build a fresh parse (clang_setup._SCRATCH_RE).
_STAMPS = ".run-dispatch"
# the id of this machine's boot: a time on CLOCK_MONOTONIC, which every process of the machine shares and
# which starts again at each boot, means something only beside it
_BOOT_ID = "/proc/sys/kernel/random/boot_id"
_boot_id_read: list = []                             # [id] once a read succeeds; empty until then
_BOOT_ID_LOCK = forksafe.fresh(threading.Lock())


def _boot_id() -> Optional[str]:
    """This machine's boot id (the kernel's random boot_id), or None while it cannot be read: then no stamp is
    written or believed, and a boot renews to its hold as it did before stamps. Only a read that succeeds is
    kept, so a failure that passes, such as running out of file descriptors (EMFILE), costs the stamps of that
    moment alone, not every Run of the process."""
    if _boot_id_read:
        return _boot_id_read[0]
    with _BOOT_ID_LOCK:                              # one read at a time, so two threads keep one id
        if not _boot_id_read:
            try:
                with open(_BOOT_ID, encoding="ascii") as f:
                    got = f.read(64).strip()
            except (OSError, ValueError):
                return None
            if not got:
                return None
            _boot_id_read.append(got)
        return _boot_id_read[0]


_DEFAULT_PORTS = {"http": "80", "https": "443"}


def _kernelbox(url: Optional[str]) -> Optional[str]:
    """The KernelBox URL ``url`` in one spelling, the one the stamps' digest is taken of (:func:`_where`), so a
    Run's stamp and a boot's read of it agree however each configuration spells the URL: the scheme and host
    in lower case, no default port (``:443`` for https, ``:80`` for http), no slash at the end of the path and
    no fragment. ``/mcp`` and ``/mcp/`` reach the same KernelBox, and the same container.
    A user name and password stay as spelled, because they are case-sensitive
    and a gateway may route each to another KernelBox, and so do another port, a query and the path. A host
    spelled in Unicode and in IDNA, or an IPv6 address written out and compressed, still name two stamps:
    such spellings are rare, and a boot that misses its Run's stamp only renews to its hold. None stays
    None."""
    if url is None:
        return None
    parts = urllib.parse.urlsplit(str(url).strip())
    scheme = parts.scheme.lower()
    userinfo, at, hostport = parts.netloc.rpartition("@")
    host, colon, port = hostport.rpartition(":")
    if not colon or not (port.isdigit() or port == ""):   # no port, or the colons of an IPv6 address
        host, port = hostport, ""
    if port == _DEFAULT_PORTS.get(scheme):
        port = ""
    netloc = userinfo + at + host.lower() + (":" + port if port else "")
    return urllib.parse.urlunsplit((scheme, netloc, parts.path.rstrip("/"), parts.query, ""))


def _where(url: Optional[str]) -> str:
    """The KernelBox ``url`` as the stamp keeps it: a digest of its one spelling (:func:`_kernelbox`), so no URL
    is written to the workdir."""
    return hashlib.sha256(str(_kernelbox(url)).encode("utf-8", "replace")).hexdigest()


def _stamp_name(name: str, gpu_type: Optional[str], url: Optional[str]) -> str:
    """The stamp of a Run of kernel ``name`` on ``gpu_type``'s pool at the KernelBox ``url``: the kernel, the
    pool's label as a file name (empty for a Run whose dispatch named no GPU) and the start of the URL's
    digest. A sanitized name never holds ``@``, so the parts cannot run into each other. Two labels that differ
    only in characters other than letters, digits, ``-`` and ``_`` share a file, and the label inside it tells
    them apart."""
    pool = "" if gpu_type is None else _NAME_RE.sub("_", str(gpu_type).strip().lower())
    return f"{_sanitize_name(name)}@{pool}@{_where(url)[:16]}.json"


def _stamp_folder(workdir: str, create: bool) -> int:
    """An open descriptor of the stamps' folder in ``workdir``, made first when ``create``. The folder is opened
    once, as a folder and never through a link (O_DIRECTORY, O_NOFOLLOW, relative to the workdir), and each
    stamp is written and read through that descriptor, so a folder swapped for a link after this open is
    never followed out of the workdir. OSError when it is missing, a link or no folder."""
    top = os.open(workdir, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        if create:
            try:
                os.mkdir(_STAMPS, dir_fd=top)
            except FileExistsError:
                pass
        return os.open(_STAMPS, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=top)
    finally:
        os.close(top)


def stamping_send(cfg, name, gpu_type):
    """The block in which a Run of kernel ``name`` on ``gpu_type``'s pool sends its batch
    (serve/run/execute.py:_execute_prepared_launch). The first run in it to reach its send stamps its
    dispatch (:func:`dispatching`) with the KernelBox it goes to, after the checks before it, among them the
    KernelBox's capabilities and the private mode fact (kbox_client.call_throttled), rsi_core.mcp.call's own,
    such as the request's size, the down memo, the billed-boundary check, the private call observer and the
    operation budget, and the transport's own before the hook, for example its deadline, and over the relay
    its floor. It stamps as mcp.call's ``before_send`` (kbox_client._hearing_run_send), which the transport
    runs right before it writes the request, once it holds what it writes through: a kept session's lock, a
    one-shot call's initialized session, or the relay's call lock, before it takes the relay's write lock. A
    Run that never reaches its send, or that call_throttled's checks refuse, stamps nothing. What stops its
    call before the stamp, and what can still follow the stamp and leave it with no Run sent, is as
    rsi_core.mcp.call's docstring says. A Run that KernelBox's rate limit refuses has stamped already, and
    call_throttled sends it again up to 60 s later, so it can start cold. A context copied in the block, such
    as a helper thread's, stamps nothing once the block has ended. With the switch off the block does
    nothing."""
    if not enabled():
        return contextlib.nullcontext()
    from .. import kbox_client
    workdir = getattr(cfg, "workdir", None)
    return kbox_client._hearing_run_send(lambda url: dispatching(workdir, name, gpu_type, url))


def dispatching(workdir, name, gpu_type, url) -> None:
    """A Run of kernel ``name`` on ``gpu_type``'s pool at the KernelBox ``url`` dispatches now, so it stamps that
    with the time on this machine's monotonic clock, for every boot begun for a Run of the kernel
    (:func:`begin`), carried or not, in whatever worker of the serve it renews: each reads the stamp last before
    its next send, and stops (:func:`_dispatched_since`). From here the Run's own batch keeps the container,
    and a renewal beside it would only wait for a second one. ``gpu_type`` None (the boundary picks its default
    GPU) may be any pool. Each pool and KernelBox has a stamp of its own, so Runs of one kernel on two pools
    stop both pools' boots.

    The write is one small atomic write in the workdir, synchronous on purpose, right before the Run's request
    goes, so a stalled filesystem holds the Run's send until the write ends. mcp.call runs it only before the
    call's deadline and reads the deadline again after it, and does not send past it, so a write that itself
    outlasts the deadline leaves a stamp with no request: the boot stops early, and the kernel's next Run may
    start cold. The Run read the same workdir to prepare its batch and writes its
    result there once the batch returns, so such a workdir stalls the Run anyway. A writer thread that did not
    hold the send could land a stamp late, over a newer one or after its kernel's delete.
    With the switch off it writes nothing, and a failure is logged, never raised into the Run: a
    boot only saves time."""
    if not enabled() or not workdir:
        return
    try:
        boot_id = _boot_id()
        if boot_id is None:
            return
        stamp = {"boot_id": boot_id, "at_ns": time.monotonic_ns(), "gpu_type": gpu_type, "where": _where(url)}
        folder = _stamp_folder(workdir, create=True)
        try:
            _rio.atomic_write_json(_stamp_name(name, gpu_type, url), stamp, fsync=False, dir_fd=folder)
        finally:
            os.close(folder)
    except Exception:                                # noqa: BLE001 - only an optimization
        logging.getLogger("kscope.run_preboot").exception("could not stamp the dispatch of %r's Run", name)


def _dispatched_since(workdir: str, name: str, gpu_type: str, url: Optional[str], since_ns: int) -> bool:
    """Whether a Run of kernel ``name`` on ``gpu_type``'s pool at the KernelBox ``url``, or one there whose
    dispatch named no pool, dispatched after ``since_ns`` (time.monotonic_ns) in this boot of the machine, by
    its stamp (:func:`dispatching`). A stamp of another boot, an earlier one, or one that is missing, unreadable
    or no regular file says no Run. A stamp with a time ahead of the boot's could only be written by someone
    who can write the person's own workdir, which is outside what this guards against. Never raises."""
    boot_id = _boot_id()
    if not workdir or boot_id is None:
        return False
    try:
        stamps = [(_stamp_name(name, pool, url), _where(url)) for pool in (gpu_type, None)]
        folder = _stamp_folder(workdir, create=False)
    except Exception:                                # noqa: BLE001 - no folder, or a URL that does not parse
        return False
    try:
        return any(_stamp_says(folder, file, boot_id, gpu_type, where, since_ns) for file, where in stamps)
    finally:
        os.close(folder)


def _stamp_says(folder: int, file: str, boot_id: str, gpu_type: str, where: str, since_ns: int) -> bool:
    """Whether the stamp ``file`` in the open ``folder`` tells of a Run that stops a boot of ``gpu_type``'s
    pool at the KernelBox ``where`` begun at ``since_ns``. Never raises."""
    try:
        fd = os.open(file, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, dir_fd=folder)
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                return False
            stamp = json.loads(os.read(fd, 4096))
        finally:
            os.close(fd)
        at, pool = stamp["at_ns"], stamp.get("gpu_type")
        return stamp.get("boot_id") == boot_id and stamp.get("where") == where \
            and isinstance(at, int) and not isinstance(at, bool) and at > since_ns \
            and (pool is None or _same_pool(pool, gpu_type))
    except Exception:                                # noqa: BLE001 - only an optimization
        return False


def forget_stamps(workdir, name) -> None:
    """Kernel ``name`` is deleted (kernel_delete._delete, once the kernel is gone: a delete that refuses keeps
    them, since its kernel and its Runs' boots go on), so its dispatch stamps go: each file in the stamps'
    folder whose name starts with the kernel's sanitized name and ``@``, removed by that exact name, never by
    a pattern. A sanitized name holds no ``@``, so no other kernel's stamp matches. With the switch off it
    returns at once, and stamps written while it was on stay, unread. Never raises."""
    if not enabled() or not workdir:
        return
    try:
        folder = _stamp_folder(workdir, create=False)
    except Exception:                                # noqa: BLE001 - no folder: nothing was stamped
        return
    try:
        prefix = _sanitize_name(name) + "@"
        for file in os.listdir(folder):
            if file.startswith(prefix) and file.endswith(".json"):
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(file, dir_fd=folder)
    except Exception:                                # noqa: BLE001 - only an optimization
        logging.getLogger("kscope.run_preboot").exception("could not remove the dispatch stamps of %r", name)
    finally:
        os.close(folder)


def _same_pool(a, b) -> bool:
    """Whether two GPU labels name one pool, whatever their case or the spaces at their ends."""
    return str(a).strip().lower() == str(b).strip().lower()
