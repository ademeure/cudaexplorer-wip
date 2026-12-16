"""Two-phase recompile: the instant phase-A artifact and the phase-B upgrade.

Phase A (one nvcc + nvdisasm) puts real SASS on screen at once; phase B splits,
compiles and proves the split identical. Phase B is never skipped, and phase A
says so (``verified: False``, ``equivalence: null``, ``parts: []``).

Phase A is never the artifact: it goes to ``<name>.fast.json``, which no catalog
lists, because the transactional recompile keys the patch stack to the verified
artifact. While an upgrade is outstanding, ops that consume the artifact are
refused via a file marker (``<workdir>/<name>/.upgrade_pending.json``), so a
recycled worker fails closed. Live ``PhasedBuild`` objects are process-local
(``_LIVE``); losing one costs an ``upgrade_lost`` reply and a synchronous rebuild.

Phase B starts on a thread before phase A and waits for phase A's cubin as its
original side, so /api/recompile_upgrade only collects (time to verified is about
max(A, B)). One build per name: :func:`stop_name` cancels and joins first, and
:data:`_RUNNING` keeps a running job findable after its parked entry is evicted.
The early run (serve/early_run.py) parks under a preset ``entry["token"]``.
"""
from __future__ import annotations

import contextlib
import json
import os
import secrets
import threading
import time
from typing import Dict, List, Optional, Tuple

from rsi_core import forksafe
from rsi_core.io import atomic_write_bytes, atomic_write_json, locked

from .validate import _artifact_dir, _req_name, _sanitize_name, refuse

_PENDING_BASENAME = ".upgrade_pending.json"
_PENDING_SCHEMA = "lineinfo-split/upgrade-pending@1"

# Written without fsync (recompile.py): a display view a rebuild re-derives.
FAST_SUFFIX = ".fast.json"

STAGE_PHASE_A = "phase_a"
PHASE_UNSPLIT = "unsplit"

# The fields of a reply that retired a parked build's upgrade, which can never land now
# (recompile_phased.retire_upgrade), and what a cancelled run's reply, which replaces that reply,
# says of it (lanes.keep_retired).
RETIRE_FIELDS = ("upgrade_pending", "upgrade_dropped", "unresolved_actions")
RETIRED_ON_CANCEL = (". A parked build's background verify can no longer land, so it was dropped "
                     "with its view, and the operations that waited on that verify answer about the "
                     "kernel's last verified build, if it has one")


def fast_artifact_file(name: str) -> str:
    return f"{name}{FAST_SUFFIX}"


def pending_path(workdir: str, name: str) -> str:
    return os.path.join(workdir, name, _PENDING_BASENAME)


def read_pending(workdir: str, name: str) -> Optional[dict]:
    """The pending-upgrade record for ``name``, or None. A corrupt marker still
    counts as pending: its existence is the signal."""
    p = pending_path(workdir, name)
    try:
        with open(p) as f:
            rec = json.load(f)
        return rec if isinstance(rec, dict) else {"name": name}
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        return {"name": name, "unreadable": True}


def write_pending(workdir: str, name: str, rec: dict) -> None:
    """Record that ``name``'s phase-B upgrade is outstanding (atomic).

    Through :func:`_artifact_dir`: a planted symlink would put the marker where
    the gate does not look. Raising is safe, ``start_phased`` then builds
    synchronously."""
    d, err = _artifact_dir(workdir, name)
    if err is not None:
        raise OSError(f"cannot record the pending upgrade for {name!r}: {err}")
    out = dict(rec)
    out.setdefault("schema", _PENDING_SCHEMA)
    out.setdefault("name", name)
    out.setdefault("started", time.time())
    # no fsync: written by every phased build
    atomic_write_json(pending_path(workdir, name), out, fsync=False)


def clear_pending(workdir: str, name: str) -> None:
    """Drop the marker: the verified artifact landed, or a synchronous
    recompile superseded the name."""
    try:
        os.unlink(pending_path(workdir, name))
    except OSError:
        pass


# The supersede hint. A newer edit of a name makes every build still running
# for it worthless, so admission stamps this file the instant the newer request
# is read, and the running build's cancel checkpoints poll it. A performance
# hint, never correctness. Never cleared: readers compare with the value they
# saw at build start.

def supersede_enabled() -> bool:
    return os.environ.get("KSCOPE_SUPERSEDE", "1").strip().lower() \
        not in ("0", "false", "no", "off")


#: the label a phase B's family hold carries (items.heads.carried), which a delete reads to tell
#: a phase B it may ask to stop from any other holder (kernel_delete.family_locked)
PHASE_B_HOLD = "phase B"


def supersede_path(workdir: str, name: str) -> str:
    return os.path.join(workdir, _sanitize_name(name) + ".supersede")


@contextlib.contextmanager
def supersede_locked(workdir: str, name: str):
    """The short lock of ``name``'s supersede stamp, in any process: the stamp moves under it, and
    phase B reads it and writes its view under it (recompile_phased._write_view_current), so a
    view written after a newer edit's stamp is never an older build's. Its file is
    ``W/.<name>.supersede.lock``, beside the stamp and never removed, as no lock file is (a waiter
    would lock a file nobody else opens); a work dir that is gone is never made again for it. Best
    effort, as the stamp is: where it cannot be taken, the block runs bare. It is never the
    kernel's build lock, which the upgrade that collects a build holds."""
    with contextlib.ExitStack() as held:
        with contextlib.suppress(OSError):
            held.enter_context(locked(os.path.join(workdir, "." + _sanitize_name(name)
                                                   + ".supersede"), mkdir=False))
        yield


def mark_supersede(workdir: str, name: str) -> None:
    """Stamp ``name`` as having a newer edit admitted (atomic, best effort), under its
    :func:`supersede_locked`. Wall-clock ns: a clock step degrades to an extra build, never a
    wrong artifact. The shared writer's random temp name keeps two handler threads off each
    other's temp file."""
    with supersede_locked(workdir, name):
        _mark_supersede(workdir, name)


def _mark_supersede(workdir: str, name: str) -> None:
    # no fsync: a hint stamped on every admitted edit
    with contextlib.suppress(OSError):
        atomic_write_bytes(supersede_path(workdir, name), str(time.time_ns()).encode(),
                           create_mode=0o600, fsync=False)


def stampable_name(body, data_dir: Optional[str] = None) -> Optional[str]:
    """The artifact name a recompile body would build, or None. Exactly
    ``_req_name``'s judgment: a refused name could sanitize into a real
    artifact's stamp and cancel a valid build."""
    if not isinstance(body, dict):
        return None
    try:
        nm, err = _req_name(body)
        if err is None:
            from .recompile_prepare import reserved_refusal
            if reserved_refusal(nm, data_dir) is not None:   # refused by the build: never stamped
                return None
    except Exception:
        return None
    return nm if err is None else None


def read_supersede(workdir: str, name: str) -> int:
    """The newest stamp for ``name``; 0 when absent or unreadable."""
    try:
        with open(supersede_path(workdir, name)) as f:
            return int(f.read().strip() or "0")
    except (OSError, ValueError):
        return 0


def scan_pending(workdir: str, prefix: str = "") -> List[str]:
    """Names with an outstanding upgrade, optionally under a prefix (project@2
    subjects). A missing workdir has none; any other listdir failure raises,
    which :func:`gate_refusal` turns into a refusal."""
    out: List[str] = []
    try:
        entries = os.listdir(workdir)
    except FileNotFoundError:
        return out
    for nm in entries:
        if prefix and not nm.startswith(prefix):
            continue
        if os.path.isfile(os.path.join(workdir, nm, _PENDING_BASENAME)):
            out.append(nm)
    return sorted(out)


# The verified gate (KSCOPE_VERIFIED_GATE). The proof always runs; this decides
# whether dependent ops wait for it, from the artifact's last 3 completed
# verdicts. Fast (no failure): an execution op runs the parked build's own cubin
# with a pending-verify mark, other ops collect the proof, and a failed proof
# voids the marked actions on the collect reply. Turnstile (any failure, or
# `block`): gated ops refuse until verified. Only a proof that ran is a verdict;
# window and marks live on disk beside the pending marker.

_VERDICTS_BASENAME = ".verify_verdicts.json"
_VERDICTS_SCHEMA = "lineinfo-split/verify-verdicts@1"
_ACTIONS_BASENAME = ".pending_actions.json"
_ACTIONS_LOCK_BASENAME = ".pending_actions.lock"
_VERDICT_WINDOW = 3
_ACTIONS_CAP = 32
# A mark this old, not under the pending marker's token, belongs to an upgrade
# nobody will collect; far above the 300 s op tier that bounds a collect.
_ACTIONS_STALE_S = 7200.0


def gate_knob() -> str:
    v = os.environ.get("KSCOPE_VERIFIED_GATE", "auto").strip().lower()
    return v if v in ("auto", "block", "fast") else "auto"


def _verdicts_path(workdir: str, name: str) -> str:
    return os.path.join(workdir, _sanitize_name(name), _VERDICTS_BASENAME)


def _actions_path(workdir: str, name: str) -> str:
    return os.path.join(workdir, _sanitize_name(name), _ACTIONS_BASENAME)


def read_verdicts(workdir: str, name: str) -> Optional[List[bool]]:
    """The last completed proof verdicts, oldest first: ``[]`` = none yet, None
    = unreadable (treat as a failure). Strict booleans only."""
    try:
        with open(_verdicts_path(workdir, name)) as f:
            rec = json.load(f)
        vs = rec.get("verdicts") if isinstance(rec, dict) else None
        if not isinstance(vs, list) or not all(isinstance(v, bool)
                                               for v in vs):
            return None
        return vs[-_VERDICT_WINDOW:]
    except FileNotFoundError:
        return []
    except (OSError, ValueError):
        return None


def _write_json_beside_marker(workdir: str, name: str, path: str,
                              rec: dict) -> bool:
    """Atomic write through the symlink-refusing artifact dir; False on failure."""
    d, err = _artifact_dir(workdir, _sanitize_name(name))
    if err is not None:
        return False
    try:
        # no fsync: written by every build's proof
        atomic_write_json(path, rec, create_mode=0o600, fsync=False)
        return True
    except OSError:
        return False


def record_verdict(workdir: str, name: str, ok: bool) -> bool:
    """Append one proof verdict; False when the write failed, which the caller
    must say. An unreadable window counts as one failure, so the gate stays a
    turnstile until three fresh passes."""
    vs = read_verdicts(workdir, name)
    if vs is None:
        vs = [False]
    vs = (vs + [bool(ok)])[-_VERDICT_WINDOW:]
    return _write_json_beside_marker(
        workdir, name, _verdicts_path(workdir, name),
        {"schema": _VERDICTS_SCHEMA, "verdicts": vs, "t": time.time()})


def fast_mode(workdir: str, name: str) -> bool:
    """May gated ops proceed ahead of ``name``'s outstanding proof?"""
    k = gate_knob()
    if k == "block":
        return False
    if k == "fast":
        return True
    vs = read_verdicts(workdir, name)
    return vs is not None and all(vs)


@contextlib.contextmanager
def _actions_locked(workdir: str, name: str):
    """Hold the artifact's mark-file flock -> True, or False if it cannot be
    taken. Marks are appended, but roll-off and resolve rewrite the file, and
    an append lost to that rewrite could never be voided. An flock holds across
    threads and across serves sharing a workdir."""
    d, err = _artifact_dir(workdir, _sanitize_name(name))
    with contextlib.ExitStack() as held:
        ok = False
        if err is None:
            with contextlib.suppress(OSError):
                held.enter_context(locked(os.path.join(d, _ACTIONS_LOCK_BASENAME)
                                          .removesuffix(".lock"), mkdir=False))
                ok = True
        yield ok


def mark_action(workdir: str, name: str, token: str, op: str,
                extra: Optional[dict] = None) -> bool:
    """Record that ``op`` runs ahead of the proof owned by ``token``; ``extra``
    rides on the mark. False means the caller must not proceed: an unmarked
    early action could never be voided.

    A full window first rolls off stale marks and refuses if still full; the
    read-modify-append runs under :func:`_actions_locked`."""
    with _actions_locked(workdir, name) as held:
        return held and _mark_action_locked(workdir, name, token, op, extra)


def _mark_action_locked(workdir: str, name: str, token: str, op: str,
                        extra: Optional[dict]) -> bool:
    acts = _read_actions(workdir, name)
    if acts is not None and len(acts) >= _ACTIONS_CAP:
        live = (read_pending(workdir, _sanitize_name(name)) or {}).get("token")
        cutoff = time.time() - _ACTIONS_STALE_S
        keep = [a for a in acts
                if (a.get("token") is not None and a.get("token") == live)
                or not isinstance(a.get("t"), (int, float)) or a["t"] >= cutoff]
        if len(keep) < len(acts) and _write_actions(workdir, name, keep):
            acts = keep
    if acts is None or len(acts) >= _ACTIONS_CAP:
        return False
    d, err = _artifact_dir(workdir, _sanitize_name(name))
    if err is not None:
        return False
    rec = {"op": op, "token": token, "t": time.time()}
    if isinstance(extra, dict):
        rec.update({k: v for k, v in extra.items()
                    if k not in ("op", "token", "t", "retract")})
    line = json.dumps(rec) + "\n"
    try:
        fd = os.open(_actions_path(workdir, name),
                     os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            os.write(fd, line.encode())
        finally:
            os.close(fd)
        return True
    except OSError:
        return False


def _read_actions(workdir: str, name: str) -> Optional[List[dict]]:
    """The marks, one JSON object per line; an unparseable line fails closed (None)."""
    try:
        with open(_actions_path(workdir, name)) as f:
            lines = [ln for ln in f.read().splitlines() if ln.strip()]
    except FileNotFoundError:
        return []
    except OSError:
        return None
    out: List[dict] = []
    for ln in lines:
        try:
            rec = json.loads(ln)
        except ValueError:
            return None
        if not isinstance(rec, dict):
            return None
        if rec.get("retract"):
            # a retraction nets out one earlier identical mark that never ran
            for i in range(len(out) - 1, -1, -1):
                if out[i].get("token") == rec.get("token") \
                        and out[i].get("op") == rec.get("op"):
                    del out[i]
                    break
            continue
        out.append(rec)
    return out


def retract_action(workdir: str, name: str, token: str, op: str) -> None:
    """Net out a mark whose request never ran (best effort, appended)."""
    d, err = _artifact_dir(workdir, _sanitize_name(name))
    if err is not None:
        return
    line = json.dumps({"op": op, "token": token, "retract": True,
                       "t": time.time()}) + "\n"
    # under the lock: a racing rewrite would drop the retraction
    with _actions_locked(workdir, name):
        try:
            fd = os.open(_actions_path(workdir, name),
                         os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
            try:
                os.write(fd, line.encode())
            finally:
                os.close(fd)
        except OSError:
            pass


def _write_actions(workdir: str, name: str, acts: List[dict]) -> bool:
    d, err = _artifact_dir(workdir, _sanitize_name(name))
    if err is not None:
        return False
    try:
        # no fsync: rewritten by the builds and runs that mark and resolve their actions
        atomic_write_bytes(_actions_path(workdir, name),
                           "".join(json.dumps(a) + "\n" for a in acts).encode(),
                           create_mode=0o600, fsync=False)
        return True
    except OSError:
        return False


def resolve_actions(workdir: str, name: str, token: Optional[str],
                    ok: bool) -> List[dict]:
    """A completed proof resolves its own token's marks only, so build N never
    clears build N+1's. A pass drops them; a failure drops and returns them,
    the voided list the reply must show."""
    if not _read_actions(workdir, name):
        return []
    with _actions_locked(workdir, name):
        acts = _read_actions(workdir, name)
        if not acts:
            return []
        mine = [a for a in acts if token is not None and a.get("token") == token]
        if mine:
            _write_actions(workdir, name,
                           [a for a in acts if a.get("token") != token])
    return mine if not ok else []


# Ops that consume an artifact, its cubin or its patch stack: while an upgrade
# is outstanding the disk holds the previous generation. Ops on immutable state
# are listed too, harmlessly, so a revision reading live state is covered.
GATED_OPS = frozenset((
    "trace", "sassrun", "profile", "profile_diff",
    "sass_textedit", "inline_sass", "kbox_reschedule", "crossval",
    "crossval_rw",
    "crossval_asm", "latency_recompute", "numscope_diff", "compare",
    "sass_diff", "ref_set", "ref_config", "correlate",
    "sass_capture",
    "bench_ledger", "patch_history",
    # a posted listing names no subject, so the gate never holds it
    "sass_pipe", "sass_banks", "sass_range", "sass_deps",
    "project_run", "project_trace", "project_entries",
    "ref_compare", "sweep", "bench_pair",
))

# The proof-dependent subset: with verify.mode "manual" these auto-trigger the
# deferred verification. Read-only surfaces refuse without triggering a build.
AUTO_VERIFY_OPS = frozenset((
    "sass_textedit", "inline_sass",
    "kbox_reschedule",
    "sassrun", "project_run",
    "profile", "trace", "project_trace",
    "compare", "sass_diff", "crossval", "crossval_rw", "crossval_asm",
    "latency_recompute", "ref_compare", "sweep", "bench_pair",
))

# With ``phase_a: true`` these run the outstanding build's own cubin
# (run.resolve_phase_a_cubin) and read nothing persisted. A trace stays out: its
# values attribute to the split's parts, which only phase B produces.
PENDING_RUN_OPS = frozenset(("sassrun", "profile"))

# Never gated: these builds supersede or clear the pending upgrade, and each
# calls stop_name before touching the tree.
UNGATED_OPS = frozenset(("recompile", "recompile_upgrade",
                         "project_build", "project_build_upgrade"))

# The code of the 409 that a collect, or an op that collects a manual build's proof first, answers on a
# person's serve when its front did not let it through as a build of that kernel
# (recompile_phased.proof_refusal). The front sends such a request once more as that build
# (people.py:_admit_as_build).
BUILD_UNADMITTED = "build_unadmitted"


def unadmitted_refusal(name: str, pending: Optional[dict] = None) -> Tuple[int, dict]:
    """The 409 BUILD_UNADMITTED of a request that would compile the proof of ``name``'s parked build, which a
    person's serve compiles only in a request its front let through as a build of ``name``
    (recompile_phased.proof_refusal). ``pending``: that build's pending marker, given for an op that needs the
    proof and collects it first (dispatch._auto_verify_manual, dispatch.proof_unadmitted), whose words and hint
    then say what to do; None for the collect's own refusal. The build stays parked under its token.

    The front sends such a request once more as that build (people.py:_admit_as_build), so a person reads these
    words only where it could not: a request whose body is larger than the front parses (people.PARSE_MAX_BYTES),
    an op that needs the proofs of two kernels' builds, whose second answers so after the first was compiled, and a
    run already answered pending, or streaming to the person's own GPU, when this serve had no record of the build
    parked in a live worker (dispatch.proof_unadmitted)."""
    said = (f"This needs the proof of the build of {name!r}, which this studio compiles only in a request it let "
            f"through for that proof as a build of {name!r}. So that proof was not compiled, and nothing that needs "
            "it ran.")
    if pending is None:
        return refuse(409, "build_unadmitted", BUILD_UNADMITTED, said + " The build still waits for its proof.",
                      name=name, upgrade_pending=True, retry=True)
    # only a manual build's marker comes here; this says to collect its proof on its own, as the op itself could not
    return refuse(409, "build_unadmitted", BUILD_UNADMITTED,
                  said + " Verify that build on its own first, and then send this again.",
                  hint=(f"collect that build's proof on its own first ({_collect_words(pending)}), then send "
                        f"this again; when it answers upgrade_lost, " + build_again(name, pending)),
                  name=name, upgrade_pending=True, retry=True)


def _collect_words(pending: dict) -> str:
    """The collect that lands the build whose pending marker is ``pending``: its op with its token. The words name
    nothing that sends it, as nothing does for every build: a page sends a collect only for a build it started, the
    editor a manual kernel's only from its verify link, the Project pane a target's on its own whatever the
    mode, and an MCP or API client's build only that
    client."""
    # a project target's marker names its project, whose upgrade also stamps the index
    op = "project_build_upgrade" if pending.get("project") else "recompile_upgrade"
    return f"{op} with its upgrade_token"


def build_again(name: str, pending: dict) -> str:
    """The words that tell a person to build ``name`` again, whose build's pending marker is ``pending``: a project
    target's build is built again through project_build, under its project and target, never under its artifact's
    name."""
    project, target = pending.get("project"), pending.get("target")
    if isinstance(project, str) and project and isinstance(target, str) and target:
        return f"build target {target} of project {project} again (project_build)"
    return f"build {name} again"


def upgrade_hint(name: str, pending: dict, then: str = "run again") -> str:
    """What to do while a phased build's upgrade has not landed, for every reader that refuses
    then: land it, since a rebuild would only open a new window, then ``then``. It names
    the op that lands the upgrade and its token, never what sends it (_collect_words), and a project
    target's build is built again through project_build (build_again)."""
    return (f"land the build's upgrade ({_collect_words(pending)}), then {then}; "
            f"when it answers upgrade_lost, {build_again(name, pending)}")


def _gate_payload(workdir: str, names: List[str]) -> Tuple[int, dict]:
    subject = names[0] if len(names) == 1 else ", ".join(names)
    return 409, {
        "ok": False,
        "stage": "upgrade_pending",
        "upgrade_pending": True,
        "names": names,
        "error": (
            f"{subject}: the fast (phase-A) view is on screen but its "
            "split + sub-expression lineinfo + split-vs-unsplit verify has "
            "not finished, so the persisted artifact/cubin still describe the "
            "PREVIOUS build — this operation is refused rather than answered "
            "about the wrong code until its upgrade lands."),
        "hint": " ".join(upgrade_hint(nm, read_pending(workdir, nm) or {}) for nm in names),
    }


def _artifact_namer():
    """``project2.artifact_name`` (lazy: project2 imports this package), or None."""
    from . import project2
    return getattr(project2, "artifact_name", None)


def project_names(workdir: str, raw_id: str, raw_target) -> List[str]:
    """Pending per-target artifacts of project ``raw_id``. Asks the real namer
    (it hashes the pair and truncates), since a hand-rolled name would match
    nothing and look like a gate that found nothing."""
    fn = _artifact_namer()
    if isinstance(raw_target, str) and raw_target.strip():
        if fn is None:
            return []
        nm = fn(raw_id, raw_target)
        return [nm] if read_pending(workdir, nm) is not None else []
    if fn is None:
        prefix = _sanitize_name(raw_id) + "__"
    else:
        a, b = fn(raw_id, "aaaaaaaa"), fn(raw_id, "bbbbbbbb")
        n = 0
        while n < min(len(a), len(b)) and a[n] == b[n]:
            n += 1
        prefix = a[:n] or (_sanitize_name(raw_id) + "__")
    return scan_pending(workdir, prefix=prefix)


def artifact_of_token(token: object) -> Optional[str]:
    """The live artifact a compare-style selector names, or None. ``v_…`` ids and
    ``patch:…`` aliases are frozen snapshots a pending build cannot change."""
    if not isinstance(token, str) or not token.strip():
        return None
    tok = token.strip()
    if tok.startswith(("v_", "patch:")):
                return None
    if tok.startswith("current:"):
        tok = tok[len("current:"):]
    if tok.endswith(".json"):
        tok = tok[:-len(".json")]
    return _sanitize_name(tok) if tok.strip() else None


def _pending_subjects(workdir: str, body: dict) -> List[str]:
    """Every artifact this request could be about that has an outstanding
    upgrade. Raises if the pending state cannot be inspected."""
    hits: List[str] = []

    def check(raw):
        nm = artifact_of_token(raw)
        if nm is not None and read_pending(workdir, nm) is not None:
            hits.append(nm)

    # compare and sass_diff carry a/b selectors, not a name
    for key in ("name", "a", "b", "reference", "candidate", "artifact"):
        check(body.get(key))
    # with no explicit target, any upgrade in the project counts
    raw_id = body.get("id") or body.get("project")
    if isinstance(raw_id, str) and raw_id.strip():
        hits += project_names(workdir, raw_id, body.get("target"))
    return sorted(dict.fromkeys(hits))


def gate_refusal(workdir: str, op_name: str,
                 body: dict) -> Optional[Tuple[int, dict]]:
    """Refusal for ``op_name`` if its subject has an outstanding upgrade, else
    None; never raises. Checked before ``op_lock`` (refuse at once) and again
    after it (state may have changed while queued)."""
    if op_name in UNGATED_OPS or op_name not in GATED_OPS:
        return None
    if not isinstance(body, dict):
        return None
    # The sanctioned pending run/profile on phase A's own cubin; run.py and
    # profile_ops.py refuse the keys that would address the artifact.
    if op_name in PENDING_RUN_OPS and body.get("phase_a") is True:
        return None
    try:
        hits = _pending_subjects(workdir, body)
    except Exception as e:
        return 409, {
            "ok": False, "stage": "upgrade_pending", "names": [],
            "upgrade_pending": None,
            "error": "could not determine whether a split+verify upgrade is "
                     f"outstanding ({type(e).__name__}: {e}) — refusing rather "
                     "than answering about an artifact that may still describe "
                     "the previous build"}
    if not hits:
        return None
    return _gate_payload(workdir, hits)


# Live PhasedBuilds own an open memo scope and are not picklable. The warm op
# worker is single-threaded (no lock) but recyclable, hence the on-disk gate.

_LIVE: Dict[str, dict] = {}

# KSCOPE_EAGER_PHASE_B=0 starts phase B only when the upgrade asks.
def eager_enabled() -> bool:
    return os.environ.get("KSCOPE_EAGER_PHASE_B", "1").strip().lower() \
        not in ("0", "false", "no", "off")


# The real bound is the HTTP parent's per-op timeout; this caps the wait when
# that is disabled.
def _collect_ceiling_s() -> float:
    try:
        return float(os.environ.get("KSCOPE_UPGRADE_WAIT_S", "3600"))
    except ValueError:
        return 3600.0


# Checkpoints sit before compiles, not inside, so the worst case is one nvcc.
def _cancel_wait_s() -> float:
    try:
        return float(os.environ.get("KSCOPE_BUILD_CANCEL_WAIT_S", "120"))
    except ValueError:
        return 120.0


class StillRunning(RuntimeError):
    """The collector gave up waiting; the build is still going."""


# Every phase-B thread not yet stopped. stop_name reads this, not _LIVE: an
# evicted entry's build may still own the workdir.
_RUNNING: Dict[int, "BackgroundPhaseB"] = forksafe.fresh({})
_RUNNING_LOCK = forksafe.fresh(threading.Lock())
# Every background split refine not yet ended (serve/split_refine.py), under the same lock. It is not
# a phase B: it publishes nothing and owns only <workdir>/<name>/refine/, so the phase-B readers
# (running_jobs: a person's cancel, a checkout's build_busy, the side-build join) never see it, and
# only stop_name, which a new build of the kernel calls first, stops it.
_REFINING: Dict[int, object] = forksafe.fresh({})


class BackgroundPhaseB:
    """One daemon job running the full proof or a manually requested view.
    Exceptions re-enter the collecting op unchanged."""

    def __init__(self, pb, name: str, *, publish_view=None):
        self.pb = pb
        self.name = name
        self.publish_view = publish_view
        self.view_cancel = threading.Event() if publish_view is not None else None
        # set just before phase_b() starts: an ordering marker for tests
        self.entered = threading.Event()
        self.finished = threading.Event()
        self.artifact = None
        self.exc: Optional[BaseException] = None
        self.elapsed_ms: Optional[int] = None
        self._thread: Optional[threading.Thread] = None
        self.entry: Optional[dict] = None
        # an entry close_entry gave up waiting on: its references are cut when this thread ends
        self._unlink_after: Optional[dict] = None
        # when a stop answered without waiting for this thread to end (linger)
        self.stopped_at: Optional[float] = None
        # set under _RUNNING_LOCK as the thread ends, before ``finished``: _all_ended reads it
        self._ended = False

    @property
    def token(self) -> Optional[str]:
        tok = (self.entry or {}).get("token")
        return tok if isinstance(tok, str) and tok else None

    @property
    def stopped_by_cancel(self) -> bool:
        """True once the build ended because a cancel stopped it; a stop after
        the last checkpoint stops nothing and the result stands."""
        if not self.finished.is_set():
            return False
        from ..verify import BuildCancelled
        return isinstance(self.exc, BuildCancelled)

    def start(self) -> "BackgroundPhaseB":
        with _RUNNING_LOCK:
            _RUNNING[id(self)] = self
        from .. import items, toolbox
        # in its op's kernel state: a write the job makes is judged by the op that started it, and
        # its families stay held shared for as long as it runs, so no delete runs under it
        # named "phase B" on its hold, so a delete knows the hold is one it may ask to stop.
        # carried: phase B runs after the build's op, so its tools keep that op's roots in a public
        # serve, rather than whatever op the worker runs next
        t = threading.Thread(target=items.heads.carried(toolbox.carry(self._run), what=PHASE_B_HOLD),
                             daemon=True,
                             name="kscope-phase-b-%s" % self.name)
        self._thread = t
        try:
            t.start()
        except BaseException:
            with _RUNNING_LOCK:
                _RUNNING.pop(id(self), None)
            raise
        return self

    def _run(self) -> None:
        t0 = time.monotonic()
        self.entered.set()
        try:
            if self.publish_view is None:
                self.artifact = self.pb.phase_b()
            else:
                self.pb.on_parts_view = self.publish_view
                self.artifact = self.pb.phase_b_view(cancel=self.view_cancel.is_set)
                if isinstance(self.artifact, dict) and self.artifact.get("compiled"):
                    self.publish_view(self.artifact)
        except BaseException as e:
            self.exc = e
        finally:
            self.elapsed_ms = int(round((time.monotonic() - t0) * 1000))
            with _RUNNING_LOCK:
                self._ended = True
                after, self._unlink_after = self._unlink_after, None
                last = after is not None and _all_ended(after)
            try:
                if last:
                    # before ``finished``: a next build's stop_name returns on it and mints its proof
                    # link at once, so the link must be free by then or it gets a unique name
                    _unlink(after)
            finally:                            # whatever _unlink did, the job ends, or no build of it could start
                with _RUNNING_LOCK:
                    _RUNNING.pop(id(self), None)
                    self.finished.set()

    def unlink_when_done(self, entry: dict) -> None:
        """Cut ``entry``'s references and release its proof link once every thread of it has
        ended: at the end of the last one (close_entry hands the entry to each), or now."""
        with _RUNNING_LOCK:
            if not self._ended:
                self._unlink_after = entry
                return
            if not _all_ended(entry):
                return
        _unlink(entry)

    @property
    def running(self) -> bool:
        return self._thread is not None and not self.finished.is_set()

    def collect(self, timeout: Optional[float] = None) -> Tuple[dict, int, int]:
        """``(artifact, build ms, wait ms)``; re-raises the build error.
        StillRunning leaves ownership with the job."""
        t0 = time.monotonic()
        if not self.finished.wait(_collect_ceiling_s() if timeout is None
                                  else timeout):
            raise StillRunning(
                "the background split+verify for %r is still running" % self.name)
        waited = int(round((time.monotonic() - t0) * 1000))
        if self.exc is not None:
            raise self.exc
        return self.artifact, (self.elapsed_ms or 0), waited

    def request_cancel(self) -> None:
        """Signal this job without waiting for its current compiler step."""
        # A manual view owns its cancel; cancelling it must not poison the proof.
        req = (self.view_cancel.set if self.view_cancel is not None
               else getattr(self.pb, "request_cancel", None))
        if callable(req):
            try:
                req()
            except Exception:
                pass

    def cancel_and_join(self, timeout: Optional[float] = None) -> bool:
        """Cancel and wait; False means the worktree is still owned."""
        self.request_cancel()
        if self._thread is None:
            return True
        return self.finished.wait(_cancel_wait_s() if timeout is None
                                  else timeout)

    def claim_linked_split(self, until) -> bool:
        """Before the collect cancels this manual view build: wait for a split compile through the
        proof link that runs now to end, since the collect's proof may take it
        (pipeline.PhasedBuild.claim_linked_split) -> whether none runs now. False means the wait
        ended first, on ``until()``, the build's cancel or a newer edit's stamp (where the serve sets
        one, recompile_phased's ``external_cancel``). A build anywhere else answers True at once."""
        claim = getattr(self.pb, "claim_linked_split", None)
        return claim(until) if callable(claim) else True

    def release_linked_split(self) -> None:
        """The collect's end of its claim, on its every exit."""
        release = getattr(self.pb, "release_linked_split", None)
        if callable(release):
            release()


def running_jobs(name: Optional[str] = None, *, workdir: Optional[str] = None) -> List["BackgroundPhaseB"]:
    """Live phase-B threads, optionally for one artifact name."""
    with _RUNNING_LOCK:
        jobs = list(_RUNNING.values())
    return [j for j in jobs if (name is None or j.name == name) and (workdir is None or
            os.path.realpath((j.entry or {}).get("workdir", "")) == os.path.realpath(workdir))]


# The phase-B job of each build whose collect (lanes.UPGRADE_OPS) runs in this worker now, by upgrade
# token, from the op's start until the parent has taken its reply (op_worker._collect_named): through
# its wait for the build lock, its save, its tails (a project target's stamp included), its reply's
# stage attachment, pickling and write, and the parent's receipt of that write, which the worker knows
# only when the parent sends its next job (forget_answered). Once the collect took the build off
# _LIVE and its phase B ended, running_jobs no longer names it; a cancel of that collect must still
# find it (op_worker's cancel_name), or it reads as nothing to stop and the canceller kills the worker
# in the middle of the save, or answers a reply already written as cancelled. A verbatim build's
# collect is all save.
_COLLECTING: Dict[str, object] = {}


class _Answered:
    """A collect whose reply is written but not yet taken by the parent: a cancel of it finds a build
    that finished, past its commit point, so the canceller waits for the op's own answer. It keeps
    nothing of the phase-B job and its entry: its token names it (:func:`jobs_of`)."""

    stopped_by_cancel = False

    def cancel_and_join(self, timeout: Optional[float] = None) -> bool:
        return True


def parked(token) -> Optional[dict]:
    """The build parked under ``token``, left parked (:func:`take` collects it)."""
    return _LIVE.get(token) if isinstance(token, str) else None


@contextlib.contextmanager
def collecting(token, entry: Optional[dict]):
    """Name ``entry``'s phase-B job under ``token`` while its collect runs, and the collect as answered
    once it ends, until :func:`forget_answered` (:func:`jobs_of`). A collect with no parked build (a
    spent token's repeat) has nothing to stop, so it is named as answered from its start: a cancel then
    waits for its answer, a wait for the build lock included, rather than kill a worker that may hold
    newer parked builds. One whose build has no background job (manual
    mode's, which runs phase B itself) is named once that phase B has ended (:func:`past_commit`):
    until then a cancel stops it as it stops any op, except while it waits
    for its side build's split compile (:func:`claiming`)."""
    if not (isinstance(token, str) and token):
        yield
        return
    job = (entry or {}).get("job")
    _COLLECTING[token] = job if entry is not None else _Answered()   # None: named by past_commit
    try:
        yield
    finally:
        if job is None or _COLLECTING.get(token) is job:
            _COLLECTING[token] = _Answered()


class _Claim:
    """What a cancel of a manual build's collect reaches while that collect waits for its side build's
    split compile (:func:`claiming`): the side build, which the cancel stops, and the collect's word that
    it was cancelled (``cancelled``), which ends that wait. Its collect is never past its commit point, so
    a stop that ended the side build reads as stopped: the canceller then waits for the collect's
    answer, and kills the worker when it does not come."""

    stopped_by_cancel = True

    def __init__(self, side: BackgroundPhaseB):
        self.side = side
        self.cancelled = threading.Event()

    def cancel_and_join(self, timeout: Optional[float] = None) -> bool:
        self.cancelled.set()
        return self.side.cancel_and_join(timeout)


@contextlib.contextmanager
def claiming(token, side: BackgroundPhaseB):
    """Name the collect of build ``token`` by its claim of ``side``'s split compile while it waits for that
    compile (recompile_phased._collect_phase_b) -> the Event a cancel of that collect sets. A cancel of a
    manual build's collect before its phase B has ended finds no job and kills the worker
    (:func:`collecting`). During this wait a person's cancel instead stops the side build, and so its
    compile, and sets the Event (:func:`jobs_of`, the control loop's cancel_name), so the wait ends and
    the collect answers cancelled. When the side build does not stop within the cancel's grace, the
    canceller kills the worker, as an agent's cancel always does. ``token`` is the parked build's own
    (:func:`park`). Only inside a worker's collect: elsewhere the Event is never set."""
    claim = _Claim(side)
    named = isinstance(token, str) and token in _COLLECTING and _COLLECTING[token] is None
    if named:
        _COLLECTING[token] = claim
    try:
        yield claim.cancelled
    finally:
        if named and _COLLECTING.get(token) is claim:
            _COLLECTING[token] = None


def past_commit(token) -> None:
    """A collect whose build had no background job (manual mode's) ran its phase B itself, and from here
    only saves: a cancel finds it past its commit point (:func:`jobs_of`), as a job's collect is once its
    job ended. Only inside a worker's collect (:func:`collecting`), whose next job forgets it."""
    if isinstance(token, str) and token in _COLLECTING and _COLLECTING[token] is None:
        _COLLECTING[token] = _Answered()


def forget_answered() -> None:
    """The parent took the last reply (it sent this worker its next job): no collect is in flight."""
    _COLLECTING.clear()


def jobs_of(token: str) -> list:
    """The phase-B job a cancel of build ``token`` reaches: the one still running, or the one whose
    collect runs now, which has ended once that collect saves, or that collect's :class:`_Answered`
    mark until the parent takes its reply, or a manual build collect's :class:`_Claim` while it waits
    for its side build's split compile. By the token alone, which is unique per build: a cancel on a
    project-wide lane names ``project:<pid>``, not the target's artifact (cancel.py), so a name would
    miss it and the canceller would kill the worker."""
    jobs = [j for j in running_jobs() if j.token == token]
    collected = _COLLECTING.get(token)
    if not jobs and collected is not None:
        jobs = [collected]
    return jobs


def refining_jobs(name: Optional[str] = None) -> list:
    """Live background split refines (serve/split_refine.py), optionally for one artifact name."""
    with _RUNNING_LOCK:
        jobs = list(_REFINING.values())
    return [j for j in jobs if name is None or getattr(j, "name", None) == name]


def start_phase_b(entry: dict, expect_a: bool = True
                  ) -> Optional[BackgroundPhaseB]:
    """Start phase B before A and record the job on the entry; ``expect_a=False``
    compiles the original inside B. None leaves collection to the synchronous path."""
    if not entry or not eager_enabled():
        return None
    pb = entry.get("pb")
    if pb is None:
        return None
    expect = getattr(pb, "expect_phase_a", None)
    no_a = getattr(pb, "no_phase_a", None)
    try:
        if not expect_a and callable(no_a):
            no_a()
        elif callable(expect):
            expect()
        job = BackgroundPhaseB(pb, entry.get("name") or "?")
        job.entry = entry
        job.start()
    except Exception:
        return None
    entry["job"] = job
    return job


def holds(token: object) -> bool:
    """Whether this process still holds the parked build of ``token``, or a phase B running for it."""
    if not isinstance(token, str) or not token:
        return False
    return token in _LIVE or any(job.token == token for job in running_jobs())


def held_pending_token(workdir: str, name: str) -> Optional[str]:
    """The token the pending marker of ``name`` names, when this process holds that build."""
    tok = (read_pending(workdir, name) or {}).get("token")
    return tok if holds(tok) else None


def stop_parked(name: str, workdir: str, timeout: Optional[float] = None
                ) -> Tuple[bool, str, Optional[str]]:
    """:func:`stop_name` for a build about to write ``<workdir>/<name>`` -> ``(stopped, why_not,
    token)``. ``token`` is the upgrade token of this process's parked build that the pending marker
    names, when the stop dropped it: that upgrade can never land now. Otherwise None."""
    held = held_pending_token(workdir, name)
    stopped, why = stop_name(name, timeout=timeout, workdir=workdir)
    return stopped, why, (held if stopped else None)


def tree_matches_phase_a(entry: Optional[dict]) -> Tuple[bool, str]:
    """Is the working tree still the one this parked build's phase A compiled?

    Another server, CLI or editor can rewrite the source in the gap, and phase B
    would then prove an unrelated program under this request's identity. Re-reads
    the content record; no record passes, and a raising check fails closed.
    """
    ent = entry or {}
    pb = ent.get("pb")
    # split-first has no phase-A record, so the serve hashes the tree at start
    rec = ent.get("tree_record")
    check = getattr(rec, "unchanged", None)
    if not callable(check):
        check = getattr(getattr(pb, "original", None), "unchanged", None)
    if not callable(check):
        return True, ""
    try:
        return check()
    except Exception as e:
        return False, ("could not check whether the working tree is still the "
                       "one phase A compiled (%s: %s)" % (type(e).__name__, e))


def _workdir_of(name: str) -> Optional[str]:
    """The serve's work directory, for the refine status of ``name``, when a parked or running
    entry names it; a caller with its op's config passes it instead."""
    for ent in [*list(_LIVE.values()), *[getattr(j, "entry", None) or {} for j in refining_jobs()]]:
        wd = ent.get("workdir") if isinstance(ent, dict) else None
        if isinstance(wd, str) and wd:
            return wd
    return None


def stop_name(name: str, timeout: Optional[float] = None, workdir: Optional[str] = None
              ) -> Tuple[bool, str]:
    """Free ``<workdir>/<name>`` for a new build -> ``(stopped, why_not)``.
    Cancels and joins every phase B for ``name``, then forgets its parked entries;
    False means the caller must refuse rather than run two builds on one tree. Both are found by
    the name alone, in every workdir, as they were before Run boots, and the boots those builds
    carry stop with them. A boot whose upgrade already committed has no parked entry, and stops
    only in ``workdir`` (None: in any)."""
    jobs = running_jobs(name)
    # the Run a boot was carried for never comes now, so the boot stops as the cancel is asked: a join
    # that is slow, or gives up, keeps no boot renewing. A job may carry no
    # entry, as a stand-in for a running phase B does (test_catalog_ops). A boot whose upgrade already
    # committed has no parked entry here, so the carry of each stops by the kernel's name and workdir
    parked = [e for e in list(_LIVE.values()) if e.get("name") == name]
    for entry in parked + [getattr(j, "entry", None) or {} for j in jobs]:
        _stop_carried_boot(entry)
    _stop_carried_by_name(name, workdir)
    left = []
    for job in jobs:
        if not job.cancel_and_join(timeout):
            left.append(job)
    if left:
        return False, ("the previous split+verify build of %r is still "
                       "running and did not stop when asked (it is inside a "
                       "compile or an in-process parse); refusing to start a second build over "
                       "the same working tree" % name)
    # a refine saves what it reached into the salvage memory as it stops, and the build reads that
    # memory, so it is stopped first, in this worker or in another (split_refine.stop_everywhere)
    from . import split_refine
    wd = workdir or _workdir_of(name)
    if wd is not None and not split_refine.stop_everywhere(
            wd, name, _cancel_wait_s() if timeout is None else timeout):
        return False, ("the background refine of %r's split did not stop when asked (it is inside a "
                       "compile); refusing to start a build while it still writes the kernel's split "
                       "memory" % name)
    entries = [e for e in [*list(_LIVE.values()), *list(_SCANS_LEFT.values())]
               if e.get("name") == name]
    scans_left = [entry for entry in entries if not close_entry(entry, timeout)]
    if scans_left:
        return False, ("the previous dependency scan of %r did not stop; refusing to rewrite "
                       "the working tree while its compiler still owns it" % name)
    drop_name(name)
    return True, ""


def busy(name: str, workdir: str) -> bool:
    """Whether anything :func:`stop_name` waits for is still alive for ``name``: a phase B, a split
    refine here or in another worker, or a dependency scan a close left behind. Each ends on its own,
    so a caller that waits for this to turn False waits for no longer than they live."""
    if running_jobs(name):
        return True
    from . import split_refine
    if refining_jobs(name):
        return True
    rec = split_refine.read_status(workdir, name)
    if rec and rec.get("state") == "running" and split_refine._alive(rec.get("pid")):
        return True
    for entry in list(_SCANS_LEFT.values()):
        if entry.get("name") != name:
            continue
        prep = entry.get("prep") or {}
        for key in ("deps_async", "beside_scan"):
            join = getattr(prep.get(key), "join", None)
            if callable(join) and not join(0):
                return True
    return False

# Each parked build pins a memo scope and a cubin; the oldest past the cap closes.
_MAX_LIVE = 8

# The lifetime of a parked build. One abandoned token would otherwise hold its memo scope for
# the worker's life, so a parked build this old closes when another build parks or the next op
# starts in its worker (reap_expired). Expiry frees memory only: the pending marker stays, so the
# name stays gated. The idle reap keeps a worker for its kernel's pending marker for this lifetime
# only (pending_is_young), so a build nobody collects gives its worker back as well.
_MAX_LIVE_AGE_S = 15 * 60


# The cap runs on the fast phase-A path, and the reaper there and as each op starts; a job
# outlasting this stays in _RUNNING, so the name is still protected.
_EVICT_JOIN_S = 5.0

# How far ahead of this host's clock a pending marker's ``started`` may be and still count: a
# start further ahead, which only a clock moved back or a hand-written marker can make, keeps nothing.
_FUTURE_START_S = 60.0


def reap_expired(now: Optional[float] = None) -> None:
    """Close each parked build older than _MAX_LIVE_AGE_S, on the monotonic clock. It runs when a
    build parks and as each op starts in this worker (op_worker._worker_loop), because a kernel's
    worker serves one kernel and so seldom parks a second build."""
    now = time.monotonic() if now is None else now
    for tok in [t for t, e in _LIVE.items()
                if now - e.get("created", now) > _MAX_LIVE_AGE_S]:
        _close_parked(_LIVE.pop(tok), timeout=_EVICT_JOIN_S)


def pending_is_young(workdir: str, name: str, now: Optional[float] = None) -> bool:
    """Whether ``name`` has a pending marker under the parked build's lifetime (_MAX_LIVE_AGE_S)
    old, measured from the wall-clock ``started`` that :func:`write_pending` stamps. While it is,
    the worker may still hold the parked build, and the idle reap keeps that worker
    (worker_pool._parks_build). A marker that is unreadable or has no numeric ``started`` keeps
    nothing, and nor does one stamped more than _FUTURE_START_S ahead, so on a wall clock that is not
    stepped one write of the marker keeps a worker for at most the lifetime and that minute. A step of
    the clock moves this window with it, as the wall clock it is read on moves: a step forward ends the
    keep early, a step back during the keep makes it longer by the step, and a step back that puts the
    clock more than that minute before ``started`` keeps nothing until the clock is within it again."""
    rec = read_pending(workdir, name)
    if rec is None:
        return False
    started = rec.get("started")
    if isinstance(started, bool) or not isinstance(started, (int, float)):
        return False
    now = time.time() if now is None else now
    return -_FUTURE_START_S <= now - started < _MAX_LIVE_AGE_S       # False for a NaN, too


def restamp_pending(workdir: str, name: str, token: str) -> None:
    """Give ``name``'s pending marker a fresh ``started`` when it names ``token``: a repark gives the
    parked build a fresh lifetime (:func:`repark`), and the idle reap reads that lifetime from the
    marker (:func:`pending_is_young`). A marker that names another build, or none, is left alone. A
    write that fails, as on a full disk, leaves the old ``started``, so the idle reap may retire the
    worker before the retry, which then answers upgrade_lost."""
    rec = read_pending(workdir, name)
    if rec is None or rec.get("unreadable") or rec.get("token") != token:
        return
    with contextlib.suppress(OSError):
        write_pending(workdir, name, dict(rec, started=time.time()))


def park(entry: dict) -> str:
    """Park a single-use build token, keeping one already set by early_run. The parked copy carries
    its token, as an early-run build's always did, since a manual build's collect names its claim to
    a cancel by it (recompile_phased._collect_phase_b)."""
    reap_expired()
    tok = entry.get("token") if isinstance(entry.get("token"), str) \
        and entry.get("token") else secrets.token_urlsafe(12)
    entry = dict(entry)
    entry["token"] = tok
    entry["created"] = time.monotonic()
    _LIVE[tok] = entry
    while len(_LIVE) > _MAX_LIVE:
        old_tok = min(_LIVE, key=lambda t: _LIVE[t]["created"])
        _close_parked(_LIVE.pop(old_tok), timeout=_EVICT_JOIN_S)
    return tok


def close_all() -> None:
    """Close parked builds within the eviction bound; shutdown verifies nothing."""
    for tok in list(_LIVE):
        _close_parked(_LIVE.pop(tok), timeout=_EVICT_JOIN_S)
    for entry in list(_SCANS_LEFT.values()):
        close_entry(entry, timeout=_EVICT_JOIN_S)
    # a refine is only ever a head start for the next build, so a closing worker asks it to stop
    # and does not wait
    for job in refining_jobs():
        with contextlib.suppress(Exception):
            job.request_cancel()


def take(token: object) -> Optional[dict]:
    """Pop a parked build by token (single use); None if unknown or recycled."""
    if not isinstance(token, str):
        return None
    return _LIVE.pop(token, None)


def repark(token: str, entry: dict) -> None:
    """Put a taken build back under its own token, for the retry its reply promised. Its age
    restarts, so the reaper and the cap give the retry the time a fresh park gets."""
    entry["created"] = time.monotonic()
    _LIVE[token] = entry


def drop_name(name: str, *, workdir: Optional[str] = None) -> None:
    """Close and forget any parked build for ``name``, and stop the Run's GPU boot each of them carries. A
    caller about to write the tree wants :func:`stop_name`, which also proves the build stopped.

    It leaves alone a boot whose upgrade already committed: every commit runs this
    (recompile_persist._after_commit), the upgrade's own included, and that boot's Run is still to come.
    Only a new build and a delete stop such boots: a new build through
    run_preboot.superseded (:func:`stop_name`), and a delete by stopping the kernel's lane workers, boot
    threads and all (kernel_delete._stop_workers), and through run_preboot.superseded in the serve's own
    process (kernel_delete._before)."""
    for tok in [t for t, e in _LIVE.items() if e.get("name") == name and (workdir is None or
                os.path.realpath(e.get("workdir", "")) == os.path.realpath(workdir))]:
        _close_parked(_LIVE.pop(tok), timeout=_EVICT_JOIN_S)


# A failed close may evict its token, but never its compiler's ownership of the tree.
_SCANS_LEFT: Dict[int, dict] = {}


def close_entry(entry: Optional[dict],
                timeout: Optional[float] = None) -> bool:
    """Cancel, then close the memo scope; return whether the build's threads stopped: phase B's
    job, or manual verify mode's side view build, which compiles under the same proof link.
    ``timeout`` bounds all the joins together; None gives each its cancel wait."""
    if not entry:
        return True
    _cancel_jobs(entry)
    end = None if timeout is None else time.monotonic() + timeout

    def left() -> Optional[float]:
        return None if end is None else max(0.0, end - time.monotonic())
    stopped = True
    prep = entry.get("prep") or {}
    scans_stopped = True
    for key in ("deps_async", "beside_scan"):
        scan = prep.get(key)
        if scan is None:
            continue
        retire = getattr(scan, "cancel_and_join", None)
        ended = False
        try:
            ended = callable(retire) and retire(_cancel_wait_s() if end is None else left())
        finally:
            if not ended:
                _SCANS_LEFT[id(entry)] = entry
        scans_stopped = bool(ended) and scans_stopped
    if scans_stopped:
        _SCANS_LEFT.pop(id(entry), None)
    else:
        _SCANS_LEFT[id(entry)] = entry
        stopped = False
    for job in _threads(entry):
        try:
            stopped = bool(job.cancel_and_join(left())) and stopped
        except Exception:
            stopped = False
    pb = entry.get("pb")
    try:
        if pb is not None:
            if not stopped:
                # the thread is alive: keep the proof link under its compiles
                try:
                    pb.defer_link_release()
                except Exception:
                    pass
            pb.close()
    except Exception:
        pass
    if stopped:
        _unlink(entry)
    else:
        # the cut a stop in time would have made, once the last compile ends
        for job in _threads(entry):
            job.unlink_when_done(entry)
    return stopped


def _threads(entry: dict) -> list:
    """The build's own background jobs: phase B, and manual mode's side view build."""
    return [j for j in (entry.get("job"), entry.get("side")) if j is not None]


def _all_ended(entry: dict) -> bool:
    """Whether every thread of ``entry`` has ended. Call under _RUNNING_LOCK, where each sets it."""
    return all(getattr(j, "_ended", False) or j.finished.is_set() for j in _threads(entry))


def linger(entry: dict) -> None:
    """Note that a stop answered while ``entry``'s jobs still run (an in-process step no stop can
    cut short), so :func:`stopped_overdue` can tell when one of them will not end."""
    now = time.monotonic()
    for job in _threads(entry):
        job.stopped_at = now


def stopped_overdue() -> bool:
    """Whether a job a stop answered without has outlived the cancel wait: it is hung, and only a
    fresh worker frees what it holds (its working tree and the PCH lock)."""
    now = time.monotonic()
    return any(j.stopped_at is not None and now - j.stopped_at >= _cancel_wait_s()
               for j in running_jobs())


def _stop_carried_boot(entry: dict) -> None:
    """Stop the Run's GPU boot a parked build may carry past its reply (serve/run_preboot.answered): the
    build goes without its upgrade (:func:`stop_name` for a new build of the kernel, a delete, the cap,
    the reaper, a closing worker), so the Run it was booted for never comes. A boot nothing carried
    stopped at its reply, and stopping it again does nothing. A build that falls back to the plain build
    (abandon) is no parked one, and its reply stops its boot."""
    stop = getattr((entry.get("prep") or {}).get("run_boot"), "stop", None)
    if callable(stop):
        with contextlib.suppress(Exception):
            stop()


def _stop_carried_by_name(name: str, workdir: Optional[str]) -> None:
    """Stop every Run's GPU boot a build of ``name`` in ``workdir`` (None: in any) carries
    (serve/run_preboot.superseded, which never raises), including one whose upgrade already committed and so
    has no parked entry: a new build of the kernel means its Run runs another build."""
    from . import run_preboot
    run_preboot.superseded(name, workdir)


def _close_parked(entry: dict, timeout: Optional[float] = None) -> bool:
    """:func:`close_entry` for a parked build that leaves without its upgrade."""
    _stop_carried_boot(entry)
    return close_entry(entry, timeout=timeout)


def _cancel_jobs(entry: dict) -> None:
    # A dependency reader can take time to retire. The build must see its stop before that wait.
    for job in _threads(entry):
        request = getattr(job, "request_cancel", None)
        if callable(request):
            with contextlib.suppress(Exception):
                request()


def _unlink(entry: dict) -> None:
    """Cut the references back to a stopped build's entry: the job's, and the view publisher's that
    the build holds. Each closes a cycle that would keep the build's artifact alive until a full
    garbage collection, which the serve's GC thresholds make rare. The entry itself stays readable."""
    for job in _threads(entry):
        job.entry = job.publish_view = None
    pb = entry.get("pb")
    # each names the entry: the view publisher, split-first's compile-failure signal and the
    # proof's verdict signal
    for hook in ("on_parts_view", "on_orig_failed", "on_verdict"):
        if getattr(pb, hook, None) is not None:
            with contextlib.suppress(Exception):
                setattr(pb, hook, None)
    # every thread of the build has ended, so a proof link close_entry kept for one goes now
    release = getattr(pb, "release_deferred_link", None)
    if callable(release):
        with contextlib.suppress(Exception):
            release()


def release_entry(entry: Optional[dict]) -> None:
    """Drop what a spent build's entries and job hold on each other, once its phase B (and in
    manual mode its side view build) finished.

    The job names the entry it started from, which names the job, and the view publisher's
    closures name both, so without this every build's artifact (1.4 million objects on the llama1b
    megakernel) lived on until a full garbage collection. A job still running keeps them, since its
    thread may yet read them."""
    if not entry:
        return
    if id(entry) in _SCANS_LEFT:
        return                  # an unretired reader still owns this entry's tree
    if any(not j.finished.is_set() for j in _threads(entry)):
        return
    job = entry.get("job")
    if any(e is entry for e in list(_LIVE.values())):
        return                  # parked again for a retry: not spent
    first = getattr(job, "entry", None)
    if job is not None:
        job.entry = job.pb = job.artifact = job.publish_view = None
    for e in (first, entry):
        if isinstance(e, dict):
            e.clear()


# Bounds closer threads when many different names fail during long compiles;
# past the cap the close runs synchronously.
_CLOSER_SLOTS = threading.Semaphore(8)
_CLOSER_SLOTS_PID = os.getpid()


def _closer_slots() -> threading.Semaphore:
    """Return the process-local closer semaphore, resetting it after fork."""
    global _CLOSER_SLOTS, _CLOSER_SLOTS_PID
    pid = os.getpid()
    if pid != _CLOSER_SLOTS_PID:
        _CLOSER_SLOTS = threading.Semaphore(8)
        _CLOSER_SLOTS_PID = pid
    return _CLOSER_SLOTS


def close_entry_async(entry: Optional[dict], then=None) -> None:
    """Close on a thread, then call ``then`` (which releases the interprocess
    lock) once cleanup completed or was attempted. The closer keeps the op's family
    leases until then (items.heads.carried), so a kernel_delete that follows the
    reply waits for the cleanup rather than finding the build lock held by a writer
    outside any op (kernel_delete.family_locked)."""
    if not entry:
        if then is not None:
            then()
        return

    # The reply may release the caller's held compiler before the closer thread is scheduled.
    _cancel_jobs(entry)
    slots = _closer_slots()

    def cleanup(release_slot=False):
        try:
            close_entry(entry)
        finally:
            if release_slot:
                slots.release()
            if then is not None:
                try:
                    then()
                except Exception:
                    pass
    from ..items.heads import carried
    try:
        close = carried(cleanup, "phase B cleanup")
    except Exception:           # no lease to lend (EMFILE): the cleanup still releases the lock
        close = cleanup

    if not slots.acquire(blocking=False):
        close()
        return
    try:
        threading.Thread(target=close, args=(True,), daemon=True,
                         name="kscope-close-%s" % (entry.get("name") or "?")
                         ).start()
    except BaseException:
        slots.release()
        close()


def live_count() -> int:
    return len(_LIVE)
