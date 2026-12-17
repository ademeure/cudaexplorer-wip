"""Which cubin may run: the phase-A snapshot, unfinished builds, inline-SASS marker
twins and bytes held to the sha a gate judged."""
from __future__ import annotations

import contextlib
import hashlib
import os
import tempfile
import time
from typing import Optional, Tuple

from .. import phased
from ..patches import _find_cubin
from .base import bad_request, _read_json
from .kernel_source import _artifact_facts


# Private phase-A snapshots the current op created. Ops nest (a plan evaluated
# in place runs a dry run inside the outer op), so this is a stack and each op
# releases only the entries above its start mark. One op runs at a time.
_PHASE_A_SNAPSHOTS: list = []
# snapshot path -> the settings of the pending build it is the cubin of, while the file is held:
# the run's entry parse reads the source as that build compiled it, not as the version of record
_SNAPSHOT_BUILDS: dict = {}
# snapshot path -> that build's token, under which the run's record waits for its verify
# (serve/phase_a_runs.py)
_SNAPSHOT_TOKENS: dict = {}

# A SIGKILLed op never runs its finally: the sweep collects its snapshot after
# 24 h, as long as another serve's op timeout may hold one.
_SNAPSHOT_ORPHAN_S = 86400


def _phase_a_gone(name, error):
    return 409, {"ok": False, "stage": "phase_a_gone", "name": name, "error": error}


def _phase_a_snapshot(cfg, name: str, src: str, token, want_sha: Optional[str] = None):
    """Phase-A cubin copied in a marker-token bracket -> (private_path, None) or (None, refusal).

    The publisher writes the cubin before the marker and replaces it only whole,
    so bytes read while the marker still names `token` are that build's. A
    superseding publisher could still replace the file under an old marker, so a
    recorded cubin_sha256 must match: content identity, not file identity."""
    d = os.path.dirname(src)
    try:
        for old in os.listdir(d):
            if old.startswith(".par.") and old.endswith(".cubin"):
                p = os.path.join(d, old)
                try:
                    if time.time() - os.path.getmtime(p) > _SNAPSHOT_ORPHAN_S:
                        os.unlink(p)
                except OSError:
                    pass
    except OSError:
        pass
    try:
        with open(src, "rb") as f:
            blob = f.read()
    except OSError:
        return None, _phase_a_gone(name, f"the phase-A cubin for {name!r} vanished while this run "
                                         "was starting — the upgrade landed; re-run without "
                                         "'phase_a'")
    m2 = phased.read_pending(cfg.workdir, name)
    if not isinstance(m2, dict) or m2.get("token") != token:
        return None, _phase_a_gone(name, f"the outstanding build for {name!r} changed while this "
                                         "run was starting (the upgrade landed, or a newer edit "
                                         "superseded it) — re-run without 'phase_a'")
    if want_sha is None:
        want_sha = m2.get("cubin_sha256")
    if isinstance(want_sha, str) and want_sha:
        got = hashlib.sha256(blob).hexdigest()
        if got != want_sha:
            return None, _phase_a_gone(name, "the phase-A cubin on disk is not the marked build's "
                                             f"({got[:12]} != {want_sha[:12]}) — a superseding "
                                             "build replaced it; re-run")
    snap = None
    try:
        fd, snap = tempfile.mkstemp(prefix=".par.", suffix=".cubin", dir=d)
        with os.fdopen(fd, "wb") as f:
            f.write(blob)
    except OSError as e:
        if snap is not None:
            with contextlib.suppress(OSError):
                os.unlink(snap)
        return None, (200, {"ok": False, "stage": "persist", "name": name,
                            "error": f"could not snapshot the phase-A cubin for this run: {e}"})
    _PHASE_A_SNAPSHOTS.append(snap)
    hold_snapshot_build(snap, m2.get("build"), token)
    return snap, None


def hold_snapshot_build(path: str, build, token=None) -> None:
    """Record the settings and the token of the pending build whose cubin snapshot ``path`` is; a
    marker from before the record names no settings, read as no defines and the tree's root."""
    _SNAPSHOT_BUILDS[path] = dict(build) if isinstance(build, dict) else {}
    if isinstance(token, str) and token:
        _SNAPSHOT_TOKENS[path] = token


def snapshot_build(path) -> Optional[dict]:
    """The settings of the pending build whose held cubin snapshot ``path`` is, else None."""
    return _SNAPSHOT_BUILDS.get(path)


def snapshot_token(path) -> Optional[str]:
    """The token of the pending build whose held cubin snapshot ``path`` is, else None."""
    return _SNAPSHOT_TOKENS.get(path)


def drop_snapshot_build(path) -> None:
    _SNAPSHOT_BUILDS.pop(path, None)
    _SNAPSHOT_TOKENS.pop(path, None)


def phase_a_snapshot_mark() -> int:
    """How many phase-A snapshots are held as an op starts; a nested op releases only its own."""
    return len(_PHASE_A_SNAPSHOTS)


def release_phase_a_snapshots(mark: int = 0) -> None:
    """Unlink phase-A snapshots taken after `mark`; every pending-run op calls it in its finally."""
    while len(_PHASE_A_SNAPSHOTS) > max(int(mark), 0):
        path = _PHASE_A_SNAPSHOTS.pop()
        drop_snapshot_build(path)
        try:
            os.unlink(path)
        except OSError:
            pass


_PHASE_A_TOKEN_FROM_BODY = object()


def resolve_phase_a_cubin(cfg, name: str, body: dict, *,
                          what: str = "run", allow_dry_run: bool = False,
                          token=_PHASE_A_TOKEN_FROM_BODY):
    """The outstanding phase-A build's cubin, snapshotted -> (path, None) or (None, refusal).

    The one resolution for every pending-window execution: read the marker, honour a converted
    request's token pin, refuse the marker twin, then snapshot. `allow_dry_run`: only the run has a
    signature-only dry run that executes nothing; for a profile a `dry_run` key is just a key."""
    marker = phased.read_pending(cfg.workdir, name)
    if marker is None:
        return None, _phase_a_gone(name, f"no phase-A build is outstanding for {name!r} — the "
                                         f"upgrade landed (or nothing was pending); re-{what} "
                                         "without 'phase_a' against the artifact of record")
    # A converted request pins the token its mark was written against: another
    # pending build would run bytes the mark cannot void. It can only narrow what runs.
    pin = body.get("_phase_a_token") if token is _PHASE_A_TOKEN_FROM_BODY else token
    if pin is not None and not isinstance(pin, str):
        return None, bad_request("'_phase_a_token' is an internal seam — a string or absent")
    if isinstance(pin, str) and marker.get("token") != pin:
        return None, _phase_a_gone(name, f"the build this {what} was admitted against is no longer "
                                         f"the outstanding one for {name!r} — re-{what}")
    # The phase-A twin is not a program: with __sass__ blocks its cubin is the
    # marker twin. The pending marker records the build's own block count, since the
    # live store still describes the previous build. A signature-only dry run may look.
    if not (allow_dry_run and body.get("dry_run") is True):
        _blocks = marker.get("inline_sass_blocks")
        if isinstance(_blocks, bool) or not isinstance(_blocks, int):
            _blocks = pending_inline_sass_blocks(cfg, name)
        if _blocks > 0:
            # `retry_after_patch`: a converted request waits for the build and its
            # inline-SASS apply (serve/patch_wait.py).
            return None, (409, {
                "ok": False, "stage": "phase_a_twin", "name": name,
                "retry_after_patch": True,
                "error": f"the outstanding build for {name!r} carries __sass__ blocks, so its "
                         "phase-A cubin is the marker twin (not runnable).  Its runnable form "
                         "lands with the upgrade's inline-SASS apply — wait for verified, then "
                         f"{what} plainly"})
    # where the marker says phase A wrote it, within the build's own directory: a tree build
    # (a project target's) writes it under its main source's
    own = os.path.join(cfg.workdir, name)
    src = marker.get("phase_a_cubin")
    if not (isinstance(src, str)
            and os.path.realpath(src).startswith(os.path.realpath(own) + os.sep)):
        src = os.path.join(own, "phase_a.orig.cubin")
    if not os.path.isfile(src):
        return None, _phase_a_gone(name, f"the phase-A build for {name!r} left no cubin on disk — "
                                         f"re-{what} without 'phase_a'")
    # A pending-window op runs on its own #run lane, so nothing serializes it
    # against phase B replacing this file: the bytes are read once and proven to be
    # the marked build's, and everything downstream reads the private copy.
    return _phase_a_snapshot(cfg, name, src, marker.get("token"))


def _early_result_deliverable(cfg, name: str, token: str,
                              payload: dict) -> Optional[Tuple[int, dict]]:
    """May a filed early-run result go to its collector? None means yes.

    While the marker names `token` the run is the outstanding build's own; once the upgrade lands,
    only if the bytes (or code image) it ran are the artifact of record's."""
    marker = phased.read_pending(cfg.workdir, name)
    if isinstance(marker, dict) and marker.get("token") == token:
        return None
    ran = payload.get("cubin_sha256") if isinstance(payload, dict) else None
    code = (payload.get("early_run") or {}).get("code_sha") if isinstance(payload, dict) else None
    cub = _find_cubin(cfg, name)
    if cub and os.path.isfile(cub):
        try:
            with open(cub, "rb") as f:
                if isinstance(ran, str) and hashlib.sha256(f.read()).hexdigest() == ran:
                    return None
        except OSError:
            pass
        # the same program: a verified split differs only in its line tables
        try:
            from ... import sassflow
            if isinstance(code, str) and sassflow._nondebug_sha(cub) == code:
                return None
        except Exception:
            pass
    return _phase_a_gone(name, "the build this early run belonged to is no longer the outstanding "
                               f"one for {name!r}, and its bytes are not the artifact of record — "
                               "re-run without 'phase_a'")


def _inline_sass_store_path(cfg, name):
    from ..inline_sass_build import inline_sass_manifest_path
    return inline_sass_manifest_path(cfg.workdir, name)


def pending_inline_sass_blocks(cfg, name) -> int:
    """The pending build's __sass__ block count if its marker is silent: staged store, then live.

    A missing file counts 0; any other read failure counts as blocks, so the twin refuses."""
    from ..inline_sass_build import inline_sass_staged_path
    for path in (inline_sass_staged_path(cfg.workdir, name), _inline_sass_store_path(cfg, name)):
        try:
            man = _read_json(path)
            if isinstance(man, dict) and "inline_sass" in man:
                man = man["inline_sass"]
            return int((man or {}).get("blocks") or 0)
        except FileNotFoundError:
            continue
        except Exception:
            return 1
    return 0

def _store_is_this_build(cfg, name, store: dict) -> bool:
    """Is the live manifest store the build of the artifact's cubin, by its cubin_sha256 stamp?

    An unstamped or leftover store says nothing about this cubin: counted, it
    refused an ordinary kernel's edits and runs as a marker twin."""
    stamp = store.get("cubin_sha256")
    if not isinstance(stamp, str) or len(stamp) != 64:
        return False
    have = _base_cubin_sha(cfg, name)
    return have is not None and have == stamp.lower()


def _base_cubin_sha(cfg, name) -> Optional[str]:
    """sha256 of the artifact's base cubin or None (rsi_core.identity.digest keeps it by full
    stat)."""
    from rsi_core import identity
    try:
        base = _find_cubin(cfg, name)
        if base is None:
            return None
        return identity.digest(base)
    except (AttributeError, OSError):
        return None


def _judge_base(cfg, name) -> Tuple[str, Optional[str]]:
    """(generation, sha): is the base cubin on disk the one the artifact was built with?

    "finished": it is (or neither records nor has one); sha is the record. "unfinished": a build
    swapped its cubin and was cut off before its artifact landed; sha None. "unknown": no readable
    artifact, or one older than the record; sha is the cubin on disk."""
    try:
        facts = _artifact_facts(cfg.data_dir, name, cfg.workdir)
    except Exception:
        facts = None
    if not facts or not facts.get("cubin_recorded"):
        return "unknown", _base_cubin_sha(cfg, name)
    want = facts.get("cubin_sha256")
    have = _base_cubin_sha(cfg, name)
    if want is None:
        try:
            present = _find_cubin(cfg, name) is not None
        except AttributeError:
            return "unknown", None
        return ("unfinished", None) if present else ("finished", None)
    if isinstance(want, str) and have is not None and have == want.lower():
        return "finished", have
    return "unfinished", None


def _build_generation(cfg, name) -> str:
    return _judge_base(cfg, name)[0]


def unfinished_build_refusal(cfg, name, pid=0):
    """(409, refusal) when the base cubin is known not to be the artifact's build; else None."""
    if _build_generation(cfg, name) != "unfinished":
        return None
    return _unfinished_payload(name, pid)


def _unfinished_payload(name, pid):
    # the action first: the verdict line shows only the first sentence
    return 409, {
        "ok": False, "stage": "request", "code": "build_unfinished",
        "name": name, "patch_id": pid,
        "error": (f"The last build of {name!r} did not finish; rebuild the kernel, then run it. "
                  "The cubin on disk is not the one its artifact was built with, and it may be an "
                  "inline SASS marker twin, which faults the GPU."),
    }


_REBUILT_WORDS = {"run": ("run", "run it"), "profile": ("profile", "profile it"),
                  "ktime": ("timing run", "time it"), "sass_trace": ("trace", "trace it"),
                  "trace": ("trace", "trace it")}


def _rebuilt_payload(name, pid, verb="run"):
    noun, again = _REBUILT_WORDS.get(verb, _REBUILT_WORDS["run"])
    return 409, {
        "ok": False, "stage": "request", "code": "build_unfinished",
        "name": name, "patch_id": pid,
        "error": (f"The kernel was rebuilt while this {noun} started; {again} again. The cubin on "
                  f"disk is no longer the one this {noun} was checked against, and it may be an "
                  "inline SASS marker twin, which faults the GPU."),
    }


def _dry_run_arch_refusal(args_spec, sides):
    """The dispatch's arch gate for a dry run -> (words, stage, side) or None.

    `sides` is [(side, bytes_or_None)] in batch order. None bytes are a cubin the
    run refuses first for another reason, so then there is no arch refusal at all."""
    from ...mcp_result import cubin_sm_arch, dispatch_arch_refusal
    if any(data is None for _side, data in sides):
        return None
    for side, data in sides:
        hit = dispatch_arch_refusal(args_spec, cubin_sm_arch(bytes(data[:64])))
        if hit is not None:
            return hit + (side,)
    return None


def judged_base_bytes(path, judged, name, pid=0, *, verb="run"):
    """(bytes, None) when the base cubin, read once, hashes to `judged`; else (None, refusal).

    Builds lock only against builds, so another process can swap in its cubin
    (maybe a marker twin) between the gate's read and the dispatch's."""
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError:  # replaced or removed since: fail closed
        data = None
    if judged is None or data is None or hashlib.sha256(data).hexdigest() != judged:
        return None, _rebuilt_payload(name, pid, verb)
    return data, None


def recorded_cubin_bytes(path, recorded, name, pid, *, verb="run", ref=None):
    """(bytes, None) when a patch or frozen-ref cubin hashes to its record; else (None, refusal).

    A file replaced between verification and dispatch would run unverified bytes
    under a verified record. A record with no sha refuses too."""
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError:
        data = None
    if isinstance(recorded, str) and len(recorded) == 64 and data is not None \
            and hashlib.sha256(data).hexdigest() == recorded.lower():
        return data, None
    noun = _REBUILT_WORDS.get(verb, _REBUILT_WORDS["run"])[0]
    if ref is not None:
        return None, (409, {
            "ok": False, "stage": "resolve", "code": "reference_changed",
            "name": name, "patch_id": pid,
            "error": (f"Re-pin the reference: the frozen cubin of {ref!r} on disk is not the one "
                      f"its snapshot names, so this {noun} did not start.")})
    return None, (409, {
        "ok": False, "stage": "verification", "code": "patch_cubin_changed",
        "name": name, "patch_id": pid,
        "error": (f"Re-apply the edit of p{pid}: its cubin on disk is not the one its record names "
                  f"and its verification judged, so this {noun} did not start.")})


def _swapped_staged_blocks(cfg, name) -> int:
    """Block count of a build cut off after its cubin swap and before its store promotion, else 0.

    The prepass writes the staged store before nvcc and the promotion removes it after the swap, so
    a staged store older than the cubin belongs to the build that wrote it (unreadable: 1, fail
    closed). Read from mtimes: equal stamps fail closed, a clock stepped back would not."""
    from ..inline_sass_build import inline_sass_staged_path
    staged = inline_sass_staged_path(cfg.workdir, name)
    try:
        base = _find_cubin(cfg, name)
    except AttributeError:
        base = None
    try:
        if base is None or os.stat(staged).st_mtime_ns > os.stat(base).st_mtime_ns:
            return 0
        man = _read_json(staged)
    except FileNotFoundError:
        return 0
    except Exception:
        return 1
    if isinstance(man, dict) and "inline_sass" in man:
        man = man["inline_sass"]
    try:
        n = int((man or {}).get("blocks") or 0)
    except (AttributeError, TypeError, ValueError):
        return 1
    return max(n, 0)


def inline_sass_block_count(cfg, name) -> int:
    """How many __sass__ blocks this build carries.

    The artifact is the authority, the live store (only when it is this build's) the fallback; with
    neither, a build cut off between its cubin swap and store promotion still counts."""
    try:
        n = _artifact_facts(cfg.data_dir, name, cfg.workdir)["blocks"]
    except Exception:
        n = None
    if n is not None and n > 0:
        return n
    try:
        doc = _read_json(_inline_sass_store_path(cfg, name))
    except Exception:
        doc = None
    if not isinstance(doc, dict) or not _store_is_this_build(cfg, name, doc):
        # No store of this cubin. A finished artifact consumed its own staged store, so
        # one here is a later build's that never swapped.
        if _build_generation(cfg, name) == "finished":
            return 0
        return _swapped_staged_blocks(cfg, name)
    blob = doc.get("inline_sass") if "inline_sass" in doc else doc
    if not isinstance(blob, dict):
        return 0
    try:
        return max(int(blob.get("blocks") or 0), 0)
    except (TypeError, ValueError):
        return 0


def inline_sass_compiled_out(cfg, name) -> int:
    """The build's ``compiled_out`` count, which is set only when every one of its __sass__
    blocks compiled out (inline_sass_build.mark_compiled_out). Such a build counts 0 blocks and
    runs as a plain build, although its source still holds the blocks. 0 when no block compiled
    out, when only some did, or when the artifact cannot be read."""
    try:
        return max(_artifact_facts(cfg.data_dir, name, cfg.workdir)["compiled_out"] or 0, 0)
    except Exception:
        return 0


# The one patch kind that replaces the marker loops with real rows; every other
# kind over the twin is still a twin.
_INLINE_SASS_KIND = "inline-sass"


def _stack_top(pj) -> Optional[int]:
    """The patch id on top of the stack when its record exists, else None. revert_to empties the
    stack but keeps the records, so a record off the stack is never the top."""
    if not isinstance(pj, dict):
        return None
    stack = pj.get("stack") if isinstance(pj.get("stack"), list) else []
    if not stack:
        return None
    top = stack[-1]
    if isinstance(top, dict):
        top = top.get("patch_id", top.get("id"))
    try:
        pid = int(top)
    except (TypeError, ValueError):
        return None
    return pid if isinstance((pj.get("patches") or {}).get(str(pid)), dict) else None


def active_patch_id(pj) -> Optional[int]:
    """The stack top when it is an inline-SASS apply, else None. A hand edit over the twin is still
    a twin."""
    pid = _stack_top(pj)
    if pid is None or pj["patches"][str(pid)].get("kind") != _INLINE_SASS_KIND:
        return None
    return pid


def promoted_patch_id(pj) -> Optional[int]:
    """What an absent patch_id runs on a marker-twin build: the active apply, or the edit on top of
    it when every patch from that edit down to the apply passed or waits on its verification. So a
    person who edited the apply runs the cubin the panes show, and never the twin. An edit of the
    twin itself (no apply beneath it) and an edit over a failed patch are never promoted."""
    pid = active_patch_id(pj)
    if pid is not None:
        return pid
    pid = _stack_top(pj)
    if pid is None:
        return None
    from ..edit_base import _chain_runnable, _runnable, apply_under
    aid = apply_under(pj, pid)
    if aid is None or not _runnable(pj["patches"].get(str(aid))) or not _chain_runnable(pj, pid, aid):
        return None
    return pid


def _promotion_note(name: str, pid: int, raw_pid) -> Optional[str]:
    """Reply sentence when an absent patch_id ran the active patch, else None."""
    if pid == 0 or raw_pid is not None:
        return None
    return (f"no patch_id was sent, and patch 0 of {name!r} is the inline-SASS marker twin, "
            f"which cannot run: this ran patch {pid}, the active patch (the inline-SASS apply or "
            f"an edit of it). To run the plain-CUDA meaning of the blocks beside it, run "
            f"{{compare: true, ref: \"ref\"}}: "
            f"each build pins their else bodies as ref:{name} when every block has one")


def _runs(name, pj, body, pid) -> bool:
    """Would a run of p``pid`` for ``body``'s function pass the patch gates? The apply under it and
    every edit down to it passed or wait on their verification, and that apply patched the function."""
    from ..edit_base import _chain_runnable, _runnable, apply_under
    aid = apply_under(pj, pid) if pid else None
    return (aid is not None and _runnable((pj.get("patches") or {}).get(str(aid)))
            and _chain_runnable(pj, pid, aid) and _unpatched_function_refusal(name, pj, body, pid) is None)


def _inline_sass_twin_refusal(cfg, name, pj, body=None, pending=0, blocks=0):
    """(code, payload) naming the right cubin when patch 0 of `name` is a marker twin, else None.
    ``pending``: the blocks of a build whose phase B is outstanding, whose p0 will be the twin."""
    # The artifact is the authority (``blocks``: its count, when the caller has read it): the store
    # is dropped when a cubin swap succeeds but its promotion fails, exactly when p0 is the twin.
    blocks = pending or blocks or inline_sass_block_count(cfg, name)
    if blocks <= 0:
        return None
    body = body if isinstance(body, dict) else {}
    stack = pj.get("stack") if isinstance(pj.get("stack"), list) else []
    active = (stack[-1] if stack else None) or pj.get("active_patch")
    # The action first: the verdict line shows the first sentence. Name only what a
    # run takes; API callers get API routes, a person the UI's words.
    from ..edit_base import runnable_instead
    api = not str(getattr(cfg, "actor", "") or "").startswith("human:")
    # a patch is named only if a run of it is accepted (_runs): never one whose (or whose
    # ancestor's) verification failed, nor an apply that left the run's function unpatched
    runs = _runs(name, pj, body, active)
    instead = not runs and runnable_instead(pj, _covering_apply(pj, body.get("function")))
    if pending:
        fix = "send no patch_id, which waits for this build and runs its inline SASS apply"
    elif runs:
        fix = f"run p{active} (patch_id {active}, the active patch) instead"
    elif instead:
        fix = f"run {instead} instead"
    elif api:
        fix = ("POST /api/inline_sass to patch the blocks in first -- until "
               "then this build has no runnable cubin")
    else:
        fix = ("rebuild the kernel so its blocks are patched in -- until "
               "then this build has no runnable cubin")
    return 409, {
        "ok": False, "stage": "request", "code": "marker_twin_not_runnable",
        "name": name, "patch_id": 0, "blocks": blocks,
        # a route that runs is the fix a door's plain message gives (inline_sass_errors.diagnostics)
        **({"hint": fix[:1].upper() + fix[1:] + "."} if pending or runs or instead else {}),
        "error": (f"patch 0 of {name!r} is the inline-SASS MARKER TWIN, not a runnable kernel: "
                  f"{fix}. Its {blocks} __sass__ block(s) are compiled to marker loops whose "
                  "shared-memory stores are deliberately misaligned so ptxas materialises the "
                  "binder registers, and dispatching it faults the GPU."),
    }


def pending_twin_refusal(name, blocks):
    """The refusal of an explicit patch_id 0 while a build with ``blocks`` __sass__ blocks is in
    phase B: that build's p0 is the marker twin."""
    return _inline_sass_twin_refusal(None, name, {}, pending=blocks)


def _compare_twin_refusal(refusal, name, pj, body, pid, applied):
    """The marker-twin refusal of a compare whose patch ``applied`` is an inline SASS apply (or an edit
    of one): compare's side 0 would be the pre-pass marker twin. It names that cause, echoes the
    patch_id sent and names the run of ``applied`` alone, which is accepted (_runs); when
    ``applied`` is refused itself, ``refusal``, the plain one, names what runs. It names no compare
    against a reference, which may still be refused (fix round 6, ruling 1: the pin may be the marker
    twin itself, or the plan or a pinned predicate may refuse it), but says that side 0 is the original
    only because no 'ref' was sent. The MCP run description and help say how 'ref' compares."""
    code_, payload = refusal
    if not _runs(name, pj, body, applied):
        return code_, dict(payload, patch_id=pid, compare=True)
    return code_, dict(
        payload, patch_id=pid, compare=True,
        error=(f"'compare' with no 'ref' runs the original cubin as side 0, and for this inline SASS build "
               f"that is the pre-pass marker twin, which cannot run, so p{applied} was not compared: run it "
               f"alone without compare. The twin's {payload.get('blocks')} __sass__ block(s) are "
               "marker loops whose deliberately misaligned shared stores fault the GPU."),
        hint=f"Run p{applied} alone, without compare")


def resolve_marker_twin_pid(cfg, name, pj, body, pid, *, allow_dry_run=False):
    """The run/profile/ktime marker-twin rule -> (pid, refusal): the active apply or the runnable edit on top
    of it (promoted_patch_id), or refuse."""
    pid, refusal, _judged = gate_base(cfg, name, pj, body, pid, allow_dry_run=allow_dry_run)
    return pid, refusal


def gate_base(cfg, name, pj, body, pid, *, allow_dry_run=False, promote=True, pending=None):
    """resolve_marker_twin_pid plus the base cubin its verdict is about -> (pid, refusal, judged).

    `judged` is asked before the twin rule reads anything; a surface that ships the
    base cubin reads it once through judged_base_bytes, held to that sha. None on
    a refusal, the dry-run allowance, or no cubin. `pending`: the facts of the
    patch a _pending_cubin run is about to become."""
    if allow_dry_run and body.get("dry_run") is True:
        return pid, None, None
    generation, judged = _judge_base(cfg, name)
    if generation == "unfinished":
        return pid, _unfinished_payload(name, pid), None
    if pending is not None:
        refusal = (_pending_twin_rule(cfg, name, pj, body, pending)
                   or _pending_base_rule(cfg, name, pj, pending, judged))
    else:
        pid, refusal = _twin_rule(cfg, name, pj, body, pid, promote=promote)
    return pid, refusal, None if refusal is not None else judged


# the facts a _pending_cubin run carries about the patch its bytes will become
#: ``sass_defines``: what the pending apply's #NAME rows bound (docs/PLAN_DEFINES.md §4)
PENDING_PATCH_KEYS = frozenset({"kind", "based_on", "base_sha256", "sass_defines"})


def _pending_base_rule(cfg, name, pj, facts, judged):
    """The rest of a _pending_cubin run's gate -> refusal or None.

    The parent runs only as a saved run of its child would (its verification gate,
    ancestors included), and the bytes were made from one base (`base_sha256`):
    another serve that replaced it since would lend its own source and ABI."""
    facts = facts if isinstance(facts, dict) else {}
    parent, want = facts.get("based_on"), facts.get("base_sha256")
    if isinstance(parent, int) and not isinstance(parent, bool) and parent > 0:
        from ..patches import _verification_gate
        rec = (pj.get("patches") or {}).get(str(parent))
        gate = _verification_gate(cfg, name, rec, parent, action="run")
        if gate is not None:
            code_, payload = gate
            return code_, dict(payload, error=(
                f"the pending edit builds on p{parent}, which a run may not "
                "execute: " + str(payload.get("error") or "")))
        have, what = (rec or {}).get("sha256"), f"p{parent}"
    else:
        have, what = judged, "the build's base cubin"
    if want is not None and have != want:
        return 409, {
            "ok": False, "stage": "request", "code": "pending_base_moved",
            "name": name,
            "error": (f"the pending bytes were made from {what} {str(want)[:12]}…, and it is now "
                      f"{str(have or 'missing')[:12]}… (another build or edit replaced it while "
                      "this one was being made): the launch would read the new build's source and "
                      "arguments for the old bytes, so nothing ran; redo the edit")}
    return None


def _pending_twin_rule(cfg, name, pj, body, facts):
    """The marker-twin rule for a _pending_cubin run -> refusal or None.

    The bytes are judged as the patch they are about to become, never by the saved stack: the run
    starts while the apply is still being saved. An inline-SASS apply is runnable, as is an edit on
    one; a pending compare against the original still puts the twin on side 0 (a pinned `ref` replaces
    it, as in _twin_rule), and unknown facts on a twin build refuse.
    """
    if (blocks := inline_sass_block_count(cfg, name)) <= 0:
        return None
    twin_side0 = body.get("compare") and body.get("ref") is None
    kind = facts.get("kind") if isinstance(facts, dict) else None
    parent = facts.get("based_on") if isinstance(facts, dict) else None
    from ..edit_base import INLINE_SASS_KIND, apply_under
    if kind == INLINE_SASS_KIND and not twin_side0:
        return None
    if isinstance(parent, int) and not isinstance(parent, bool) and parent > 0 \
            and apply_under(pj, parent) is not None and not twin_side0:
        # an edit on a function-scoped apply keeps the other kernels' marker loops
        return _unpatched_function_refusal(name, pj, body, parent)
    refusal = _inline_sass_twin_refusal(cfg, name, pj, body, blocks=blocks)
    if refusal is None:
        return None
    code_, payload = refusal
    payload = dict(payload)
    if twin_side0:
        payload["error"] = (
            "'compare' would run the ORIGINAL cubin as side 0, and for an inline-SASS build that "
            "is the pre-pass marker twin, not a runnable program -- run the new patch alone (no "
            "'compare'), then compare it against a pinned reference ('ref'). "
            + str(payload.get("error") or ""))
        return code_, payload
    payload["error"] = (
        "the pending bytes are not known to build on an inline SASS apply "
        f"(kind {kind!r}, based on {parent!r}), so they may still carry "
        "the marker twin's loops. " + str(payload.get("error") or ""))
    return code_, payload


def _covering_apply(pj, fn) -> Optional[int]:
    """The newest runnable inline SASS apply that left no marker loops in ``fn``
    (edit_base.left_unpatched): a whole-file one, one scoped to ``fn``, or any with no ``fn``."""
    from ..edit_base import INLINE_SASS_KIND, _runnable, left_unpatched, scope_of
    recs = pj.get("patches") or {}
    for key in sorted((k for k in recs if str(k).isdigit()), key=int, reverse=True):
        rec = recs[key]
        if (isinstance(rec, dict) and rec.get("kind") == INLINE_SASS_KIND and _runnable(rec)
                and not left_unpatched(*scope_of(rec), fn)[0]):
            return int(key)
    return None


def _unpatched_function_refusal(name, pj, body, pid):
    """409 when the run's function is one the inline SASS apply under ``pid`` left as marker loops.

    A function-scoped apply patches only its own function (docs/INLINE_SASS.md: one scheduling
    mode and one force set per build), so every other kernel's blocks stay the twin's faulting
    marker loops in its cubin and in every edit on it. Else None."""
    fn = body.get("function") if isinstance(body, dict) else None
    if not isinstance(fn, str) or not fn:
        return None                     # the run refuses a missing function by itself
    from ..edit_base import apply_under, left_unpatched, scope_of
    aid = apply_under(pj, pid)
    recs = pj.get("patches") or {}
    scoped, left = scope_of(recs.get(str(aid)) if aid is not None else None)
    hit, blocks = left_unpatched(scoped, left, fn)
    if not hit:
        return None
    instead = _covering_apply(pj, fn)
    what = ("its __sass__ blocks are" if blocks is None else
            f"its __sass__ block{'s' if len(blocks) != 1 else ''} "
            f"{', '.join(map(str, blocks))} {'are' if len(blocks) != 1 else 'is'}")
    known = ("" if left is not None else
             f" (p{aid} was recorded before applies named the kernels they leave, so "
             f"{fn} may hold blocks)")
    fix = (f"Run p{instead} (patch_id {instead}), an inline SASS apply that patched {fn}, or "
           if instead is not None else "Patch it first: ")
    fix += (f"inline_sass {{name: {name!r}, function: {fn!r}}} patches it alone, and "
            f"inline_sass {{name: {name!r}}} with no function patches every kernel; each also needs "
            f"expect, the working that state {{name: {name!r}}} returns, as it is.")
    return 409, {
        "ok": False, "stage": "request", "code": "inline_sass_function_unpatched",
        "name": name, "patch_id": pid, "apply": aid, "function": fn,
        "patched_function": scoped,
        **({"unpatched_blocks": blocks} if blocks is not None else {}),
        "error": (f"p{aid} is an inline SASS apply scoped to {scoped}: it patched only "
                  f"{scoped}'s blocks, so in {fn} {what} still the marker loop the pre-pass "
                  "compiled, whose misaligned shared stores fault the GPU. Nothing ran"
                  f"{known}. " + fix)}


def _twin_rule(cfg, name, pj, body, pid, *, promote=True):
    """The marker-twin half of :func:`gate_base`: ``(pid, refusal)``."""
    if pid != 0:
        # A patch built on the twin keeps its faulting marker loops. build_blocks reads
        # the big artifact document only after a cheap signal says blocks may exist.
        from ..edit_base import apply_under, build_blocks, runnable_instead
        if apply_under(pj, pid) is None:
            blocks = build_blocks(cfg, name, pj)
            if blocks > 0:
                instead = runnable_instead(pj, _covering_apply(pj, body.get("function")))
                fix = (f"Run {instead}." if instead else
                       "Rebuild the kernel so its blocks are patched in.")
                return pid, (409, {
                    "ok": False, "stage": "request",
                    "code": "marker_twin_not_runnable", "name": name,
                    "patch_id": pid, "blocks": blocks,
                    "error": (f"p{pid} was built on the inline SASS marker twin (p0), not on an "
                              "inline SASS apply: it keeps the twin's marker loops, whose "
                              f"misaligned stores fault the GPU, and none of the build's {blocks} "
                              "__sass__ block(s). "
                              + fix)})
        # A function the apply left as marker loops refuses first, so the compare refusal below
        # names a patch that really changes this function. A compare against the original puts
        # the twin on side 0; a pinned `ref` replaces side 0.
        unpatched = _unpatched_function_refusal(name, pj, body, pid)
        if unpatched is None and body.get("compare") and body.get("ref") is None:
            refusal = _inline_sass_twin_refusal(cfg, name, pj, body)
            if refusal is not None:
                return pid, _compare_twin_refusal(refusal, name, pj, body, pid, pid)
        return pid, unpatched
    if (blocks := inline_sass_block_count(cfg, name)) <= 0:
        return pid, None
    # A compare against the original puts the twin on side 0. A reference replaces side 0 with
    # its own frozen cubin, so an absent patch_id then means the active apply, as for a plain
    # run; a malformed ref refuses as the twin here and later with its 400.
    ref = body.get("ref")
    twin_side0 = body.get("compare") and ref is None
    bad_ref = ref is not None and not (isinstance(ref, str) and ref)
    active = promoted_patch_id(pj)
    # The twin never runs: an absent patch_id on an inline-SASS build means the active apply, or the
    # runnable edit of it on top (the reply's patch_id says which ran); promote=False pins the version. An
    # explicit 0 names the cubin the compiler made, which here is the twin: it refuses and never
    # waits, so a run believed to be the original never measures a patch, unless no apply that
    # patched the function runs, when the active apply's own refusal answers, as on main.
    if active is not None and promote and not twin_side0 and not bad_ref and (
            body.get("patch_id") is None or _covering_apply(pj, body.get("function")) is None):
        return active, _unpatched_function_refusal(name, pj, body, active)
    refusal = _inline_sass_twin_refusal(cfg, name, pj, body, blocks=blocks)
    if refusal is None:
        return pid, None
    if twin_side0 and active is not None:
        return pid, (_unpatched_function_refusal(name, pj, body, active)
                     or _compare_twin_refusal(refusal, name, pj, body, pid, active))
    if twin_side0 or bad_ref or body.get("patch_id") is not None:
        return pid, refusal
    # Nothing runnable yet: the dispatcher waits for a patch in flight (serve/patch_wait.py).
    code_, payload = refusal
    return pid, (code_, dict(payload, retry_after_patch=True))
