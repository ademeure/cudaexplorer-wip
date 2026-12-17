"""A phase-A run's record, held beside its artifact until its build's verify lands.

A run of the outstanding phase-A build (the early run, a fast-mode run the dispatcher converted, an
HTTP ``sassrun {phase_a: true}``) has no version id yet, because the build gets one only when its
phase B commits. The run still gets its ``run_id`` when it runs, and its .h5 export is written
under that id. Its run record and bench-ledger rows wait in
``<workdir>/<name>/.phase_a_run.<run_id>.json``, keyed by the build's token. The upgrade that
commits the build (``recompile_persist._finish``) writes the token's verdict and stores every held
run of that token, with the version id the commit made, when the proof passed. A failed proof, a
superseded build or a phase B that did not land stores nothing and leaves a tombstone that says
why, so ``runs {run_id}`` can answer in words for a day (``STALE_S``).

The run can finish before or after phase B lands, so both sides take one flock per artifact
(``.phase_a_runs.lock``), and nothing is filed, stored or dropped without it. A run that finishes
after the verdict stores itself at once; an upgrade that lands after the run stores what is held.
The upgrade writes a ``landing`` verdict before it clears the pending marker, so a reader never
sees a token with neither a marker nor a verdict while the build commits; a ``landing`` older than
``LANDING_STALE_S`` is a commit that died part way. A reader (``runs {run_id}``) stores a held
record whose verdict landed if nothing did yet, and each step of a store is skipped when it is
already done, so a store cut off part way is finished, not repeated. Only an upgrade that held
the build decides it failed: a serve sharing the workdir without the parked build proves nothing.
Record and verdict files are read without following links and must name their own run or token.
"""
from __future__ import annotations

import contextlib
import glob
import json
import os
import re
import time
from types import SimpleNamespace
from typing import Optional, Tuple

from rsi_core.io import atomic_write_json, is_temp_name, locked

from . import phased
from .validate import _artifact_dir, _sanitize_name

SCHEMA = "lineinfo-split/phase-a-run@1"
HELD_PREFIX = ".phase_a_run."           # <artifact dir>/.phase_a_run.<run_id>.json
VERDICT_PREFIX = ".phase_a_verdict."    # <artifact dir>/.phase_a_verdict.<token>.json
LOCK_BASENAME = ".phase_a_runs.lock"
# tombstones, verdicts and the records of builds that will never land go after a day
STALE_S = 86400.0
# a commit writes its final verdict seconds after "landing"; one this old died part way (the
# bulk op tier kills a worker at 300 s)
LANDING_STALE_S = 900.0

# a build token's verdict
VERIFIED = "verified"            # committed, and the identity proof passed: its runs are stored
PROOF_FAILED = "proof_failed"    # committed with verified: false: its runs are not
SUPERSEDED = "superseded"        # a newer build (or an edit outside the request) replaced it
VERIFY_FAILED = "verify_failed"  # phase B did not land: an error, a cancel, a lost build context
LANDING = "landing"              # committing now; the final verdict follows
_FINAL = (VERIFIED, PROOF_FAILED, SUPERSEDED, VERIFY_FAILED)

# a held run's state
HELD, STORED, NOT_STORED = "held", "stored", "not_stored"

_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_RUN_ID_RE = re.compile(r"^rn_[0-9A-Za-z]{1,125}$")


def _valid(token, run_id=None) -> bool:
    return (isinstance(token, str) and bool(_TOKEN_RE.match(token))
            and (run_id is None or (isinstance(run_id, str) and bool(_RUN_ID_RE.match(run_id)))))


def _dir(workdir: str, name: str) -> Optional[str]:
    d, err = _artifact_dir(workdir, _sanitize_name(name))
    return None if err is not None else d


def _held_path(d: str, run_id: str) -> str:
    return os.path.join(d, HELD_PREFIX + run_id + ".json")


def _verdict_path(d: str, token: str) -> str:
    return os.path.join(d, VERDICT_PREFIX + token + ".json")


@contextlib.contextmanager
def _locked(d: str):
    """Hold the artifact's flock, across threads and serves sharing a workdir -> True, or False
    when it cannot be taken (a planted link, an unwritable directory). Without it nothing is
    filed, stored or dropped: two unlocked stores of one run would append its bench rows twice."""
    with contextlib.ExitStack() as held:
        ok = False
        with contextlib.suppress(OSError):
            held.enter_context(locked(os.path.join(d, LOCK_BASENAME).removesuffix(".lock"),
                                      mkdir=False))
            ok = True
        yield ok


def _read(path: str) -> Optional[dict]:
    """A record or verdict file, never through a link: a planted one could name another build's
    verdict."""
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        with os.fdopen(fd) as f:
            rec = json.load(f)
        return rec if isinstance(rec, dict) else None
    except (OSError, ValueError):
        return None


def _verdict(d: str, token) -> Optional[dict]:
    """``token``'s verdict, or None; a file that names another token is none."""
    if not _valid(token):
        return None
    v = _read(_verdict_path(d, token))
    return v if isinstance(v, dict) and v.get("token") == token else None


def committed(workdir: str, name: str, token) -> Optional[dict]:
    """``token``'s verdict when its build committed (verified or proof_failed), else None. It only
    reads: an artifact directory that does not exist is not made, and a linked one is none."""
    d = os.path.join(workdir, _sanitize_name(name))
    if not _valid(token) or os.path.islink(d) or not os.path.isdir(d):
        return None
    v = _verdict(d, token)
    return v if v is not None and v.get("outcome") in (VERIFIED, PROOF_FAILED) else None


def _held(path: str, run_id: Optional[str] = None) -> Optional[dict]:
    """A held record or its tombstone, or None; a file that names another run is none."""
    rec = _read(path)
    if not isinstance(rec, dict) or not _valid(rec.get("token"), rec.get("run_id")):
        return None
    want = run_id or os.path.basename(path)[len(HELD_PREFIX):-len(".json")]
    return rec if rec.get("run_id") == want else None


def _write(path: str, rec: dict) -> bool:
    # no fsync: a run record, written per run on the save path
    try:
        atomic_write_json(path, rec, create_mode=0o600, fsync=False)
        return True
    except (OSError, TypeError, ValueError):
        return False


def _live_token(workdir: str, name: str) -> Optional[str]:
    tok = (phased.read_pending(workdir, _sanitize_name(name)) or {}).get("token")
    return tok if isinstance(tok, str) and tok else None


def _lasts(path: str, live: Optional[str], now: float) -> bool:
    """Whether :func:`_sweep` keeps the record or verdict at ``path``: one at most STALE_S old, or
    a held record of the build still outstanding however old it is (a manual verify can wait for
    days). Raises OSError when the file is gone."""
    if now - os.path.getmtime(path) <= STALE_S:
        return True
    if live is None or not os.path.basename(path).startswith(HELD_PREFIX):
        return False
    rec = _read(path) or {}
    return rec.get("state") == HELD and rec.get("token") == live


def _sweep(d: str, live: Optional[str]) -> None:
    """Drop tombstones, verdicts and held records older than STALE_S, except what :func:`_lasts`
    keeps."""
    now = time.time()
    try:
        names = os.listdir(d)
    except OSError:
        return
    for fn in names:
        p = os.path.join(d, fn)
        if fn.startswith(("." + HELD_PREFIX, "." + VERDICT_PREFIX)) and is_temp_name(fn):
            # a killed writer's temp file (_write)
            with contextlib.suppress(OSError):
                if now - os.path.getmtime(p) > STALE_S:
                    os.unlink(p)
            continue
        if not (fn.endswith(".json") and fn.startswith((HELD_PREFIX, VERDICT_PREFIX))):
            continue
        try:
            if not _lasts(p, live, now):
                os.unlink(p)
        except OSError:
            pass


def held_runs(workdir: str, name: str, run_ids) -> set:
    """Those of ``run_ids``, runs of kernel ``name``, that a held record still waits to store: each
    one whose held record :func:`_sweep` keeps, because its build may still land, and each whose
    record cannot be read, which keeps its run rather than guess. It reads one path per run,
    without the artifact's lock, because a record leaves the held state only once its run is
    stored, or for good."""
    d = os.path.join(workdir, _sanitize_name(name))
    found = [(rid, _held_path(d, rid)) for rid in run_ids
             if isinstance(rid, str) and _RUN_ID_RE.match(rid)]
    found = [(rid, p) for rid, p in found if os.path.lexists(p)]
    if not found:
        return set()
    live, now, out = _live_token(workdir, name), time.time(), set()
    for rid, p in found:
        rec = _held(p, rid)
        try:
            if rec is None or (rec.get("state") == HELD and _lasts(p, live, now)):
                out.add(rid)
        except OSError:
            out.add(rid)
    return out


def _decide(rec: dict, verdict: Optional[dict]):
    """``("store", version_id)``, ``("drop", reason, why)``, or None while the verdict is not
    final."""
    outcome = (verdict or {}).get("outcome")
    if outcome not in _FINAL:
        return None
    if outcome == VERIFIED:
        return "store", verdict.get("version_id")
    why = verdict.get("why") if isinstance(verdict.get("why"), str) else None
    if outcome == PROOF_FAILED:
        # the upgrade's own rule (recompile_persist._voided_actions): only the early run of the
        # original, whose code image is the persisted cubin's, stands; it is still not stored
        stood = bool(rec.get("early") and rec.get("code_sha")
                     and rec.get("code_sha") == verdict.get("code_sha"))
        return "drop", "proof_failed" if stood else "voided", None
    return "drop", "superseded" if outcome == SUPERSEDED else "verify_failed", why


def _tombstone(rec: dict, **fields) -> dict:
    keep = {k: rec.get(k) for k in ("schema", "run_id", "token", "name", "t", "function")}
    return dict(keep, settled_at=time.time(), **fields)


def _store(cfg, rec: dict, version_id: Optional[str]) -> dict:
    """Write the held run's record, bench rows, .h5 and power payloads -> its STORED
    tombstone. Raises when the
    run index cannot be written, so the record stays held and a later settle retries.

    ``version_id`` is the commit's own, None when its version snapshot failed: never the alias,
    which then still names the previous build. Each step is skipped when it is already done, so a
    store cut off part way is finished by the next one, not repeated."""
    from .ledger_ops import _append_entries, load_bench_ledger
    from .run.records import attach_run_payload, persist_run_record, run_row_persisted
    name, rid = rec["name"], rec["run_id"]
    if not run_row_persisted(cfg, rid):
        record = dict(rec.get("record") or {}, version_id=version_id)
        # the actor who ran it, not the one whose upgrade stored it
        who = SimpleNamespace(data_dir=cfg.data_dir, actor=rec.get("actor") or "unknown")
        persist_run_record(who, record, run_id=rid, created_ns=_held_ns(rec))
    # persist_run_record keeps the record's KernelBox URLs as digests, and so are its bench rows',
    # which a record held from before the digests still names (saved_endpoint.py)
    from .. import saved_endpoint
    rows = [saved_endpoint.saved(dict(e, version_id=version_id)) for e in (rec.get("ledger") or [])
            if isinstance(e, dict)]
    with contextlib.suppress(Exception):         # advisory, as /api/sassrun's ledger write is
        have = any(isinstance(e, dict) and e.get("run_id") == rid
                   for e in load_bench_ledger(cfg.workdir, name)["entries"])
        if rows and not have:
            _append_entries(cfg.workdir, name, rows)
    rel = rec.get("h5")
    full = os.path.join(os.path.realpath(cfg.workdir), rel) if isinstance(rel, str) else None
    # only the export this run wrote, and not through a link planted while it waited: the run's
    # payload takes whatever file the path names
    if full and rel == f"{name}/runs/{rid}.h5" and os.path.realpath(full) == full:
        with contextlib.suppress(Exception):     # a store cut off after this step has no file left
            attach_run_payload(cfg, rid, name, "h5", rel)
    # the run's power payloads (serve/power_store.py), which waited for its row as the .h5 did
    with contextlib.suppress(Exception):
        from .power_store import mirror
        mirror(cfg, rid, name)
    return _tombstone(rec, state=STORED, version_id=version_id)


def _held_ns(rec: dict) -> Optional[int]:
    """The held run's own time: the op's clock when it was held, else (a record held before this
    was kept) the hold's wall time."""
    ns = rec.get("created_ns")
    if isinstance(ns, int) and not isinstance(ns, bool) and ns > 0:
        return ns
    t = rec.get("t")
    return int(t * 1e9) if isinstance(t, (int, float)) and not isinstance(t, bool) and t > 0 \
        else None


def _settle_one(cfg, d: str, path: str, rec: dict, decision) -> dict:
    # the settle finishes a commit's held run, which a reader may come to first: housekeeping,
    # never the reader's edit of the kernel (serve/kernel_marks.py)
    from ..items import written
    with written.housekeeping():
        return _settle_locked(cfg, path, rec, decision)


def _settle_locked(cfg, path: str, rec: dict, decision) -> dict:
    if decision[0] == "store":
        try:
            done = _store(cfg, rec, decision[1])
        except Exception:
            return rec                           # still held: the next settle or reader retries
    else:
        done = _tombstone(rec, state=NOT_STORED, reason=decision[1], why=decision[2])
    _write(path, done)
    return done


def hold(cfg, name: str, token, run_id: str, record: dict, ledger: list, *,
         early: bool = False, code_sha: Optional[str] = None,
         h5: Optional[str] = None) -> dict:
    """File a phase-A run's record under its build's token -> its state (``held``, ``stored`` or
    ``not_stored``, with ``version_id`` or ``reason``), or ``state: "unheld"`` and ``why`` when it
    could not be filed. Stores it at once when the token's verdict already landed."""
    if not _valid(token, run_id):
        return {"state": "unheld", "why": "the run's build token or id is not one this serve mints"}
    d = _dir(cfg.workdir, name)
    if d is None:
        return {"state": "unheld", "why": "the artifact directory is not usable"}
    from .. import items
    # the run's own time, its retention clock, which the verify that later stores it must not
    # renew
    created_ns = items.current_clock() or time.time_ns()
    # the held file is saved data too (a verify can take days): its record and bench rows name
    # the KernelBox endpoint by its digest, as they will once stored (saved_endpoint.py)
    from .. import saved_endpoint
    rec = {"schema": SCHEMA, "run_id": run_id, "token": token, "name": _sanitize_name(name),
           "function": record.get("function"), "state": HELD, "t": time.time(),
           "created_ns": created_ns,
           "actor": getattr(cfg, "actor", None) or "unknown", "early": bool(early),
           "code_sha": code_sha, "h5": h5, "record": saved_endpoint.saved(record),
           "ledger": saved_endpoint.saved(list(ledger or []))}
    path = _held_path(d, run_id)
    with _locked(d) as locked:
        if not locked:
            return {"state": "unheld", "why": "the artifact's phase-A run lock could not be taken"}
        _sweep(d, _live_token(cfg.workdir, name))
        verdict = _verdict(d, token)
        decision = _decide(rec, verdict)
        if decision is not None:
            rec = _settle_one(cfg, d, path, rec, decision)
            if rec.get("state") != HELD:
                return state_of(rec)
        if not _write(path, rec):
            return {"state": "unheld", "why": "the held record could not be written"}
        # what runs {run_id} would answer now: a build superseded while the run was on the GPU
        # will never store it, and the reply says so
        return _waiting(cfg, rec, verdict)


def _waiting(cfg, rec: dict, verdict: Optional[dict]) -> dict:
    """The state of a held record whose verdict is not final: ``held`` while its build is still
    outstanding or committing, else ``not_stored``, because nothing can land it any more. A
    commit that began LANDING_STALE_S ago and never wrote its verdict died part way."""
    if (verdict or {}).get("outcome") == LANDING:
        t = verdict.get("t")
        if isinstance(t, (int, float)) and time.time() - t > LANDING_STALE_S:
            return state_of(dict(rec, state=NOT_STORED, reason="verify_failed",
                                 why="its build's commit began and never finished"))
        return state_of(rec)
    if _live_token(cfg.workdir, rec.get("name") or "") == rec.get("token"):
        return state_of(rec)
    # also an early run done before its own build wrote the marker: the reply that hands it over
    # leaves after the marker and asks again (refresh)
    return state_of(dict(rec, state=NOT_STORED, reason="superseded"))


def landing(workdir: str, name: str, token) -> None:
    """The commit of ``token``'s build has begun: say so before the pending marker goes."""
    if not _valid(token):
        return
    d = _dir(workdir, name)
    if d is None:
        return
    p = _verdict_path(d, token)
    with _locked(d) as locked:
        if locked and _verdict(d, token) is None:
            _write(p, {"schema": SCHEMA, "token": token, "outcome": LANDING, "t": time.time()})


def settle(cfg, name: str, token, outcome: Optional[str], *, version_id: Optional[str] = None,
           cubin_path: Optional[str] = None, why: Optional[str] = None) -> dict:
    """Record ``token``'s verdict and store or drop its held runs -> ``{"stored": [run ids],
    "not_stored": [run ids]}``. ``outcome`` None (a build of this name committed with no token,
    such as a synchronous recompile) only retires the runs of older builds.

    A commit (VERIFIED, PROOF_FAILED) always writes its verdict and retires every held run of
    another token as superseded, since a parked build cannot land after a newer one committed. A
    build that did not land writes its verdict only when the pending marker still names it or a
    run of it is held, so a stale or made-up token leaves nothing behind. The first final verdict
    of a token stands."""
    out = {"stored": [], "not_stored": []}
    d = _dir(cfg.workdir, name)
    if d is None:
        return out
    committed = outcome in (VERIFIED, PROOF_FAILED) or outcome is None
    with _locked(d) as locked:
        if not locked:
            return out                  # the held runs keep waiting; a reader cannot store them
        held = []
        for p in glob.glob(os.path.join(glob.escape(d), HELD_PREFIX + "*.json")):
            rec = _held(p)
            if rec is not None and rec.get("state") == HELD:
                held.append((p, rec))
        verdict = None
        if outcome is not None and _valid(token):
            vp = _verdict_path(d, token)
            verdict = _verdict(d, token)
            final = (verdict or {}).get("outcome") in _FINAL
            mine = any(r.get("token") == token for _p, r in held)
            if not final and (committed or mine or _live_token(cfg.workdir, name) == token):
                verdict = {"schema": SCHEMA, "token": token, "outcome": outcome,
                           "version_id": version_id, "why": why, "t": time.time()}
                if outcome == PROOF_FAILED and cubin_path:
                    try:
                        from .. import sassflow
                        verdict["code_sha"] = sassflow._nondebug_sha(cubin_path)
                    except Exception:
                        verdict["code_sha"] = None
                _write(vp, verdict)
        for p, rec in held:
            if outcome is not None and rec.get("token") == token:
                decision = _decide(rec, verdict)
            else:
                # another token: its own final verdict if a crash left one, else a commit of this
                # name superseded it
                decision = _decide(rec, _verdict(d, rec.get("token")))
                if decision is None and committed:
                    decision = ("drop", "superseded", None)
            if decision is None:
                continue
            done = _settle_one(cfg, d, p, rec, decision)
            if done.get("state") == STORED:
                out["stored"].append(rec["run_id"])
            elif done.get("state") == NOT_STORED:
                out["not_stored"].append(rec["run_id"])
        _sweep(d, _live_token(cfg.workdir, name))
    return out


def _find(workdir: str, run_id: str, name: Optional[str]) -> Optional[str]:
    """The held record's path; only in a real artifact directory, never through a planted link
    (a reader takes the lock there and may write the record)."""
    if name is not None:
        hits = [_held_path(os.path.join(workdir, _sanitize_name(name)), run_id)]
    else:
        hits = sorted(glob.glob(os.path.join(glob.escape(workdir), "*",
                                             HELD_PREFIX + run_id + ".json")))
    base = os.path.realpath(workdir)
    for p in hits:
        d = os.path.dirname(p)
        if os.path.islink(d) or os.path.islink(p) or not os.path.isfile(p) \
                or os.path.dirname(os.path.realpath(d)) != base:
            continue
        return p
    return None


def state_of(rec: dict) -> dict:
    out = {"state": rec.get("state"), "run_id": rec.get("run_id"), "name": rec.get("name")}
    for k in ("version_id", "reason", "why"):
        if rec.get(k) is not None:
            out[k] = rec[k]
    return out


def status(cfg, run_id, name: Optional[str] = None) -> Optional[dict]:
    """A phase-A run's state, or None when this serve holds no record of ``run_id``. A held record
    whose verdict landed is stored (or dropped) here; one with no final verdict reads as
    :func:`_waiting` says, without a write."""
    if not isinstance(run_id, str) or not _RUN_ID_RE.match(run_id):
        return None
    try:
        p = _find(cfg.workdir, run_id, name)
    except OSError:
        return None
    if p is None:
        return None
    d = os.path.dirname(p)
    with _locked(d) as locked:
        rec = _held(p, run_id)
        if rec is None:
            return None
        if rec.get("state") != HELD:
            return state_of(rec)
        tok = rec.get("token")
        verdict = _verdict(d, tok)
        decision = _decide(rec, verdict)
        if decision is not None and locked:
            return state_of(_settle_one(cfg, d, p, rec, decision))
        if decision is not None:
            # without the lock nothing is written: a drop is said, a store waits for a locked one
            return state_of(rec if decision[0] == "store" else _tombstone(
                rec, state=NOT_STORED, reason=decision[1], why=decision[2]))
        return _waiting(cfg, rec, verdict)


_NOT_STORED_WORDS = {
    "voided": "its build's identity proof failed, which voided it (the upgrade reply's "
              "voided_actions), so it was never stored: its numbers are not the verified build's",
    "proof_failed": "its build's identity proof failed (verified: false), so it was not stored; "
                    "the result itself was not voided, because the build of record runs the "
                    "same code it ran",
    "superseded": "a newer build of the kernel replaced its build before that build's verify "
                  "landed, so it was not stored",
    "verify_failed": "its build's split+verify did not land, so it was not stored",
}


def not_stored_words(st: dict) -> str:
    words = _NOT_STORED_WORDS.get(st.get("reason") or "", _NOT_STORED_WORDS["verify_failed"])
    why = st.get("why")
    return words + (f" ({why})" if isinstance(why, str) and why else "")


def refusal(cfg, run_id, name: Optional[str] = None) -> Optional[Tuple[int, dict]]:
    """``runs {run_id}``'s answer for a phase-A run that is not in the run index: still verifying
    (409 ``phase_a_run_verifying``), or never stored and why (404 ``phase_a_run_not_stored``).
    None when the run is stored (the index answers it) or is no phase-A run this serve holds."""
    from .validate import refuse
    st = status(cfg, run_id, name)
    if st is None or st.get("state") == STORED:
        return None
    nm = st.get("name")
    if st.get("state") == HELD:
        return refuse(409, "request", "phase_a_run_verifying",
                      f"{run_id} is a phase-A run of {nm!r} whose build is still verifying: it is "
                      "stored when the verify lands, usually within seconds; ask again then",
                      hint=f"runs {{run_id: {json.dumps(run_id)}}} again in a few seconds; the "
                           "editor's background upgrade lands the verify (recompile_upgrade "
                           "{name, upgrade_token} lands it by hand)",
                      name=nm)
    return refuse(404, "request", "phase_a_run_not_stored",
                  f"{run_id} was a phase-A run of {nm!r}: {not_stored_words(st)}",
                  hint="run the kernel again for a stored run; runs {name} lists the stored ones",
                  name=nm, reason=st.get("reason"))


def reply_fields(st: dict) -> dict:
    """What a phase-A run's reply says about its record: ``persisted``, ``persist_pending`` and
    ``persist_note``, true to the state it is in when the reply leaves."""
    rid = st.get("run_id")
    state = st.get("state")
    if state == STORED:
        return {"persisted": True, "persist_pending": False,
                "persist_note": f"phase-A run: stored as {rid} under {st.get('version_id')}, the "
                                "version its build's verify made"}
    if state == HELD:
        return {"persisted": False, "persist_pending": True,
                "persist_note": f"phase-A run: held as {rid} until its build's split+verify "
                                "lands, usually within seconds, then stored with that build's "
                                "version id (runs {run_id} answers it from then on); a failed or "
                                "superseded verify stores nothing"}
    if state == NOT_STORED:
        return {"persisted": False, "persist_pending": False,
                "persist_note": f"phase-A run: {not_stored_words(st)}"}
    return {"persisted": False, "persist_pending": False,
            "persist_note": "phase-A run: not stored",
            "persist_warning": f"the run's record could not be held for its build's verify "
                               f"({st.get('why') or 'unknown'}), so it will not be stored — "
                               "re-run after the upgrade for a stored record"}


def refresh(cfg, payload):
    """A phase-A reply handed over after its run held the record (the phase-A reply's early run, or
    one collected later) with its record's state as of now. Any reply not yet stored asks again:
    a run done before its build wrote the pending marker read its record as superseded,
    and the hand-over comes after the marker."""
    if not isinstance(payload, dict) or not payload.get("phase_a") or payload.get("persisted") is True:
        return payload
    try:
        st = status(cfg, payload.get("run_id"), payload.get("name"))
    except Exception:
        return payload
    if st is None:
        return payload
    out = dict(payload, **reply_fields(st))
    if st.get("state") == STORED:
        # the stored run's .h5 is its payload now: the reply names its reference, not the
        # scratch file it left
        with contextlib.suppress(Exception):
            from lineinfo_split.items import run_payloads
            doc = run_payloads.h5_of(cfg.data_dir, st.get("name") or payload.get("name") or "",
                                     st.get("run_id") or "")
            if doc is not None:
                out["h5_path"] = run_payloads.ref(doc)
    return out
