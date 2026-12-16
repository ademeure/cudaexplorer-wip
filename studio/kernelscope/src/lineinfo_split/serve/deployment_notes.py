"""What a hosted deployment tells every agent, beside each MCP reply.

A deployment that restores its state from a saved copy (the Modal studio)
writes a small JSON file named by ``KSCOPE_DEPLOYMENT_NOTES_FILE``. Its
``warnings`` (the copy is over its cap or unsaved) ride every reply as
``storage_warning``; ``restart`` (container start, age of the restored state)
adds, to a refusal whose code says something named is missing, what a restart
lost and how to recreate it, unless the refusal's ``made_at`` shows the thing was
made after the restart (a run whose .h5 export is newer, serve/runs_ops.py); ``save`` (studio/cloud/app.py ``_save_facts``)
leads ``storage_warning`` when the save is behind, frozen or overdue by this
clock (~12 hours of work once never reached the copy unannounced). A hint,
never a gate: an unreadable file adds nothing.
"""
from __future__ import annotations

import calendar
import json
import logging
import os
import time

from ..statkey import stat_key, still

ENV_FILE = "KSCOPE_DEPLOYMENT_NOTES_FILE"

# (stat key, parsed notes), swapped as one tuple: serves are threaded
_cache: dict = {"entry": (None, None)}

# Refusal codes meaning "the thing you named is not here" (version, artifact,
# patch, reference pin, a plan a restart lost, a pending run's id submitted
# after the restored save). The hint keys on the code, never on words: a prose
# regex missed real refusals and matched messages quoting values. Not codes for
# things that are present after a restart (deleted during a request, integrity,
# unreadable).
MISSING_CODES = frozenset({
    "unknown_version", "unknown_artifact", "unknown_patch", "no_reference",
    "plan_not_found", "unknown_run_id", "unknown_page", "unknown_run",
    "unknown_trace", "unknown_comparison", "no_stored_trace", "no_stored_ktime",
    "cubin_missing", "no_program", "unknown_node", "unknown_project"})
# a shared "unusable" code carries its cause: the resolved plan's file is gone
MISSING_CAUSES = frozenset({"no_plan_file"})


def is_missing(payload: dict) -> bool:
    """Whether this refusal says "not here", by ``code``, ``codes`` or ``cause``, never by words."""
    codes = [payload.get("code")]
    if isinstance(payload.get("codes"), list):
        codes += payload["codes"]
    return (any(isinstance(c, str) and c in MISSING_CODES for c in codes)
            or payload.get("cause") in MISSING_CAUSES)

# an older restart is not the likely reason something is missing
_RECENT_S = 3 * 86400


# what notes() has seen, so a deployment whose file never arrives does not look
# like one with nothing to say
_seen: dict = {"unset": 0, "read": 0, "failed": 0, "last_error": None}
_announced: set = set()
log = logging.getLogger("kscope.deployment_notes")


def _announce_once(kind: str, text: str) -> None:
    if kind not in _announced:
        _announced.add(kind)
        log.warning("deployment notes: %s", text)


def state() -> dict:
    """Counts of notes reads: absent by design (not hosted), read, failed, and the last failure."""
    return {"file_set": bool(os.environ.get(ENV_FILE)), **_seen}


def notes() -> "dict | None":
    path = os.environ.get(ENV_FILE)
    if not path:
        _seen["unset"] += 1
        _announce_once("unset", f"{ENV_FILE} is not set: no storage warning or "
                       "restart hint rides these replies (not a hosted deployment)")
        return None
    try:
        key = (path, stat_key(path))
        if key[1] is None:
            raise FileNotFoundError(path)
        have_key, have = _cache["entry"]
        if have_key == key:
            return have
        with open(path) as f:
            got = json.load(f)
        got = got if isinstance(got, dict) else None
        if still(path, key[1]):
            _cache["entry"] = (key, got)
        _seen["read"] += 1
        return got
    except (OSError, ValueError, RecursionError) as exc:
        _seen["failed"] += 1
        _seen["last_error"] = f"{type(exc).__name__}: {exc}"[:200]
        _announce_once("failed", f"{ENV_FILE}={path} could not be read "
                       f"({_seen['last_error']}): no storage warning or restart hint "
                       "rides these replies until it can")
        return None


def _when(ts) -> str:
    try:
        return time.strftime("%Y-%m-%d %H:%MZ", time.gmtime(float(ts)))
    except (TypeError, ValueError, OverflowError, OSError):
        return "unknown time"


def _epoch(iso) -> "float | None":
    """A refusal's ``made_at`` (UTC, ``2026-10-17T23:04:11Z``) as seconds, or None."""
    if not isinstance(iso, str):
        return None
    try:
        return calendar.timegm(time.strptime(iso, "%Y-%m-%dT%H:%M:%SZ"))
    except (ValueError, OverflowError):
        return None


# codes for a run the serve has no record of: a re-run recreates one, not propose_version
_RUN_CODES = frozenset({"unknown_run"})


def after_restart(n: dict, payload: "dict | None" = None) -> "str | None":
    """The restart sentence for a "not here" refusal, or None. Never for a thing the refusal
    shows was made after the restart (its ``made_at``): the restart cannot have lost it."""
    r = n.get("restart")
    if not isinstance(r, dict) or not isinstance(r.get("at"), (int, float)):
        return None
    if time.time() - r["at"] > _RECENT_S:
        return None
    made = _epoch((payload or {}).get("made_at"))
    if made is not None and made >= r["at"]:
        return None
    newest = r.get("saved_copy_newest")
    asof = (f"its saved copy was as of {_when(newest)}" if isinstance(newest, (int, float))
            else "it restored its saved copy, which has no date")
    if (payload or {}).get("code") in _RUN_CODES:
        return (f"This server restarted at {_when(r['at'])} and {asof}: a run made before the "
                "restart and after that copy is gone with it (run the kernel again), but a run "
                "made after the restart was not lost to it.")
    return (f"This server restarted at {_when(r['at'])} and {asof}: a version, plan or "
            "artifact made after that, or while saving was refused, is gone. Recreate it: "
            "propose_version {name, source} builds the same source again (the same version "
            "id when the source, flags and arch are the same; a version made by a SASS "
            "edit or patch needs that edit again), the plan tool saves a plan again, and an "
            "A/B reference is pinned again from the rebuilt version.")


def _ago(seconds: float) -> str:
    s = max(0.0, seconds)
    if s < 120:
        return f"{int(s)} s"
    if s < 90 * 60:
        return f"{int(s // 60)} min"
    return f"{int(s // 3600)} h"


def _bytes(n) -> str:
    n = int(n)
    return f"{n >> 20} MB" if n >= 1 << 20 else f"{n >> 10} KB" if n >= 1 << 10 else f"{n} bytes"


def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def save_line(n: dict, warnings=(), now: "float | None" = None) -> "str | None":
    """One sentence when the save is behind or frozen, else None; a reason in ``warnings`` is not repeated."""
    f = n.get("save")
    if not isinstance(f, dict):
        return None
    now = time.time() if now is None else now
    state = f.get("state")
    reason = f.get("reason") if isinstance(f.get("reason"), str) else None
    since, after = f.get("dirty_since"), f.get("overdue_after_s")
    if state == "saving" and _num(since) and _num(after) and now - since > after:
        state, reason = "behind", f"a change from {_ago(now - since)} ago is overdue for a save"
    if state not in ("behind", "frozen"):
        return None
    good = f.get("last_good_at")
    age = (f"the last good save was {_ago(now - good)} ago" if _num(good)
           else "nothing was saved since this container started")
    files, nbytes = f.get("unsaved_files"), f.get("unsaved_bytes")
    what = (f"{files} file{'s' if files != 1 else ''}"
            + (f" ({_bytes(nbytes)})" if _num(nbytes) else "") + " not saved yet"
            if _num(files) and files else "")
    if reason and any(reason in w for w in warnings):
        reason = None
    return "; ".join(x for x in (f"Saving is {state}: {age}", what, reason) if x)


def annotate(tool: str, payload):
    """``payload`` with ``storage_warning`` and, on a "not here" refusal, the
    after-restart hint; any trouble returns ``payload`` as it came."""
    try:
        return _annotate(payload)
    except Exception:                                  # a note must not cost a reply
        return payload


def _annotate(payload):
    n = notes()
    if not n or not isinstance(payload, dict):
        return payload
    out = payload
    warns = n.get("warnings")
    warn = [w for w in (warns if isinstance(warns, list) else []) if isinstance(w, str) and w]
    try:
        line = save_line(n, warn)
    except Exception:                                  # the other notes still ride
        line = None
    if line:
        warn = [line, *warn]          # first: an outline cuts storage_warning's tail
    if warn:
        out = dict(out, storage_warning=" ".join(warn))
    if out.get("ok") is False and out.get("stage") != "done":
        # a refusal that names where the thing went (a retired patch's version) blames no restart
        said = after_restart(n, out) if is_missing(out) and not out.get("retired") else None
        if said:
            hint = out.get("hint")
            out = dict(out, hint=(f"{hint} — {said}" if isinstance(hint, str) and hint else said))
    return out
