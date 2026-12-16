"""The retention op and its MCP refusal. The engine (the policy, ``plan``, ``apply``, the log
and the last background run) is ``lineinfo_split/retention.py``, which runs without the serve so
``lineinfo-split store retention`` does too. The serve modules read the engine through this one.
"""
from __future__ import annotations

from typing import Tuple

from ..retention import (SETTING, apply, coerce, effective, format_thin, last, load,  # noqa: F401
                         load_and_why, looser, merged, note_failure, plan, read_log, run, stored, summary,
                         _project_of)
from .validate import refuse, unknown_keys

RETENTION_KEYS = frozenset({"dry_run", "ids", "log", "target", "project", "limit", "at_most"})


# ----------------------------------------------------------------------------- the op

#: Over MCP the retention policy is never written, whatever the change, and a deleting run never starts. The serve's
#: writer of the policy, server.update_settings, refuses every write its caller does not say is a person's (a delete's
#: removal of the deleted kernels' own overrides is the one other write: kernel_delete._drop_overrides).
MCP_REFUSAL = ("over MCP the retention policy never changes and a deleting run never starts: both are a "
               "person's call in Settings · History · Retention or with `kernelscope store retention` on the box")


class PolicyRefused(Exception):
    """A settings write refused under the settings lock (server.update_settings)."""


def _op_retention(cfg, body: dict) -> Tuple[int, dict]:
    """Version retention: the policy, a dry run (what would go and why), a run now (mode on, a person only), or the deletion log."""
    err = unknown_keys(body, RETENTION_KEYS, "retention")
    if err is not None:
        return err
    for k in ("dry_run", "ids", "log"):
        if k in body and not isinstance(body[k], bool):
            return refuse(400, "request", "bad_request", f"'{k}' must be true or false")
    for k in ("target", "project"):
        if k in body and not (isinstance(body[k], str) and body[k]):
            return refuse(400, "request", "bad_request", f"'{k}' must be a name")
    at_most = body.get("at_most")
    if at_most is not None and (isinstance(at_most, bool) or not isinstance(at_most, int)
                                or at_most < 0):
        return refuse(400, "request", "bad_request",
                      "'at_most' is the number of versions the person confirmed deleting")
    limit = body.get("limit", 200)
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 5000:
        return refuse(400, "request", "bad_request", "'limit' must be 1..5000")
    pol, why = load_and_why(cfg.data_dir)
    base = {"ok": True, "stage": "done", "op": "retention", "policy": summary(pol),
            "last": None if getattr(cfg, "private_workspace", False) else last(cfg.data_dir)}
    if why:
        base["policy_error"] = why
    # the caller's workspace, its rules and usage, and a person's expiry (PERSONAL_RETENTION.md section 6)
    from .kernel_delete import _SERVE
    srv = _SERVE.get()
    report = getattr(srv, "workspace_report", None) if srv is not None else None
    rep = report() if report is not None else None
    if rep is not None:
        base["workspace"] = rep
    if body.get("target") or body.get("project"):
        tp = effective(pol, body.get("project"), body.get("target"))
        base["effective"] = {"keep_all_hours": tp["keep_all_hours"],
                             "thin": format_thin(tp["thin"]), "target": tp["target"],
                             "project": tp["project"]}
    if body.get("log"):
        base["log"] = read_log(cfg.data_dir, limit)
        return 200, base
    if "dry_run" not in body:
        return 200, base
    if body["dry_run"]:
        p = plan(cfg.data_dir, cfg.workdir, pol, target=body.get("target"),
                 project=body.get("project"), ids=bool(body.get("ids")))
        base["plan"] = {k: v for k, v in p.items() if not k.startswith("_")}
        if base["plan"].get("ids") and len(base["plan"]["ids"]) > limit:
            base["plan"]["ids_more"] = len(base["plan"]["ids"]) - limit
            base["plan"]["ids"] = base["plan"]["ids"][:limit]
        return 200, base
    actor = getattr(cfg, "actor", None) or "unknown"
    if getattr(cfg, "via_mcp", False):
        # /mcp is the agents' channel, and on a bare loopback serve it reads as human:local
        return refuse(403, "trust", "person_only", MCP_REFUSAL,
                      hint="retention {dry_run: true} shows what it would delete")
    if not str(actor).startswith("human:"):
        return refuse(403, "trust", "person_only",
                      f"only a person runs retention now; this request's principal is {actor}",
                      hint="retention {dry_run: true} shows what it would delete")
    if pol["mode"] != "on":
        return refuse(409, "retention", "mode_" + pol["mode"],
                      f"retention is in mode {pol['mode']!r}: it deletes nothing",
                      hint="set retention.mode to \"on\" in the settings (Settings · History · "
                           "Retention) once its dry run looks right")
    out = run(cfg.data_dir, cfg.workdir, apply_it=True, actor=actor, pol=pol, at_most=at_most)
    if "over_confirmed" in out:
        oc = out["over_confirmed"]
        return refuse(409, "retention", "over_confirmed",
                      f"the plan now deletes {oc['would_delete']} versions, more than the "
                      f"{oc['confirmed']} confirmed; nothing was deleted",
                      hint="look at the dry run again, then confirm its number", run=out)
    base["run"] = out
    return 200, base
