"""POST /api/gpu_warm_stop: stop the warm GPU worker of the serve's default GPU now (docs/SETTINGS.md).

A warm Modal worker bills the serve's owner every second, and on a serve several people share it is the
pool everyone's runs go to, so one person must not be able to stop it under another's run, or keep
stopping it. The rules, in order:

- A cpu-only serve, or one with no KernelBox configured, stops nothing.
- ``force`` (stop even while runs are on the pool or wait for it) is the owner's alone
  (``stop_owner``: an admin, or the person of a serve with one person); anyone else gets
  403 ``owner_only``. The owner's stop goes to KernelBox as the serve's token itself where the serve
  knows that token's name (KSCOPE_KBOX_TOKEN_NAME), since KernelBox lets no sub-client of a token
  that keeps them apart force. Where it does not, KernelBox's ``force_not_allowed`` comes back as
  403 ``server_force_refused``, in words that say why, not as if the owner were not one.
- Anyone else's plain stop is refused with 409 ``pool_busy`` while this serve answers someone else's
  GPU request (gpu_ops.in_flight), and with 429 ``stop_rate_limited`` past STOP_RULES, the serve's
  own limit per signed-in person, which always holds. KernelBox's own check (its ``pool_busy``, from
  the pool's runners and backlog) is the last word for everyone.
- The stop goes to the pool ``GET /api/gpu_warm`` reports: the default GPU on the default boundary.
  Where the serve sends each person as a client of their own (op_worker.per_person_ids), a person's
  stop goes as theirs; elsewhere every person's stop goes as PEOPLE_CLIENT_ID, never as the serve's
  own id, which the owner's stop goes as where the serve does not know its token's name.
- KernelBox's own limit (3 stops in 10 minutes) depends on the serve's token. On an admin's token
  that keeps sub-clients apart, it is per client id, and a
  stop sent as the token itself has none, since such a call may force anyway: so the owner's stop
  is past it where KSCOPE_KBOX_TOKEN_NAME names the token. On such a token that does not keep
  sub-clients apart, every person's stop reaches KernelBox as the token itself, so KernelBox limits
  none of them and STOP_RULES, the serve's own limit, is what holds. On any other token every stop,
  the owner's too, shares the token's one allowance. Two known limits, left as they are: people
  whose client ids KernelBox folded into the token (past its SUBCLIENT_MAX) share one allowance,
  and a token named PEOPLE_CLIENT_ID makes every person's stop reach KernelBox as the token itself,
  which an admin's token does not limit. A token KernelBox lists in KBOX_MCP_STUDIO_AGENTS (a hosted
  studio's) never gets the warm pool, so its stop answers ``supported: false``.

The reply is KernelBox's, with ``boundary``, as /api/gpu_warm's is.
"""
from __future__ import annotations

import os
import sys
import threading
from rsi_core import forksafe
from typing import Optional, Tuple

from rsi_core import mcp as _mcp

from . import gpu_ops
from .principal import one_person, owns_gpu_pool, person_of, resolve_role
from .share_ops import Limits

# KernelBox's server_status capability that says it serves gpu_warm's stop. It is read as exactly true,
# not through kbox_shapes' kind table, whose contract test wants every key it checks in KernelBox's
# recorded answers.
CAPABILITY = "gpu_warm_stop"
TOO_OLD = "This server's KernelBox needs an update to stop a warm GPU."
# KernelBox's force_not_allowed on the owner's stop: the token is not one that may force, or the stop
# reached KernelBox as one of the token's people (KSCOPE_KBOX_TOKEN_NAME unset or not the token's name)
FORCE_REFUSED = ("KernelBox did not let this server stop the warm GPU while runs are on it, because the "
                 "stop did not reach it as this server's own token, so the GPU was not stopped.")
FORCE_REFUSED_HINT = ("Name this server's KernelBox token in KSCOPE_KBOX_TOKEN_NAME, and have KernelBox "
                      "list that token as an admin's.")
# A person's stops, counted only when KernelBox stopped the worker (share_ops.Limits' row shape)
STOP_RULES = (("user_10m", "3 times in any 10 minutes", 3, 600, "user"),)
LIMITS = Limits(rules=STOP_RULES)
# A person's check, stop and count happen under this lock, so two stops sent at once cannot both
# pass a limit that has room for one. Stops are rare, so holding it across the call costs nothing.
_PERSON_STOP = forksafe.fresh(threading.Lock())
# the HTTP status of each refusal KernelBox gives a stop (any other failure is 502)
_HTTP = {"pool_busy": 409, "force_not_allowed": 403, "stop_rate_limited": 429}
# The client id a person's stop goes to KernelBox as where the serve has no id of theirs
# (op_worker.person_client_id): not the serve's own, which the owner's stop goes as where the serve
# does not know its token's name. On an admin's token that keeps sub-clients apart,
# KernelBox so keys the people's stops apart from the owner's; any other token keys every stop as
# the token (module docstring).
PEOPLE_CLIENT_ID = "kscope-people"


def _refuse(status: int, code: str, error: str, **extra) -> Tuple[int, dict]:
    return status, {"ok": False, "stage": "request", "code": code, "error": error, **extra}


def stop_owner(srv, actor) -> bool:
    """Whether ``actor`` stops the warm GPU as its owner: with force, and past the limits and the
    in-flight check a person's plain stop has. principal.owns_gpu_pool without its fallback for a
    shared serve that names no admin, where any signed person may set the keep-warm window: a forced
    stop cancels everyone's runs, so on such a serve nobody is its owner."""
    return owns_gpu_pool(srv, actor) and (resolve_role(actor) == "admin" or one_person(srv))


def offer(srv, actor, status: dict) -> dict:
    """The ``stop`` block of GET /api/gpu_warm for ``actor``: whether the menu offers the stop, whether
    it offers ``force`` too, and why not in one sentence. Called inside the status call's boundary."""
    from .. import kbox_client
    if not status.get("ok"):
        return {"offered": False, "force": False,
                "why": "KernelBox did not answer, so its warm GPU cannot be stopped from here now."}
    if status.get("supported") is False:
        return {"offered": False, "force": False,
                "why": "This GPU pool keeps no warm worker, so there is nothing to stop."}
    caps = kbox_client.capabilities()
    if caps and caps.get(CAPABILITY) is not True:
        return {"offered": False, "force": False, "why": TOO_OLD}
    return {"offered": True, "force": stop_owner(srv, actor)}


def stop(handler, body) -> Tuple[int, dict]:
    """POST /api/gpu_warm_stop {"force": true|false} -> (HTTP status, reply)."""
    srv = handler.server
    actor = getattr(handler, "_actor", None) or "unknown"
    # The page posts here through its op transport (webui/buildprofile.js), which stamps the body with the page's own
    # req_id. This route is not an op, so nothing admits it or reads the id: it is dropped as first_open's route drops
    # it, and any other key is still refused.
    req = {k: v for k, v in body.items() if k != "req_id"} if isinstance(body, dict) else None
    if not isinstance(req, dict) or set(req) - {"force"} or not isinstance(req.get("force", False), bool):
        return _refuse(400, "bad_request", 'the body is {"force": true} or {"force": false}')
    force = req.get("force", False)
    if getattr(srv, "cpu_only", False):
        from .handler_api import _cpu_only_reply
        return 403, _cpu_only_reply()
    owner = stop_owner(srv, actor)
    if force and not owner:
        code, reply = _refuse(403, "owner_only", "Only this server's owner may stop the warm GPU "
                                                 "while runs are on it or wait for it.")
    elif owner:
        code, reply = _ask_kernelbox(srv, force=force, client_id=_owner_client_id())
        if reply.get("code") == "force_not_allowed":
            code, reply = _refuse(403, "server_force_refused", FORCE_REFUSED, hint=FORCE_REFUSED_HINT,
                                  boundary=reply.get("boundary"))
    else:
        with _PERSON_STOP:
            code, reply = _person_stop(srv, actor)
    _log(owner, force, reply)
    return code, reply


def _owner_client_id() -> str:
    """The client id the owner's stop goes to KernelBox as: the serve's token's own name
    (KSCOPE_KBOX_TOKEN_NAME), which KernelBox keys as the token itself, or "" (the process's own id,
    KBOX_MCP_CLIENT_ID or a hostname form) where the serve does not know it, which a token that keeps
    sub-clients apart takes for one of its people."""
    name = os.environ.get("KSCOPE_KBOX_TOKEN_NAME", "").strip()
    try:
        with _mcp.user_client(name):            # which refuses a name that is no client id
            pass
    except _mcp.KboxMcpError:
        return ""
    return name


def _person_stop(srv, actor) -> Tuple[int, dict]:
    """A plain stop by anyone but the owner: refused while this serve runs someone else's GPU work or
    past the person's limit, else KernelBox's answer, counted when it stopped the worker."""
    if gpu_ops.others_in_flight(actor):
        return _refuse(409, "pool_busy", "Someone else's GPU work is running on this server, so the "
                                         "warm GPU was not stopped.",
                       hint="Try again when it has finished.")
    who = person_of(actor) or "unknown"            # an agent counts for the person it belongs to
    with LIMITS.lock:
        hit = LIMITS.refusal(who, "")
    if hit is not None:
        words, wait_s = hit
        return _refuse(429, "stop_rate_limited", f"You may stop the warm GPU at most {words}; "
                                                 f"try again in {wait_s} s.",
                       retry_after_s=wait_s)
    from .op_worker import person_client_id
    code, reply = _ask_kernelbox(srv, force=False, client_id=person_client_id(actor) or PEOPLE_CLIENT_ID)
    if reply.get("ok") and reply.get("supported") is not False:
        with LIMITS.lock:
            LIMITS.count(who, "")
    return code, reply


def _ask_kernelbox(srv, *, force: bool, client_id: str) -> Tuple[int, dict]:
    """gpu_warm stop on the pool /api/gpu_warm reports, as ``client_id`` ("" for the serve's own)."""
    from .. import kbox_client
    # one read of the pool, so the GPU is the one on this boundary, and pinned once, so a switch
    # while this call is out cannot stop another pool (a force stop cancels the runs on it)
    pool = srv.keep_warm_pool()
    b = pool.default_boundary
    with _mcp.using(pool.boundary or _mcp.UNNAMED):
        ok, why = _mcp.configured()
        if not ok:
            why, hint = kbox_client.unconfigured_words(why)
            return 503, {"ok": False, "stage": "mcp-config", "error": why, "hint": hint, "boundary": b}
        caps = kbox_client.capabilities()
        if caps and caps.get(CAPABILITY) is not True:
            return _too_old(b)
        try:
            with _mcp.user_client(client_id):
                res = kbox_client.gpu_warm("stop", gpu_type=pool.gpu_type, posture=_mcp.posture(),
                                           force=force)
        except kbox_client.KboxMcpError as e:
            # an older KernelBox refuses the action by name (its gpu_warm_tool's ValueError)
            if e.stage == "mcp-tool" and "action must be" in str(e):
                return _too_old(b)
            return 502, {"ok": False, "stage": e.stage, "error": str(e),
                         "hint": getattr(e, "hint", None), "boundary": b}
    if not isinstance(res, dict):
        return 502, {"ok": False, "stage": "mcp-tool", "error": "gpu_warm stop gave no object",
                     "boundary": b}
    res["boundary"] = b
    return (200 if res.get("ok") else _HTTP.get(res.get("code"), 502)), res


def _too_old(boundary: Optional[str]) -> Tuple[int, dict]:
    return 501, {"ok": False, "stage": "request", "code": "kernelbox_too_old", "error": TOO_OLD,
                 "boundary": boundary}


def _log(owner: bool, force: bool, reply: dict) -> None:
    """One line per stop: the caller's role and the outcome, never who they are."""
    if reply.get("ok"):
        outcome = "stopped" if reply.get("supported") is not False else "not supported"
    else:
        outcome = str(reply.get("code") or reply.get("stage") or "failed")
    role = "owner" if owner else "person"
    print(f"[gpu_warm_stop] {role}{' force' if force else ''}: {outcome}", file=sys.stderr, flush=True)
