"""The shared GPU's queue as one person sees it, and their cancel of a row of their own.

``queue_client`` is the one rule for who the caller is in KernelBox's queue. The listing
(``for_viewer``, for the page's status, its GPU queue read and the MCP ``status`` tool) and the
cancel both use it, so a Cancel shows exactly where a cancel would go as the row's owner.

KernelBox names a row ``mine`` when it came from the caller's token, and from the caller's
sub-client when the call names one. The serve reads that queue as its own token
(status.py ``gpu_queue_status``), so on a serve that sends each person as a sub-client every
person's row reads as ``mine`` there, each with its client as a tag: ``for_viewer`` keeps
``mine`` and ``cancellable`` for the rows of this viewer's own sub-client only, and drops the
tags. A person's own serve against a storeless KernelBox reads the queue as that person instead
(status.py ``_gpu_queue_refresh``), so KernelBox names their own rows by their client.

``gpu_queue_cancel`` proxies KernelBox's tool of that name as the person's own client, so
KernelBox's own ownership test decides, and a row of anyone else is refused there and left alone.
"""
from __future__ import annotations

import hashlib
from typing import Optional, Tuple

from .. import kbox_client

GPU_QUEUE_CANCEL_KEYS = frozenset({"id"})


def client_tag(client: str) -> str:
    """KernelBox's tag of a sub-client id, the only form in which gpu_queue shows a client other
    than the caller's own (studio/kernelbox/python/kernelbox/mcp/gpu_queue.py ``client_tag``;
    KernelScope never imports kernelbox, so it is restated here and must change with it)."""
    raw = b"kbox-client-tag\0" + client.encode("utf-8", "replace")
    return hashlib.sha256(raw).hexdigest()[:16]


def queue_client(actor, private_workspace: bool = False,
                 reader: Optional[str] = None) -> Optional[str]:
    """Who ``actor`` is in KernelBox's GPU queue, the one rule for both the listing and the cancel:
    their own client id (principal.kbox_client_id) on a serve that sends each person as a
    sub-client of its token (op_worker.per_person_ids), else None, so no row is theirs, no Cancel
    shows and a cancel is refused. KernelBox has the last word: the listing counts only where its
    gpu_queue reply says the token keeps sub-clients apart (``for_viewer``), and the cancel
    requires a sub-client it keeps apart (``require_subclient``). A personal workspace is one
    person's own serve: against a storeless KernelBox all its operations go as that person's one
    client id, which is theirs here too. The listing takes it as the id the serve read the queue
    as (``reader``, status.py gpu_queue_reader), so no request waits on KernelBox, and the cancel
    as private_remote.storeless_client."""
    from .principal import kbox_client_id, person_of
    if person_of(actor) is None or actor == "human:public":
        return None
    if private_workspace:
        if reader is not None:
            return reader or None
        from .private_remote import storeless_client
        return storeless_client()
    from .op_worker import per_person_ids
    return kbox_client_id(actor) if per_person_ids() else None


def gpu_owner(handler) -> bool:
    """Whether this request's viewer hears of a stuck KernelBox worker (``gpu_recovering`` here and
    /api/status ``stuck_gpu_workers``): the owner the front door signs, or the loopback human of a
    serve with one human only (principal.one_person) that is no person's own serve. It is not
    the console link's ``viewer.owner``: a serve with no front door has no console
    (webui/ownerlink.js)."""
    from .principal import one_person
    actor, srv = handler._request_actor(), handler.server
    return actor == "human:owner" or (
        actor == "human:local" and getattr(srv, "person", None) is None and one_person(srv))


def sees_layout(handler) -> bool:
    """Whether this request's viewer reads the install's layout in a status, settings or boundary answer
    (status.for_person: its folders and the KernelBox addresses): the owner (gpu_owner) or an admin
    (principal.resolve_role), on any serve but a person's own, whose layout is the owner's state folder."""
    from .principal import resolve_role
    return not _private(handler) and (gpu_owner(handler) or resolve_role(handler._request_actor()) == "admin")


def for_viewer(q, actor, private_workspace: bool = False, reader: Optional[str] = None,
               owner: bool = False) -> dict:
    """``q`` (status.py's gpu_queue block) as this viewer sees it: ``mine`` and ``cancellable``
    hold only on rows of their own client (``queue_client``), ``cancellable`` where KernelBox says
    a cancel by the row's owner would stop it (``stoppable``), and only where KernelBox says the
    token keeps its sub-clients apart (``subclients: true``; an older KernelBox says nothing, so
    no row is anyone's). The copy keeps only what a viewer reads, because the slim MCP status has
    a byte budget: ``cancellable`` only where true, and no ``stoppable``, tag or ``subclients``.
    ``gpu_recovering`` (killed workers that have not exited) is the owner's alone (``owner``,
    gpu_owner): a person hears only the refusal of the run it holds back."""
    if not isinstance(q, dict):
        return q
    if not owner and "gpu_recovering" in q:
        q = {k: v for k, v in q.items() if k != "gpu_recovering"}
    if not isinstance(q.get("entries"), list):
        return q
    cid = queue_client(actor, private_workspace, reader) if q.get("subclients") is True else None
    tag = client_tag(cid) if cid else None

    def seen(e):
        # the serve reads the queue as its token, so a person's row shows its client as a tag; a
        # person's own serve reads it as that person, so their rows show their client itself
        own = cid is not None and bool(e.get("mine")) and (
            e.get("client") == cid or e.get("client_tag") == tag)
        out = {k: v for k, v in e.items()
               if k not in ("client", "client_tag", "stoppable", "cancellable")}
        out["mine"] = own
        if own and e.get("stoppable") is True:
            out["cancellable"] = True
        return out
    out = {k: v for k, v in q.items() if k != "subclients"}
    out["entries"] = [seen(e) if isinstance(e, dict) else e for e in q["entries"]]
    return out


def _private(handler) -> bool:
    return bool(getattr(handler.server, "personal_client", lambda: False)())


def _reader(handler) -> str:
    return getattr(handler.server, "gpu_queue_reader", lambda: "")()


def viewer_client(handler) -> Optional[str]:
    """``queue_client`` of this request's viewer, where KernelBox's last queue reply says it keeps
    the serve's sub-clients apart (as ``for_viewer`` requires), else None."""
    q = handler.server.gpu_queue_status()
    if not (isinstance(q, dict) and q.get("subclients") is True):
        return None
    return queue_client(handler._request_actor(), _private(handler), _reader(handler))


def _seen_by_viewer(handler, q):
    """``for_viewer``'s queue, plus ``line``: this viewer's own requests waiting for a place in the GPU line for
    all people (server.line_waits), which KernelBox has no row for yet, each with the cancel id that stops it."""
    actor = handler._request_actor()
    out = for_viewer(q, actor, _private(handler), _reader(handler), owner=gpu_owner(handler))
    line = getattr(handler.server, "line_waits", lambda _actor: [])(actor)
    return dict(out, line=line) if line and isinstance(out, dict) else out


#: A killed KernelBox worker alive this long past its SIGKILL is stuck (kernelbox
#: _undead_workers._UNDEAD_ALARM_S, restated, since KernelScope never imports kernelbox)
STUCK_GPU_WORKER_S = 60.0


def stuck_gpu_workers(q) -> Optional[dict]:
    """The owner's alarm, from KernelBox's gpu_queue reply: its ``gpu_recovering`` once the oldest
    killed worker that has not exited has lived STUCK_GPU_WORKER_S past its SIGKILL, else None.
    ``count`` is every killed worker still alive then, as gpu_queue counts them."""
    rec = q.get("gpu_recovering") if isinstance(q, dict) else None
    longest = rec.get("longest_s") if isinstance(rec, dict) else None
    if not isinstance(longest, (int, float)) or longest < STUCK_GPU_WORKER_S:
        return None
    return {"count": rec.get("killed_workers_alive"), "longest_s": longest}


def viewer_status(handler) -> dict:
    """GET /api/status as this request's viewer sees it: the serve's status with its GPU queue
    narrowed by ``for_viewer`` and its lanes by ``lanes_seen_by``, for the page and the MCP ``status``
    tool alike. The serve's view is the signed caller's (``_door_actor``), whose role decides the
    own-GPU block; the settings it may change are the request's principal's, as the save reads it. The
    install's folders and KernelBox addresses are the owner's and admins' alone (sees_layout)."""
    from .status import for_person, lanes_seen_by, shared_session_settings
    payload = handler.server.status(handler._door_actor())
    if not getattr(handler.server, "personal_client", lambda: False)():   # it names a person's own
        keys = shared_session_settings(handler.server, handler._request_actor())
        if keys is not None:
            payload["session_settings"] = keys
    if "gpu_queue" in payload:
        payload["gpu_queue"] = _seen_by_viewer(handler, payload["gpu_queue"])
    if "lanes" in payload:
        payload["lanes"] = lanes_seen_by(handler.server, payload["lanes"], handler._request_actor())
    return payload if sees_layout(handler) else for_person(payload)


def viewer_queue(handler) -> dict:
    """GET /api/gpu_queue: the serve's boundary and its GPU queue as this viewer sees it, the same
    two answers /api/status gives (``execution.default_boundary`` and ``gpu_queue``) without building
    the rest of the status, which held the interpreter for 100 to 150 ms a read on a store of 435
    kernels. The page's GPU popover reads it every 3 s (webui/boundary.js liveTick)."""
    return {"ok": True, "schema": "lineinfo-split/gpu-queue@1",
            "default_boundary": handler.server.default_boundary,
            "gpu_queue": _seen_by_viewer(handler, handler.server.gpu_queue_status())}


def _op_gpu_queue_cancel(cfg, body: dict) -> Tuple[int, dict]:
    """Cancel one of the caller's own GPU queue rows, waiting or running, by its KernelBox id."""
    row_id = body.get("id")
    if isinstance(row_id, bool) or not isinstance(row_id, int):
        return 400, {"ok": False, "stage": "validate", "code": "bad_id",
                     "error": "id must be the integer id of a GPU queue row"}
    if getattr(cfg, "page_gpu", False):
        return 409, {"ok": False, "stage": "validate", "code": "own_gpu",
                     "error": "Your own Modal GPU keeps no shared queue to cancel from here."}
    actor, private = getattr(cfg, "actor", None), getattr(cfg, "private_workspace", False)
    cid = queue_client(actor, private)
    if cid is None:
        from .principal import person_of
        why = (NO_IDENTITY if person_of(actor) is None else
               NO_OWNER if private or actor == "human:public" else NO_PER_PERSON_IDS)
        return 403, {"ok": False, "stage": "validate", "code": "no_owner", "error": why}
    from rsi_core import mcp as _mcp
    from .principal import fair_key_of
    try:
        # the person's own client; a call that keep_open=False sends keeps no session, so no
        # registry of clients is needed. KernelBox refuses unless it keeps that client apart.
        with _mcp.user_client(cid, fair_key_of(cfg.actor)[1]), \
                _mcp.using(getattr(cfg, "boundary", None)):
            reply = _mcp.call("gpu_queue_cancel", {"id": row_id, "require_subclient": True},
                              timeout_s=15.0, keep_open=False)
    except kbox_client.KboxMcpError as exc:
        out = exc.to_payload()
        # an older KernelBox has no such tool, or no require_subclient: it fails closed
        if out.get("stage") == "mcp-tool" and any(w in str(exc).lower()
                                                  for w in ("unknown tool", "unknown argument")):
            out.update(code="cancel_not_offered",
                       error="This GPU server cannot cancel a queued run yet. Wait for it to "
                             "finish.")
        return 200, out
    if not isinstance(reply, dict):
        return 200, {"ok": False, "stage": "kernelbox-mcp", "code": "bad_reply",
                     "error": "gpu_queue_cancel returned a non-object reply"}
    if reply.get("cancelled") is True:
        return 200, {"ok": True, "stage": "gpu_queue_cancel", "id": row_id,
                     "cancelled": True, "state_was": reply.get("state_was"),
                     "freed": reply.get("freed"),
                     **({} if reply.get("freed") is not False else {"note": STOPPING})}
    return 200, {"ok": False, "stage": "gpu_queue_cancel", "id": row_id,
                 "code": reply.get("code") or "not_cancelled",
                 "error": _plain(reply.get("code"), reply.get("error"))}


#: A cancel whose stop has not taken hold yet (KernelBox's ``freed: false``), in a person's words.
STOPPING = ("It is stopping, and it counts as one of your GPU runs until its work has ended.")

#: KernelBox's refusal words name its tools; a person reads these instead.
NO_OWNER = "This server cannot tell your runs from other people's, so it cannot cancel one."
#: no_owner when the caller is nobody (principal.person_of), such as a loopback agent on a serve
#: behind a gateway: its GPU jobs go out as the serve's own, so none of them is its to cancel.
NO_IDENTITY = "A loopback agent without an identity cannot cancel a queued or running GPU job."
#: no_owner when the serve sends every caller as one KernelBox client (op_worker.per_person_ids).
NO_PER_PERSON_IDS = ("This server sends every caller's GPU jobs as one KernelBox client, so it "
                     "cannot tell your runs from other people's and cannot cancel one.")

_PLAIN = {
    "unknown_id": "This run is no longer in the queue as yours, so nothing was cancelled.",
    "no_subclient": NO_OWNER,
    "not_cancellable": "This run cannot be cancelled from here. Wait for it to finish.",
    "not_stoppable": ("This run cannot be stopped part way, so it keeps running. Its slot frees "
                      "when it finishes."),
}


def _plain(code: Optional[str], error: Optional[str]) -> str:
    return _PLAIN.get(code or "") or error or "The run was not cancelled."
