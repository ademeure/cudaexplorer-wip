"""``POST /api/workspaces``: the admin's view of retention personal's workspaces.

``workspaces {}`` lists every person's workspace with its usage, last activity and the time it
expires; ``workspaces {remove: "<pid>"}`` removes one whole at once, by the same rename expiry
uses (serve/people.py), and ``workspaces {erase: "<pid>"}`` does the same and then removes every mark the
front keeps of the person, for their own reset or delete (frontdoor.py:Door._erase); ``workspaces {prepare: "<pid>"}`` builds a new person's starting kernels
ahead of their first visit (people.py:PersonalFront.prepare); ``workspaces {hold: "<pid>"}`` stops a suspended
person's serve and keeps their workspace, its lifetime paused, until ``workspaces {release: "<pid>"}``, both the
owner console's alone (people.py:PersonalFront.hold); ``workspaces {take_down: "<link or id>"}``
removes one share link, whoever made it, with its stored build, the owner console's alone too
(person_links.py:PersonLinks.take_down). ``workspaces {ttl_hours, max_mib,
results_hours}`` sets the limits every person gets (retention.personal; the last is the
workspace upkeep's, serve/personal_upkeep.py). Only an admin, who works in the root workspace, may call it,
and the front door's owner console calls it for its people page. The listing reads one small record per person,
never anything proportional to their data.
"""
from __future__ import annotations

from typing import Tuple

from .people import person_dir_ok
from .validate import refuse, unknown_keys

WORKSPACES_KEYS = frozenset({"remove", "erase", "deleted", "keep_links", "prepare", "hold", "release", "ttl_hours",
                             "max_mib", "results_hours", "take_down"})


def _serve():
    """The serve this in-serve op runs in (kernel_delete.serving sets it around every in-serve op)."""
    from .kernel_delete import _SERVE
    return _SERVE.get()


def _op_workspaces(cfg, body: dict) -> Tuple[int, dict]:
    """Every person's workspace with its usage and last activity, and the access log of what each person used
    (person_usage.py), or one workspace removed at once (admins only)."""
    err = unknown_keys(body, WORKSPACES_KEYS, "workspaces")
    if err is not None:
        return err
    srv = _serve()
    keeper = getattr(srv, "people", None) if srv is not None else None
    if keeper is None:
        return refuse(409, "request", "retention_not_personal",
                      "this serve keeps one shared workspace, so it has no person workspaces",
                      hint="a studio whose owner chose personal workspaces keeps one per person")
    if "prepare" in body:
        pid = body["prepare"]
        if len(body) != 1 or not (isinstance(pid, str) and person_dir_ok(pid)):
            return refuse(400, "request", "bad_request",
                          "'prepare' must be a person id alone (the door's person id)")
        try:
            place = keeper.prepare(pid)
        except Exception as exc:                # noqa: BLE001 - said in words
            return refuse(409, "request", getattr(exc, "code", "prepare_refused"), str(exc))
        return 200, {"ok": True, "stage": "done", "op": "workspaces", "prepare": pid, "queued": place}
    if "take_down" in body:
        from .page_surface import owner_console
        if not owner_console(getattr(cfg, "actor", None)):
            # one share link removed, a visitor's too, is the owner's alone, from the door's console, which logs it
            return refuse(403, "request", "console_only", "take_down is the front door's, through the owner console")
        if len(body) != 1 or not isinstance(body["take_down"], str):
            return refuse(400, "request", "bad_request", "'take_down' must be a share link or its id alone")
        links = getattr(keeper, "links", None)
        if links is None:
            return refuse(409, "request", "share_links_off", "this studio keeps no share links")
        status, reply = links.take_down(body["take_down"])
        if status != 200:
            return status, reply
        return 200, {"ok": True, "stage": "done", "op": "workspaces", "taken_down": reply["link"],
                     "made_by": reply["made_by"]}
    if "hold" in body or "release" in body:
        word = "hold" if "hold" in body else "release"
        pid = body[word]
        if len(body) != 1 or not (isinstance(pid, str) and person_dir_ok(pid)):
            return refuse(400, "request", "bad_request", f"'{word}' must be a person id alone (the door's person id)")
        from .page_surface import owner_console
        if not owner_console(getattr(cfg, "actor", None)):
            # the owner's suspension of an account comes from the door's console, never an agent
            return refuse(403, "request", "console_only", f"{word} is the front door's, through the owner console")
        from .people import Unavailable
        try:
            got = keeper.hold(pid) if word == "hold" else keeper.release(pid)
        except (Unavailable, OSError) as exc:
            # a hold whose mark was written stays, even when the stop that follows fails
            return refuse(503, "request", getattr(exc, "code", f"workspace_{word}_failed"), str(exc),
                          hint=f"send {word} again")
        return 200, {"ok": True, "stage": "done", "op": "workspaces", **got}
    if "remove" in body or "erase" in body:
        erase, deleted, keep_links = "erase" in body, body.get("deleted", False), body.get("keep_links", False)
        expected = 1 + ("deleted" in body) + ("keep_links" in body)
        if (len(body) != expected or not isinstance(deleted, bool) or not isinstance(keep_links, bool)
                or (deleted and not erase) or (keep_links and not deleted)):
            return refuse(400, "request", "bad_request",
                          "remove goes alone, and erase alone, with deleted: true, or with deleted and keep_links")
        pid = body["erase" if erase else "remove"]
        from .page_surface import owner_console
        if erase and not owner_console(getattr(cfg, "actor", None)):
            # a person's own reset or delete comes from the door (frontdoor.py:Door._erase_own), never an agent
            return refuse(403, "request", "console_only", "erase is the front door's, through the owner console")
        if not (isinstance(pid, str) and person_dir_ok(pid)):
            return refuse(400, "request", "bad_request",
                          "'remove' or 'erase' must be a person id (the workspace listing's 'person')")
        got = keeper.remove(pid, erase=erase, deleted=deleted, keep_links=keep_links)
        if not got["removed"]:
            if got.get("reason") == "workspace_cleanup":
                return refuse(503, "cleanup", got["reason"], got["error"])
            if got.get("reason") == "no_workspace":
                return refuse(404, "request", "unknown_workspace",
                              f"there is no workspace for {pid}",
                              hint="workspaces {} lists every person's")
            return refuse(409, "busy", "workspace_busy",
                          f"{pid}'s workspace is in use; nothing was removed",
                          hint="try again in a moment")
        return 200, {"ok": True, "stage": "done", "op": "workspaces", "removed": pid, **({"erased": True} if erase else {})}
    if body:
        from .retention import PolicyRefused
        try:
            # a change to the retention policy, which over /mcp refuses (server.update_settings)
            srv.update_settings(retention={"personal": body},
                                retention_by_person=not getattr(cfg, "via_mcp", False))
        except PolicyRefused as exc:
            return refuse(403, "trust", "settings_principal", str(exc))     # as the settings route says it
        except ValueError as exc:
            return refuse(400, "request", "bad_request", str(exc))
    pol = srv.personal_settings()
    return 200, {"ok": True, "stage": "done", "op": "workspaces",
                 "ttl_hours": pol["ttl_hours"], "max_mib": pol["max_mib"],
                 "results_hours": pol["results_hours"],
                 "workspaces": keeper.listing(), "likely_groups": keeper.likely_listing(),
                 # whether each person's serve gets its own filesystem view and caps, which the owner's console warns of
                 "person_isolation": "required" if keeper.require_person_isolation else "off",
                 # the owner's access log, by person, a removed workspace's person's included (person_usage.py)
                 "usage": keeper.usage.rows()}
