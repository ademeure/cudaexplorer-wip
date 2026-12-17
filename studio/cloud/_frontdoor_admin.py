"""Owner console, admin API, people management, and orphan-erase mixin for frontdoor.Door."""
from __future__ import annotations

import contextlib
import json
import os
import re
import threading

import door_invites
import door_logins
import door_people
from _frontdoor_consts import (
    CODE_MAX_S,
    CODE_S,
    CSRF_HEADER,
    FORGET_CONFIRM,
    INVITE_MAX_S,
    JOIN,
    ORPHANS_CONFIRM,
    OWNER_SUBJECT,
    PAUSED_FILE,
    REMOVE_CONFIRM,
    _fd,
)
from _frontdoor_pages import CONSOLE_HEADERS, console_page
from _frontdoor_tokens import _object, _utc, audit, short_id

# What the owner's people listing hands on of each person's workspace row (the serve's workspaces op): its times, size
# and state, and never what the person works on, such as the name of the kernel they opened last
WORKSPACE_KEYS = ("person", "last_activity", "expires_at", "usage_bytes", "held", "cleanup_error")
# The serve's answers to a share link takedown that say it removed nothing; any other failure may have come after it
# did (people_ops.py's workspaces {take_down})
REMOVED_NOTHING = ("share_not_found", "share_links_off", "share_store_unreadable", "retention_not_personal",
                   "bad_request", "console_only", "workspaces_unavailable", "serve_not_ready")


class _DoorAdminMixin:
    def _console(self, who):
        if who != ("owner", ""):
            self._unread_closes()
            return self._json(403, {"error": "the console is the owner's"})
        if self._body() is None:
            return
        if self.command not in ("GET", "HEAD"):
            return self._json(405, {"error": "GET; the console changes things through "
                                             "/_kg/api/*"}, [("Allow", "GET, HEAD")])
        session = self._session()
        page = console_page(self.tokens.csrf(session) if session else "")
        return self._send(200, page, "text/html; charset=utf-8", CONSOLE_HEADERS)

    def _api(self, name: str):
        cors = self._cors()
        login_since = self._owner_since()   # read before the session is checked, so an owner code minted below ends with it
        who = self._who()
        if who != ("owner", ""):
            self._unread_closes()
            return self._json(401, {"error": "the owner token is required"}, cors)
        body = self._body()
        if body is None:
            return
        if self.tokens.bearer(self.headers.get("Authorization") or "") is None:
            # Cookie-only API calls require same-origin and CSRF except a plain GET without Origin.
            why = self._cookie_refusal()
            if why:
                return self._json(403, {"error": why}, cors)
            # The console's own calls are owner activity too. The console sends its token on every call, and only
            # a page holding the nonce form renews, because a renewal would orphan an older page's cookie-form token.
            if self.tokens.csrf_form(self._cookie(), self.headers.get(CSRF_HEADER) or "") == "nonce":
                self._slide_owner_session()
        try:
            if name == "status" and self.command == "GET":
                return self._json(200, self.hooks.status(), cors)
            if name in ("settings", "delete-saved", "delete-kernels", "starting-kernels",
                        "release") and self.command == "POST":
                try:
                    req = json.loads(body or b"{}")
                except ValueError:
                    req = None
                if not isinstance(req, dict):
                    raise ValueError("a JSON object body")
                fn = {"settings": self.hooks.update_settings, "delete-saved": self.hooks.delete_saved,
                      "delete-kernels": self.hooks.delete_kernels,
                      "starting-kernels": self.hooks.starting_kernels, "release": self.hooks.release}[name]
                return self._json(200, fn(req), cors)
            if name == "people" and self.command == "GET":
                work = self.hooks.person_workspaces({})
                rows = {r["person"]: {k: r[k] for k in WORKSPACE_KEYS if k in r} for r in work.get("workspaces", [])}
                used = work.get("usage") if isinstance(work.get("usage"), dict) else {}     # the access log
                since = self.suspended.since if self.suspended is not None else lambda pid: None
                out = {"people": [dict(p.as_json(), workspace=rows.get(p.id),
                                       **({"usage": used[p.id]} if p.id in used else {}),
                                       **({"suspended": since(p.id)} if since(p.id) is not None else {}),
                                       **({"invites": mine} if (mine := self._invites_count(p.id)) else {}))
                                  for p in self._registry().listing()]}
                if work.get("ok"):
                    out["retention"] = {k: work[k] for k in ("ttl_hours", "max_mib")}
                    out["likely_groups"] = work.get("likely_groups") or []
                    if work.get("person_isolation") in ("required", "off"):
                        out["person_isolation"] = work["person_isolation"]
                elif work.get("code") != "retention_not_personal":
                    out["workspace_error"] = {"code": work.get("code"),
                                              "error": work.get("error") or "workspaces are unavailable"}
                return self._json(200, out, cors)
            if name == "person-retention" and self.command == "POST":
                req = _object(body)
                if not req or set(req) - {"ttl_hours", "max_mib"}:
                    raise ValueError("personal retention names ttl_hours and max_mib")
                out = self.hooks.person_workspaces(req)
                return self._json(200 if out.get("ok") else 409, out, cors)
            if name == "person-remove-workspace" and self.command == "POST":
                req = _object(body)
                if set(req) != {"person", "confirm"} or req.get("confirm") != REMOVE_CONFIRM:
                    raise ValueError(f'a removal names "person" (an id) and "confirm": "{REMOVE_CONFIRM}"')
                person = self._known_person(req["person"])
                _fd().audit(f"owner action: removing the workspace of guest-{person.id} at {_utc(_fd().time.time())}")
                return self._json(200, self.hooks.remove_person_workspace(person.id), cors)
            if name == "share-takedown" and self.command == "POST":
                return self._share_takedown(_object(body), cors)
            if name == "person-forget" and self.command == "POST":
                with self.suspend_lock:              # never beside a suspension of the same person
                    done = self._forget(_object(body))
                return self._json(200, done, cors)
            if name == "person-suspend" and self.command == "POST":
                with self.suspend_lock:              # one at a time: the mark and the serve's hold move together
                    done = self._suspend(_object(body))
                return self._json(200, done, cors)
            if name == "signups":
                return self._json(200, self._signups(_object(body) if self.command == "POST" else None), cors)
            if name == "public-invite":
                return self._json(200, self._public_invite(_object(body) if self.command == "POST" else None), cors)
            if name == "person-invites" and self.command == "POST":
                return self._json(200, self._more_invites(_object(body)), cors)
            if name == "orphans":
                return self._json(200, self._orphans(_object(body) if self.command == "POST" else None), cors)
            if name == "invites" and self.command == "GET":
                return self._json(200, {"invites": self._invite_rows(),
                                        "signups": {k: v for k, v in self._signups(None).items() if k != "ok"}},
                                  cors)
            if name == "invite-revoke" and self.command == "POST":
                return self._json(200, self._revoke_invite(_object(body)), cors)
            if name == "login-code" and self.command == "POST":
                try:
                    req = json.loads(body or b"{}")
                except ValueError:
                    req = None
                invite = isinstance(req, dict) and req.get("invite", False)
                if invite not in (True, False):
                    raise ValueError("invite is true or false")
                most = INVITE_MAX_S if invite else CODE_MAX_S
                ttl = req.get("ttl_s", most if invite else CODE_S) if isinstance(req, dict) else None
                if not isinstance(ttl, int) or isinstance(ttl, bool) or not 1 <= ttl <= most:
                    raise ValueError(f"ttl_s is a whole number of seconds from 1 to {most}")
                if invite and (self.logins is None or req.get(OWNER_SUBJECT) is not None):
                    raise door_people.PeopleRefusal("invite_needs_person", "an invite makes a new person, so it "
                                                    "needs a shared studio's door (a person registry) and no owner")
                # the owner token, or the cookie _who checked: it may have expired since, but it is what let this in
                by_token = self.tokens.bearer(self.headers.get("Authorization") or "") == ("owner", "")
                by = "the owner token" if by_token else f"owner session {short_id(self._cookie())}"
                if invite and "person" not in req:
                    # every invite is a sign-up: each use makes its own person (Door._signup), and one that names a
                    # person who exists is refused by _new_person below
                    unknown = sorted(set(req) - {"ttl_s", "label", "uses", "invite"})
                    if unknown:
                        raise ValueError(f"unknown keys {unknown}: ttl_s, label, uses, invite")
                    code, uses = self._mint_signup(ttl, req)
                    _fd().audit(f"owner action: minted invite code {short_id(code)} at {_utc(_fd().time.time())} by {by}, "
                          f"expiring {_utc(int(code.split('.')[0]))} (ttl_s {ttl}) "
                          f"for {uses} sign-up{'s' if uses != 1 else ''}")
                    return self._json(200, {"code": code, "share_code": self.tokens.short_signup(code),
                                            "expires_s": ttl, "invite": True, "join": JOIN,
                                            "signup": True, "uses": uses}, cors)
                if isinstance(req, dict) and "uses" in req:
                    raise ValueError("uses goes with a sign-up invite, which names no person")
                person = self._new_person(req)
                owner = req.get(OWNER_SUBJECT) is True
                # A code that names nobody signs in the owner on a door that hands no codes to guests (Door._login).
                signs_in_owner = owner or (person is None and not self.guest_codes)
                if signs_in_owner and not by_token:
                    # An owner sign-in link outlives the page that asks for it, so only the owner token makes one, and
                    # a page of this origin acts with the owner's browser session only while it is open.
                    # The console never asks for one; the installation's open command does (open_command).
                    raise door_people.PeopleRefusal(
                        "owner_link_by_token", "An owner sign-in link is made only with the owner token: run "
                        f"{self.open_command} on the studio's machine, or sign in with the owner token in the "
                        "browser you want to sign in.", 403)
                code = self.tokens.mint_code(ttl, OWNER_SUBJECT if owner else person.id if person else None,
                                             login_since)
                whose = (f" for new person guest-{person.id}" if person
                         else " for the owner" if signs_in_owner else "")
                _fd().audit(f"owner action: minted sign-in code {short_id(code)} at {_utc(_fd().time.time())} by {by}, "
                      f"expiring {_utc(int(code.split('.')[0]))} (ttl_s {ttl})" + whose)
                out = {"code": code, "expires_s": ttl}
                if person:
                    out.update(person=person.as_json(), new_person=True)
                return self._json(200, out, cors)
        except ValueError as exc:     # a refusal; http_status 409: changed since read
            code = getattr(exc, "code", None)
            return self._json(getattr(exc, "http_status", 400),
                              {"error": str(exc), **({"code": code} if isinstance(code, str) else {})}, cors)
        return self._json(404, {"error": "no such call"}, cors)

    def _share_takedown(self, req: dict, cors):
        """The owner's removal of one share link, a visitor's too, with its stored build (POST
        /_kg/api/share-takedown {"link": "<the link or its id>"}): the serve's ``workspaces {take_down}``, which
        answers the owner console alone (person_links.py:PersonLinks.take_down). Each try is a line in the door's log,
        which names the link by its files' name and never by its token, so the log opens nothing."""
        if set(req) != {"link"} or not isinstance(req["link"], str) or len(req["link"]) > 4096:
            raise ValueError('a takedown names "link": a share link or its id')
        out = self.hooks.person_workspaces({"take_down": req["link"]})
        when = _utc(_fd().time.time())
        taken = out.get("taken_down") if out.get("ok") is True else None
        if isinstance(taken, str) and re.fullmatch(r"[0-9a-f]{12}", taken):
            made_by = "a visitor" if out.get("made_by") == "visitor" else "an account"
            _fd().audit(f"owner action: took down share link {taken} made by {made_by} at {when}")
            return self._json(200, {"ok": True, "taken_down": taken, "made_by": made_by}, cors)
        code = out.get("code")
        code = code if isinstance(code, str) and re.fullmatch(r"[a-z_]{1,40}", code) else "takedown_unavailable"
        # a serve that answered late may still have removed it (Supervisor._console_call), which a second try shows
        _fd().audit(f"owner action: a share link takedown removed nothing ({code}) at {when}" if code in REMOVED_NOTHING
                    else f"owner action: a share link takedown got no answer ({code}) at {when}, so the link may be "
                         "gone or not; asking again says which")
        error = ("no live share link has that address or id" if code == "share_not_found"
                 else str(out.get("error") or "the studio could not take the link down")[:300])
        return self._json(404 if code == "share_not_found" else 409, {"ok": False, "code": code, "error": error}, cors)

    def _registry(self) -> "door_people.People":
        if self.people is None:
            raise door_people.PeopleRefusal("no_registry", "this door keeps no person registry: only a "
                                            "shared studio's door (guest codes) names people", 404)
        return self.people

    def _known_person(self, pid) -> "door_people.Person":
        person = self._registry().get(pid)
        if person is None:
            raise door_people.PeopleRefusal(
                "unknown_person", f"no person {str(pid)[:40]!r} in this door's registry "
                                  "(GET /_kg/api/people lists them)", 404)
        return person

    def _new_person(self, req: dict) -> "door_people.Person | None":
        """The person a login-code signs in, made by this call: ``label`` is the owner's note of whom they are, and a
        body with neither ``label`` nor ``owner`` makes one with no label. ``"owner": true`` names nobody, and so does
        a door with no registry, which refuses a body that asks it for a person. No code names a person who exists,
        so whoever holds the owner token never signs in as someone and works in their workspace (the maintainer, 2026-12-08,
        "privacy & security are extremely important")."""
        if "person" in req:
            raise door_people.PeopleRefusal(
                "no_person_link", "no link signs in a person who exists, so their workspace stays theirs alone: a "
                "person who lost their sign-in starts again with a new invite", 410)
        unknown = sorted(set(req) - {"ttl_s", "label", OWNER_SUBJECT, "invite"})   # uses: _api refused it
        if unknown:
            raise ValueError(f"unknown keys {unknown}: ttl_s, label, owner, invite")
        if OWNER_SUBJECT in req:
            if req[OWNER_SUBJECT] is not True or "label" in req:
                raise door_people.PeopleRefusal("owner_and_person", '"owner": true signs in the owner, so it '
                                                                    "takes no label")
            return None
        if self.people is None:
            if "label" in req:
                self._registry()
            return None
        person = self.people.add(req.get("label", ""))
        # The link this person gets opens on built kernels: their workspace is built now, in the
        # background, rather than at the first open.
        threading.Thread(target=self._prepare_person, args=(person.id,), daemon=True,
                         name="prepare-person").start()
        return person

    @classmethod
    def _prepare_person(cls, pid: str) -> None:
        try:
            cls.hooks.prepare_person(pid)
        except Exception as exc:                    # noqa: BLE001 - the first open builds them instead
            _fd().audit(f"guest-{pid}'s starting kernels were not built ahead: {type(exc).__name__}: {exc}")

    def _suspend(self, req: dict) -> dict:
        """The owner's suspension of a person, and its end: {"person": id, "suspended": true|false}. Suspended,
        the person is signed out at their next request and refused at sign-in, their agents with them, and the
        serve is told to hold their workspace: it stops their process, keeps their data, and stops the
        workspace's lifetime, so a suspension never removes anything (people.py:PersonalFront.hold). The mark
        is written first, so a serve that does not answer leaves them signed out, and the reply says the
        workspace is not held yet. Resumed, the workspace is released first, and they stay suspended if it
        cannot be: a person let in to a held workspace would only meet refusals."""
        if set(req) != {"person", "suspended"} or not isinstance(req["suspended"], bool):
            raise ValueError('a suspension names "person" (an id) and "suspended": true or false')
        if self.suspended is None:
            raise door_people.PeopleRefusal("no_registry", "this door keeps no people to suspend", 404)
        person, suspend = self._known_person(req["person"]), req["suspended"]
        if suspend:
            since = self.suspended.set(person.id, int(_fd().time.time()))
            if self.people.get(person.id) is None:     # deleted meanwhile: nobody is left to suspend
                self.suspended.set(person.id, None)
                raise door_people.PeopleRefusal("unknown_person", "this person deleted their account", 404)
            _fd().audit(f"owner action: suspended guest-{person.id} at {_utc(_fd().time.time())}")
            self._withdraw_invites_of(person.id)
        if not suspend and self._is_suspended(person.id) and self._withdraw_invites_of(person.id):
            # an invite of theirs whose withdrawal could not be written at the suspension is withdrawn before they
            # come back, or they stay suspended, which keeps it refused
            return {"ok": False, "person": person.id, "suspended": self.suspended.since(person.id),
                    "code": "invites_unwritable", "error": "their open invites could not be withdrawn, so they stay "
                                                           "suspended; try again"}
        work = self.hooks.person_workspaces({"hold" if suspend else "release": person.id})
        held = bool(work.get("ok")) or work.get("code") == "retention_not_personal"   # no workspace of their own
        if suspend and self.people.get(person.id) is None:
            # they deleted their account while the serve was asked: no mark and no hold of nobody stays behind
            self.suspended.set(person.id, None)
            self.hooks.person_workspaces({"release": person.id})
            raise door_people.PeopleRefusal("unknown_person", "this person deleted their account", 404)
        if not suspend:
            if not held:
                return {"ok": False, "person": person.id, "suspended": self.suspended.since(person.id),
                        "code": work.get("code") or "workspace_unavailable",
                        "error": "their workspace could not be released, so they stay suspended ("
                                 f"{work.get('error') or 'the serve did not answer'}); try again"}
            try:
                since = self.suspended.set(person.id, None)
            except door_people.PeopleRefusal as exc:
                # still suspended, so the workspace is held again: released, its lifetime would run out unseen
                if not self.hooks.person_workspaces({"hold": person.id}).get("ok"):
                    raise door_people.PeopleRefusal(
                        exc.code, f"{exc} They stay suspended, but their workspace is released and will expire: "
                                  "suspend them again now", 500) from None
                raise
            _fd().audit(f"owner action: resumed guest-{person.id} at {_utc(_fd().time.time())}")
        return {"ok": True, "person": person.id, "suspended": since,
                **({} if held else {"workspace": {"code": work.get("code") or "workspace_unavailable",
                                                  "error": work.get("error") or "the serve did not answer"}})}

    def _invites_count(self, pid: str) -> "dict | None":
        """The owner's view of a person's own invites (kernelgod people), where people make any: how many they may
        make in all (``allowance``), how many made an account and how many wait."""
        if not self.person_invites or self.ledger is None:
            return None
        with self.used_lock:
            return {"allowance": self.ledger.allowance(pid, self.person_invites),
                    "used": self.ledger.row(pid)["used"],
                    "open": len(self.ledger.open_now(pid, self.invites_used, _fd().time.time()))}

    def _more_invites(self, req: dict) -> dict:
        """The owner's raise of the invites people may make (`kernelgod people --more-invites N PERSON` or
        `--everyone`): {"more": N, "person": id} adds N to one person's, {"more": N, "everyone": true} to every
        person's, now and later. It is refused where people make none (install.json person_invites 0)."""
        more = req.get("more")
        one = set(req) == {"more", "person"}
        if not (one or set(req) == {"more", "everyone"} and req["everyone"] is True) or not (
                isinstance(more, int) and not isinstance(more, bool) and 1 <= more <= door_invites.MOST):
            raise ValueError(f'a raise is {{"more": 1 to {door_invites.MOST}, "person": id}} or '
                             '{"more": N, "everyone": true}')
        if not self.person_invites or self.ledger is None:
            raise door_people.PeopleRefusal("person_invites_off", "people make no invites on this studio: rerun "
                                            "install.sh with --person-invites N first", 409)
        pid = self._known_person(req["person"]).id if one else None
        with self.used_lock:
            try:
                self.ledger.raised(pid, more, self.invites_used)
            except OSError as exc:
                raise door_people.PeopleRefusal("people_unwritable", f"the ledger of people's invites could not be "
                                                f"written ({exc.strerror}), so nothing changed", 500) from None
            out = {"ok": True, "more": more, "allowance": self.ledger.allowance(pid or "", self.person_invites)}
        _fd().audit(f"owner action: {more} more invite(s) for " + (f"guest-{pid}" if pid else "everyone")
              + f" at {_utc(_fd().time.time())}")
        return dict(out, **({"person": pid} if pid else {"everyone": True}))

    def _signups(self, req: "dict | None") -> dict:
        """Whether sign-ups are paused, with the caps and the count they are judged by (GET), and the owner's
        switch (POST {"paused": true|false}): a flag file in the door's folder, which every sign-up asks for
        (_signups_closed). It spends no invite and changes none."""
        if self.people is None:
            raise door_people.PeopleRefusal("no_registry", "this door takes no sign-ups", 404)
        flag = self.people.path.parent / PAUSED_FILE
        if req is not None:
            if set(req) != {"paused"} or not isinstance(req["paused"], bool):
                raise ValueError('the sign-ups switch takes "paused": true or false')
            try:
                if req["paused"]:
                    os.close(os.open(flag, os.O_WRONLY | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o600))
                else:
                    with contextlib.suppress(FileNotFoundError):
                        os.unlink(flag)
            except OSError as exc:
                raise door_people.PeopleRefusal("people_unwritable", f"{flag} could not be changed ({exc})",
                                               500) from None
            _fd().audit(f"owner action: sign-ups {'paused' if req['paused'] else 'resumed'} at {_utc(_fd().time.time())}")
        return {"ok": True, "paused": os.path.exists(flag), "people": self.people.count(),
                "max_people": self.max_people, "max_people_per_day": self.max_people_per_day}

    def _forget(self, req: dict) -> dict:
        """The owner's removal of a person: their entry goes first, which signs them out at once
        (_guest finds no one), then the serve is asked to remove their workspace. A workspace the
        serve does not remove expires by the lifetime rule, and the reply says why it stayed. With ``label``, the
        person is forgotten only while the registry holds them under that very label, and otherwise nobody is (409
        label_mismatch): frontdoor.py check and forget --made send their check's label, so a wrong id never forgets a
        tester."""
        if (not {"person", "confirm"} <= set(req) <= {"person", "confirm", "label"}
                or req.get("confirm") != FORGET_CONFIRM or not isinstance(req.get("label", ""), str)):
            raise ValueError(f'forgetting names "person" (an id) and "confirm": "{FORGET_CONFIRM}", and may name the '
                             'person\'s "label"')
        person = self._known_person(req["person"])
        if "label" in req and person.label != req["label"]:
            raise door_people.PeopleRefusal("label_mismatch", "that person is held under another label, so nobody "
                                            "was forgotten", 409)
        self._drop_claims(person.id)
        if self.erasing is not None:
            done = self.erasing.begin(person.id, "delete")
            self._withdraw_invites_of(person.id)      # nobody signs up on the invite of a person who is gone
            _fd().audit(f"owner action: forgot person guest-{person.id} at {_utc(_fd().time.time())}, signing them out"
                  + ("" if done["done"] else ", their workspace at the door's next pass"))
            # not ok while the workspace stays, so `kernelgod people --forget` says so
            return {"ok": done["done"], "forgot": person.as_json(),
                    **({} if done["done"] else {"code": "workspace_pending", "error": "signed out, but the "
                        f"workspace is not removed yet ({done['error']}); the door removes it within a minute"})}
        if self._is_suspended(person.id):
            # This door erases nothing itself, so nothing would try again: the serve's hold goes first, while the
            # person is still here to resume or forget. A workspace left held would never expire.
            work = self.hooks.person_workspaces({"release": person.id})
            if not (work.get("ok") or work.get("code") == "retention_not_personal"):
                raise door_people.PeopleRefusal(
                    "workspace_unavailable", "the serve did not release their held workspace "
                    f"({work.get('error') or 'no answer'}), so nothing was removed; try again", 503)
        self.people.remove(person.id)
        _fd().audit(f"owner action: forgot person guest-{person.id} at {_utc(_fd().time.time())}, signing them out")
        self._withdraw_invites_of(person.id)          # which drops their row of the ledger too
        if self.logins is not None:
            username = self.logins.username_of(person.id)
            try:
                self.logins.remove(person.id)       # their username is free again
                if username is not None:            # and whoever takes it next starts with no wrong tries
                    name = door_logins.fold(username)[:64]
                    self.name_fails.forget(name)
                    self.name_tries.forget(name)
            except door_people.PeopleRefusal as exc:
                # the row signs nobody in without its person (_password_sign_in); only the name stays taken
                _fd().audit(f"guest-{person.id}'s login was not removed: {exc}")
        if self._is_suspended(person.id):
            try:
                self.suspended.set(person.id, None)
            except ValueError as exc:                # PeopleRefusal is one
                _fd().audit(f"guest-{person.id}'s suspension was not removed: {exc}")
        try:
            workspace = self.hooks.remove_person_workspace(person.id)
        except ValueError as exc:
            code = getattr(exc, "code", None)
            workspace = {"ok": False, "error": str(exc), **({"code": code} if isinstance(code, str) else {})}
        return {"ok": True, "forgot": person.as_json(), "workspace": workspace}

    def _orphans(self, req: "dict | None") -> dict:
        """The owner's list (GET) of the workspaces whose id the registry does not hold, which an older door's
        failed forget left, and their erase (POST {"erase": [ids], "confirm": ORPHANS_CONFIRM}), each a
        delete (door_erase.py). Only ids the list still names are erased, so a person who signed up meanwhile, or
        an id typed wrong, is left alone. Never automatic: a registry moved aside makes everyone an orphan."""
        if self.erasing is None:
            raise door_people.PeopleRefusal("no_erase", "this door does not erase workspaces", 404)
        found = self.erasing.orphans()
        if found is None:
            raise door_people.PeopleRefusal("serve_not_ready", "the serve did not list its workspaces; try again "
                                                               "in a minute", 503)
        if req is None:
            return {"ok": True, "orphans": found}
        # a registry moved aside, or a second one in front of this serve, makes every live person look like an
        # orphan: then nothing is erased, and the owner puts the registry back
        # (a home whose erase is pending is no live person's either, so it does not count as one)
        homes = {h for h in self.hooks.person_homes() or [] if door_people.PERSON_ID_RE.fullmatch(h)}
        if found and (not self.people.listing() or set(found) >= homes - set(self.erasing.pending)):
            raise door_people.PeopleRefusal("every_home_orphaned", "every workspace looks like it belongs to nobody, "
                                            "which a registry moved aside would show: nothing was erased", 409)
        ids = req.get("erase")
        if set(req) != {"erase", "confirm"} or req.get("confirm") != ORPHANS_CONFIRM or not isinstance(ids, list):
            raise ValueError(f'an erase of orphans names "erase" (the listed ids) and "confirm": "{ORPHANS_CONFIRM}"')
        done = {}
        for pid in ids:
            if pid in found:
                _fd().audit(f"owner action: erasing the workspace of guest-{pid}, whom the registry does not hold, at "
                      f"{_utc(_fd().time.time())}")
                done[pid] = self.erasing.begin(pid, "delete")["done"]
        return {"ok": all(done.values()), "erased": sorted(p for p, d in done.items() if d),
                "pending": sorted(p for p, d in done.items() if not d),
                "skipped": sorted({str(p) for p in ids} - set(done))}

