"""Sign-up claims, invites, and account registration mixin for frontdoor.Door."""
from __future__ import annotations

import contextlib
import hashlib
import hmac
import html
import os
import secrets
import sys
import threading
from typing import NamedTuple
from urllib.parse import urlsplit

import door_invites
import door_load
import door_logins
import door_people
import door_preview
from _frontdoor_consts import (
    CLAIM_COOKIE,
    CLAIM_GONE,
    CLAIM_KEEP_S,
    CLAIM_LOST,
    CLAIM_PAIR_HEADER,
    CLAIM_MADE,
    CLAIM_PENDING,
    CLAIM_REDEEMING,
    CLAIM_S,
    DISK_LOW,
    FOREIGN_ASK,
    INVITE_MAX_S,
    INVITE_REFUSED,
    INVITE_USES_MAX,
    INVITES,
    INVITES_USED,
    JOIN,
    KNOWN_COOKIE,
    KNOWN_S,
    KSCOPE_BASE,
    PAUSED_FILE,
    PERSON_INVITES_LIMITED,
    PERSON_MAX_S,
    PREVIEW_COOKIE,
    PUBLIC_INVITE,
    PUBLIC_INVITE_S,
    PUBLIC_INVITE_SCHEMA,
    PUBLIC_LABEL,
    SIGN_UP_AGAIN,
    SIGN_UP_LIMITED,
    SIGN_UP_TRIES,
    SIGN_UPS_FULL,
    SIGN_UPS_PAUSED,
    SIGNED_OUT_MEANWHILE,
    SUSPENDED,
    UNRECORDED_USE,
    _fd,
)
from _frontdoor_http import _digits, _length_over
from _frontdoor_pages import CLAIM_NO_PAIR, JOIN_HEADERS, JOIN_HTML
from _frontdoor_tokens import _object, _utc, _write_private_json, audit, short_id, unnamed_invite


class SignupInvite(NamedTuple):
    digest: str
    uses: int
    expires: int


class _DoorSignupMixin:
    def _claim_value(self, paired: bool = True) -> str:
        """This request's claim cookie when it holds exactly one, this door minted it less than CLAIM_S ago, and the
        request carries its pairing value (CLAIM_PAIR_HEADER, whose sha256 the claim's subject is), else ''. A
        browser keeps one __Host- cookie of a name per host, so two of them come from a client that is not a browser
        keeping the rules, and neither counts. A cookie of any other name, a plain kg_signup included, is no claim.
        With ``paired`` False the pairing value is not asked for, by what only ends a claim or drops its cookie (a
        sign-out, a sign-in's reply), which may end a planted one too."""
        found = [value for name, _, value in (part.strip().partition("=") for header in self.headers.get_all("Cookie", [])
                                              for part in header.split(";")) if name == CLAIM_COOKIE]
        if len(found) != 1 or not self.tokens.check("signup-claim", found[0]):
            return ""
        pair = self._pair_sent().encode("utf-8", "replace")
        return found[0] if not paired or (pair and hmac.compare_digest(
            hashlib.sha256(pair).hexdigest().encode(), found[0].split(".")[1].encode("utf-8", "replace"))) else ""

    def _pair_sent(self) -> str:
        """The pairing value this request carries (CLAIM_PAIR_HEADER), or '' for none: no header, an empty one, or the
        join page's marker for none (CLAIM_NO_PAIR)."""
        sent = self.headers.get(CLAIM_PAIR_HEADER) or ""
        return "" if sent == CLAIM_NO_PAIR else sent

    @staticmethod
    def _claim_digest(value: str) -> str:
        return hashlib.sha256(value.encode("utf-8", "replace")).hexdigest()

    @staticmethod
    def _claim_cookie(value: str, max_age: float) -> tuple:
        """The Set-Cookie of claim ``value``, which a browser sends back only to this host over https (__Host-, Path=/,
        which the gateway in front leaves as it is and lets no other backend set) and never with another site's
        request or to a script."""
        return ("Set-Cookie", f"{CLAIM_COOKIE}={value}; Path=/; Max-Age={max(1, int(max_age))}; HttpOnly; Secure; "
                              f"SameSite=Strict")

    def _claim_state(self, paired: bool = True) -> "str | None":
        """The state of this browser's claim (ClaimTable.state), or None when it holds none of this door's, with its
        pairing value unless ``paired`` is False (_claim_value)."""
        value = self._claim_value(paired)
        return self.claim_table.state(self._claim_digest(value)) if value else None

    def _claim_ask(self, why: str = ""):
        """The join page's ask of where this browser's sign-up stands, from a browser signed in as nobody whose claim
        signed it in to nothing, for the reason ``why`` (_redeem_claim): {"signed_in": false, "signing_up"}, with the
        claim the page's next post binds.

        The browser keeps the claim it holds, whose Set-Cookie comes again with the same value, when it made an
        account it could not sign this browser in to, because the browser came back from another network
        ("made_elsewhere", for that reason alone: the page says to sign in with the username and password); when an
        attempt of it runs, is signing a browser in, or made its account after the sign-in above looked (signing_up,
        so the page asks again); and when no attempt has bound it and it has at least CLAIM_KEEP_S
        left. So two asks of one browser never take each other's claim, and a claim whose account is made is never
        replaced. Only a browser that holds no claim of this door's with its pairing value (a claim
        planted by another origin counts as none, and the new one is set over it), a spent one or one too old gets a
        new one, with its pairing value in the answer ("pair"), when the ask's pairing header has a value and within
        the arming budget (ClaimTable.may_arm): past it the answer is a 503 to try again."""
        value = self._claim_value()
        state = self.claim_table.state(self._claim_digest(value)) if value else None
        left = int(value.split(".", 1)[0]) - _fd().time.time() if value else 0.0
        elsewhere = why == "network"
        under_way = not elsewhere and (why == "pending" or state in (CLAIM_PENDING, CLAIM_MADE, CLAIM_REDEEMING))
        answer = {"signed_in": False, "signing_up": under_way, **({"made_elsewhere": True} if elsewhere else {})}
        if elsewhere or under_way or (value and state is None and left >= CLAIM_KEEP_S):
            return self._json(200, answer, [self._claim_cookie(value, left)])
        # A new claim only for an ask whose pairing header has a value, as the join page's always does: its pairing
        # value, or the marker CLAIM_NO_PAIR while it holds none, since Safari may drop an empty
        # header. A page of another site cannot send the header: a no-cors request sets no such header, and a
        # CORS one first asks leave by a preflight, which the door refuses (405). So no claim of another site's arming
        # goes over a browser's own where the browser sends no Fetch Metadata for _foreign_origin to refuse by, as
        # Safari before 16.4.
        if self.logins is None or not self.headers.get(CLAIM_PAIR_HEADER):
            return self._json(200, answer)
        if not self.claim_table.may_arm(door_logins.network_of(self._client_addr())):
            return self._json(503, {"error": "The studio is giving out many sign-ups just now. Try again in a minute.",
                                    "code": "claims_busy", "retry": True}, [("Retry-After", "60")])
        # the new claim's pairing value goes to the page alone, which keeps it where only this origin reads it; the
        # claim carries its sha256, and the door keeps neither (CLAIM_PAIR_HEADER)
        pair = secrets.token_urlsafe(24)
        value = self.tokens.mint("signup-claim", CLAIM_S, hashlib.sha256(pair.encode()).hexdigest())
        return self._json(200, {**answer, "pair": pair}, [self._claim_cookie(value, CLAIM_S)])

    def _claim_begin(self) -> "str | None":
        """Bind this sign-up request's claim cookie to this one attempt, pending, and say its digest; None when the
        request carries neither a claim the door minted nor a pairing value, as a client other than the join page may
        not. The check and the bind are one step (ClaimTable.begin), and every refusal comes before any account is
        made, to be tried again. The claim expires CLAIM_S after the cookie was minted, which was before this request,
        so never later than CLAIM_S from now.

        The join page's post always carries the pairing value of the claim its ask armed. When no claim in the cookie
        pairs with it, something changed the cookie since (a page on another port of the host name may set the door's
        cookies), and an account made now could not sign this browser in if its reply were lost. So the post is
        refused (claim_lost), and the page asks again, which arms a new claim, and posts once
        more."""
        value = self._claim_value()
        if not value and self._pair_sent():
            raise door_people.PeopleRefusal("claim_lost", CLAIM_LOST, 409)
        if not value:
            return None
        digest = self._claim_digest(value)
        self.claim_table.begin(digest, min(int(value.split(".", 1)[0]), int(_fd().time.time()) + CLAIM_S),
                               self._address_key())
        return digest

    def _claim_person(self, digest: "str | None", pid: str) -> None:
        """Name person ``pid``, whom the attempt of claim ``digest`` has just made, on the claim before their login
        can be used: a sign-out or an erase of theirs from then on ends the claim."""
        if digest is not None:
            self.claim_table.name(digest, pid)

    def _claim_end(self, digest: "str | None", pid: str = "") -> bool:
        """The end of the attempt whose claim is ``digest``: it made person ``pid``, or nobody (''). Only a pending
        claim changes, so one that a sign-out or an erase ended while the attempt ran signs nobody in, the attempt's
        own reply included: False then (ClaimTable.end). An attempt that bound no claim says True."""
        return self.claim_table.end(digest, pid) if digest is not None else True

    def _redeem_claim(self) -> "tuple[list, str]":
        """(the reply headers that sign this browser in as the person its own sign-up made, '') when its claim cookie
        names an attempt that made one; else ([], why not), so the page is told the truth:
        "pending" and "network" as ClaimTable.reserve says them, "suspended" for a browser signed in as a suspended
        person or a claim whose person is suspended, "gone" for a claim whose person was deleted or is being erased,
        and '' for a browser that holds no claim with an account to sign in to.

        The caller has found the browser signed in as nobody. The claim is reserved before anything else, so it signs a
        browser in once, and it is checked again once the session is made, by a clock read then: a claim that a
        sign-out or an erase ended meanwhile, or that expired, gets no session issued after it. It must
        come from the network the sign-up came from, when the door is told addresses (_address_key). The reply is a
        sign-up's own: the person's cookies, the expiry of the preview and claim cookies, and the mark of a browser
        that signed in to that login (_known_cookie)."""
        value = self._claim_value()
        if not value or self.people is None:
            return [], ""
        if self._suspended_cookie():
            return [], "suspended"
        digest = self._claim_digest(value)
        row, why = self.claim_table.reserve(digest, self._address_key())
        if row is None:
            return [], why
        pid, cookies = row[3], []
        why = ("gone" if self.people.get(pid) is None or (self.erasing is not None and pid in self.erasing.pending)
               else "suspended" if self._is_suspended(pid) else "")
        try:
            if not why:
                username = self.logins.username_of(pid) if self.logins is not None else None
                cookies = self._person_cookies(pid) + (self._known_cookie(username) if username else [])
        finally:
            stands = self.claim_table.finish(digest, row)
        if not (stands and cookies):
            return [], why
        _fd().audit(f"sign-in by the claim of a finished sign-up at {_utc(_fd().time.time())}: person session guest-{pid}, "
              f"at most {PERSON_MAX_S // 86400} days")
        return cookies, ""

    def _claim_refusal(self, why: str):
        """The answer to a browser whose claim names an account it cannot be signed in to (_redeem_claim's
        "suspended" or "gone"), in words, rather than a form that would open again with none."""
        if why == "suspended":
            return self._json(403, {"error": SUSPENDED, "code": "suspended"})
        return self._json(410, {"error": CLAIM_GONE, "code": "account_gone"}, [self._gone_cookie(CLAIM_COOKIE)])

    def _drop_claims(self, pid: str, value: str = "", unbound_only: bool = False) -> None:
        """End every claim that would sign a browser in as person ``pid`` ('' for none), whether its attempt runs, is
        finished or is signing a browser in, and the claim cookie ``value`` whatever its state, or with
        ``unbound_only`` only while no attempt has bound it: a sign-out, an erase or a forget (ClaimTable.drop)."""
        self.claim_table.drop(pid, self._claim_digest(value) if value else None,
                              int(value.split(".", 1)[0]) if value else 0, unbound_only)

    def _known_browser(self, name: str) -> str:
        """The id in this request's kg_known cookie when the door signed it for the login that username
        ``name`` is now, else ''."""
        subject = self.logins.subject_of(name)
        if subject is None:
            return ""
        for part in (self.headers.get("Cookie") or "").split(";"):
            key, _, value = part.strip().partition("=")
            if key == KNOWN_COOKIE:
                return self.tokens.known_browser(value, name, subject)
        return ""

    def _known_cookie(self, username: str) -> list:
        """The header that marks this browser as one that signed in as ``username`` (Tokens.known), unless
        it is so marked already. It signs nobody in: it tells a person's own browser from a stranger's when
        wrong passwords are counted. Its path is the session cookie's, the one path the public
        gateway moves under its own prefix (studio/gateway/proxy.py), so the mark comes back there too."""
        name = door_logins.fold(username)[:64]
        subject = self.logins.subject_of(name)
        if subject is None or self._known_browser(name):
            return []
        return [("Set-Cookie", f"{KNOWN_COOKIE}={self.tokens.known(name, subject)}; Path=/; "
                               f"Max-Age={KNOWN_S}; HttpOnly; Secure; SameSite=Lax")]


    def _join(self):
        """An invite link's page (GET) and a use of it: POST {"code", "username", "password"} signs a new person
        up with a sign-up invite (_signup), and POST {"code"} signs in the person an older kind of invite names.
        On a door whose preview is public, POST {"username", "password"} with no code signs anyone up
        (_signup_open), unless its registration is "invite" (show_preview), which refuses it as a link door does, and
        the page learns which preview the door shows from JOIN_HTML's data-preview, and whether
        the door keeps passwords, so that it offers the sign-in page, from data-sign-in. A browser
        still signed in as a person goes straight in as that person, whatever the code says, so the same link
        clicked again re-enters its session; a spent code in any other browser is refused in plain words.

        The page's own GET with Accept: application/json, which it sends as it opens and just before it posts a
        sign-up, says where this browser's sign-up stands and gives it the claim for the sign-up it is about to post
        (_claim_ask). A browser that left the page while its sign-up was made is signed in as that account by this
        ask when it comes back (CLAIM_COOKIE), with the claim's pairing value, which the page's HTML GET cannot send
        and so never redeems. The ask is refused from another origin before the door reads or arms a claim: a page on
        a sibling host is same-site, so its request carries the Strict claim cookie and the browser keeps the Strict
        Set-Cookie of its answer, and without the pairing value the browser's made claim would count as none and get a
        new one armed over it."""
        if self.command != "POST":
            self._unread_closes()                      # only a POST's body is ever read here
        if self.command in ("GET", "HEAD"):
            if self.command == "GET" and "application/json" in (self.headers.get("Accept") or ""):
                if self._foreign_origin():
                    return self._json(403, {"error": FOREIGN_ASK})
                signed = bool(self._session() or self._guest())         # as the sign-in page's question (_login)
                claimed, why = ([], "") if signed else self._redeem_claim()
                if signed or claimed:
                    return self._json(200, {"signed_in": True, "signing_up": False}, claimed)
                if why in ("suspended", "gone"):
                    return self._claim_refusal(why)
                return self._claim_ask(why)
            shown = self.preview_mode if self.preview is not None else ""
            invite_only = shown == "public" and self.registration == "invite"
            # the owner's line last, escaped, so nothing in it is read as a mark of the page
            page = (JOIN_HTML.replace("@PREVIEW@", shown).replace("@SIGN_IN@", "1" if self.logins is not None else "")
                    .replace("@INVITE_ONLY@", "1" if invite_only else "")
                    .replace("@INVITE_OPENS@", self.invite_opens if shown else "signup")
                    .replace("@CONTACT@", html.escape(self.registration_contact, quote=True) if invite_only else ""))
            return self._send(200, page.encode(), "text/html; charset=utf-8", JOIN_HEADERS)
        if self.command != "POST":
            self.close_connection = True
            return self._json(405, {"error": "GET or POST"})
        if not _digits(self.headers.get("Content-Length") or "0") or \
                _length_over(self.headers.get("Content-Length") or "0", 4096):
            self.close_connection = True
            return self._json(413, {"error": "an invite body is at most 4 KB"})
        # Only the join page itself may post a code: another site's form (text/plain, which needs no preflight) or
        # fetch would otherwise sign the visitor's browser in as the attacker's person, over the owner's cookie too.
        if not self._own_page_post():
            self.close_connection = True
            return self._json(403, {"error": "an invite is used from its own page (open the link)"})
        body = self._body()
        if body is None:
            return
        try:
            req = _object(body)
        except ValueError:
            req = None
        code = req.get("code") if isinstance(req, dict) else None
        # A door whose preview is public lets anyone register, unless its registration is "invite": the join page
        # opened without an invite posts {"username", "password"} alone, and _signup_open makes the account.
        open_door = (isinstance(req, dict) and "code" not in req and self.preview is not None
                     and self.preview_mode == "public" and self.registration != "invite")
        if not open_door and (not isinstance(code, str) or len(code) > 512):
            return self._json(400, {"error": "a JSON object body with the invite's code"})
        if self.people is None or not self.guest_codes or self.people.read_only:
            return self._json(404, {"error": "this studio sends no invites"})
        if not open_door and req.get("preview") is True:
            return self._join_preview(code)
        # A browser that is already signed in never changes who it is here. A person goes straight in as
        # themselves and the code stays unused, whoever it names, so a link someone forwards cannot move them
        # into its person's workspace; the owner is refused, so the owner's session stays.
        if self._session():
            return self._json(409, {"error": "This browser is signed in as the studio's owner, so it cannot join "
                                             "as someone else. Open the invite in another browser or a private window."})
        current = self._person()
        if current:
            return self._json(200, {"ok": True, "next": KSCOPE_BASE + "/", "signed_in": True})
        if self._suspended_cookie():                   # nor does a suspended person become someone else here
            return self._json(403, {"error": SUSPENDED, "code": "suspended"})
        # a browser whose own sign-up made its account while it was away goes in as that person, and makes no other
        claimed, why = self._redeem_claim()
        if claimed:
            return self._json(200, {"ok": True, "next": KSCOPE_BASE + "/", "signed_in": True}, claimed)
        if why in ("suspended", "gone"):
            return self._claim_refusal(why)
        if open_door:
            return self._signup_open(req)
        if (invite := self._find_signup_invite(code)) is not None:
            return self._signup(invite, req)
        # Every invite is a sign-up now. A one-click invite for a person who exists, which an older door made, signs
        # in no one, so no link moves anyone into a workspace that is someone else's.
        return self._json(403, {"error": "This invite link is not valid: copy all of it, or ask for a new link."})

    def _join_preview(self, code: str):
        """The join page's ask to look around before signing up, POST {"code", "preview": true}, which it sends as an
        invite's link opens on a door whose invites land on the preview (invite_opens), or at "Look around first".
        No use of the invite is spent, and nobody is signed in. The answer's "invite" is what the studio's Welcome shows
        of it (kernelscope webui/preview.js invite): {"state", "left", "uses"}, the state "ok", "used", "withdrawn",
        "expired" or "invalid" (_invite_state), and on "ok" the places it has left of the uses it was made for, with
        "public": true where it is the door's public invite (_is_public). On a "public" door every state gets the
        preview, so a used-up invite still shows it, with a plain note. On a "link" door only a good invite does: it
        gives the browser the preview cookie, good until the invite expires. The owner's pause and the caps on
        accounts are checked when the visitor registers (_signup), so a paused door still lets them look around.
        A suspended person's browser is told so, as at any invite (_join). On a "link" door, a browser that is signed
        in, as the owner or as a person, is sent to its studio instead, given no preview cookie, and has one it holds
        expired, so its tab never falls back to the preview when its session ends. A refused state answers at once, in
        the words a sign-up would get (INVITE_REFUSED)."""
        if self.preview is None:
            return self._json(404, {"error": "This studio shows no preview."})
        if self._suspended_cookie():
            return self._json(403, {"error": SUSPENDED, "code": "suspended"})
        signup = self._find_signup_invite(code)
        state, left, uses, inviter = self._invite_state(signup)
        invite = {"state": state, **({"left": left, "uses": uses} if state == "ok" else {})}
        if state == "ok":
            # a person's own invite names them by their username, to whoever holds its code alone (door_invites.py)
            by = self.logins.username_of(inviter) if inviter is not None and self.logins is not None else None
            if by:
                invite["by"] = by
            # the door's public invite says so, to whoever holds its code, which every visitor is given: the page
            # then says its places approximately, as it does everywhere else, and never the exact count
            with self.used_lock:
                if self._is_public(signup.digest):
                    invite["public"] = True
        if self.preview_mode == "public":
            return self._json(200, {"ok": True, "next": KSCOPE_BASE + "/", "invite": invite})
        if self._session() or self._guest():
            # signed in: their studio, not a preview to fall back to when the session lapses
            return self._json(200, {"ok": True, "next": KSCOPE_BASE + "/"}, self._preview_dropped())
        if state != "ok":
            return self._json(403, {"error": INVITE_REFUSED[state]})
        exp = signup.expires
        value = self.tokens.mint("preview", exp - int(_fd().time.time()), signup.digest)
        cookie = (f"{PREVIEW_COOKIE}={value}; Path=/; Max-Age={max(0, exp - int(_fd().time.time()))}; HttpOnly; Secure; "
                  "SameSite=Lax")
        return self._json(200, {"ok": True, "next": KSCOPE_BASE + "/", "invite": invite},
                          [("Set-Cookie", cookie)])

    def _find_signup_invite(self, code: str) -> SignupInvite | None:
        """Resolve both link formats to the same invite so they share the use and withdrawal records."""
        if (invite_id := self.tokens.signup_alias_id(code)) is not None:
            with self.used_lock:
                row = self.invites.get(invite_id)
            if row is not None and row.get("person") is None and type(row.get("uses")) is int:
                digest = row["digest"]
                if hmac.compare_digest(code, self.tokens.signup_alias(invite_id, digest)):
                    return SignupInvite(digest, row["uses"], row["exp"])
            return None
        uses, _ = self.tokens.signup_uses(code)
        if uses is not None:
            return SignupInvite(hashlib.sha256(code.encode("utf-8", "replace")).hexdigest(), uses,
                                int(code.split(".", 1)[0]))
        return None

    def _invite_state(self, invite: SignupInvite | None) -> "tuple[str, int, int, str | None]":
        """A sign-up invite's state, spending nothing: ("ok", the places it has
        left, which are its uses less those spent (INVITE_COUNTS), its uses, the person who made it or None), or
        ("withdrawn", "used", "expired" or "invalid", 0, its uses, its maker), "invalid" for a code that is not this
        door's sign-up invite. A person's invite whose maker is suspended or gone is withdrawn, whatever its
        withdrawal wrote (_withdraw_invites_of). A sign-up and the join page's preview ask both read it."""
        if invite is None:
            return "invalid", 0, 0, None
        digest, uses, exp = invite
        expired = exp < _fd().time.time()
        with self.used_lock:
            spent = digest in self.invites_used
            inviter = self.ledger.inviter_of(digest) if self.ledger is not None else None
            withdrawn = (spent and any(r.get("digest") == digest and r.get("revoked") for r in self.invites.values())
                         or self._maker_out(inviter))
            used = (self.invite_counts.get(digest) or [0])[0]
        if withdrawn or spent or expired:
            return ("withdrawn" if withdrawn else "used" if spent else "expired"), 0, uses, inviter
        return "ok", max(0, uses - used), uses, inviter

    def _maker_out(self, inviter: "str | None") -> bool:
        """Whether a person's invite's maker is suspended or gone, so their invite signs nobody up. A maker whose
        delete is written down is gone from then on, while the erase may still wait on its steps (door_erase.py),
        before their invites are withdrawn."""
        return inviter is not None and (self.people.get(inviter) is None or self._is_suspended(inviter)
                                        or self.erasing is not None and self.erasing.pending.get(inviter) == "delete")

    def _address_key(self) -> str:
        """The key of the client's count of failed tries (door_logins.Fails), or '' when the door cannot tell
        clients apart (_client_addr). It is the client's network where the address is a public one: an IPv6
        client holds a whole /64 and would walk through its addresses, one count each."""
        address = self._client_addr()
        return f"a:{door_logins.network_of(address) or address}" if address else ""

    def _signup(self, invite: SignupInvite, req: dict):
        """A use of a sign-up invite: a new person, labelled by the username they chose, with that username and
        the hash of their password as their login, signed in at once. The invite's use is recorded before the
        answer, and a use that cannot be recorded undoes the person and the login. An answer with ``retry``
        leaves the invite as it was, so the page keeps its form (a taken username, a short password)."""
        state, _left, _uses, _inviter = self._invite_state(invite)
        if state != "ok" or self.logins is None:
            return self._json(403, {"error": INVITE_REFUSED.get(state, "This studio takes no sign-ups.")})
        return self._new_account(req, invite)

    def _signup_open(self, req: dict):
        """A sign-up with no invite, {"username", "password"}, for a door whose registration is public: every
        check of an invite's sign-up but the invite (_new_account), and nothing to spend. The caller decides
        that the door takes such sign-ups at all."""
        if self.logins is None:
            return self._json(403, {"error": "This studio takes no sign-ups."})
        return self._new_account(req, None)

    def _signups_closed(self) -> "tuple | None":
        """Why the door makes no account now, as the answer to send, or None: the owner paused sign-ups
        (`kernelgod invite --pause`: one stat of a flag file, so it holds at once and through a restart), or
        the studio holds the accounts it takes, in all or within the last 24 hours (install.json's max_people
        and max_people_per_day, counted from the registry). Every sign-up asks, with an invite or without."""
        if self.people is None:
            return None
        if self._paused():
            said, code = SIGN_UPS_PAUSED, "signups_paused"
        elif ((self.max_people and self.people.count() >= self.max_people) or (
                self.max_people_per_day and self.people.count(_fd().time.time() - 86400) >= self.max_people_per_day)):
            said, code = SIGN_UPS_FULL, "signups_full"
        else:
            return None
        return 503, {"error": said, "code": code, "retry": True}, [("Retry-After", "3600")]

    def _paused(self) -> bool:
        """Whether the owner paused sign-ups (`kernelgod invite --pause`): one stat of a flag file, so it holds at
        once and through a restart."""
        return self.people is not None and os.path.exists(self.people.path.parent / PAUSED_FILE)

    def _new_account(self, req: dict, invite: SignupInvite | None):
        """The account of a sign-up whose invite, if it has one, is good: refused while sign-ups are closed, the
        disk is low or the box is busy (door_load.py), then the username, the limits and the account itself. An
        answer with ``retry`` made no account and left the invite as it was. Once every check has passed, the
        attempt binds the browser's claim (_claim_begin), and a made account is that claim's before the answer
        goes, so a browser that left meanwhile is signed in as it when it comes back."""
        closed = self._signups_closed()
        if closed is not None:
            return self._json(*closed)
        if self._disk_low():
            # no account, no use of the invite, and no line in the log, which would grow the disk it is short of
            return self._json(503, {"error": DISK_LOW, "code": "disk_low", "retry": True}, [("Retry-After", "3600")])
        if self._busy():
            # the overload rule: no account, and the invite keeps its use
            return self._json(503, door_load.refusal(), [("Retry-After", str(door_load.RETRY_AFTER_S))])
        try:
            if set(req) != {"username", "password"} | ({"code"} if invite is not None else set()):
                raise door_people.PeopleRefusal("bad_login", "Choose a username and a password.")
            username = door_logins.check_username(req["username"])
            door_logins.check_password(req["password"])
            # "That username is taken" tells whoever holds the link that the name is someone's, so each such
            # answer counts against the address as a failed sign-in does, in the same count: past it
            # the address learns nothing more for a while. The try is counted before the name is looked up
            # and given back when the name was free, so tries sent at the same moment cannot all pass. A door
            # that is not told addresses keeps no such count, as for sign-ins (_client_addr).
            tries = self._address_key()
            counted_at = self.fails.take_at(tries, door_logins.ADDRESS_FAILS) if tries else 0.0
            if counted_at is None:
                raise door_people.PeopleRefusal("tries_limited", SIGN_UP_TRIES, 429)
            # a person's label is their username, so a name that is someone's label is taken too; both are
            # checked before the hash, so a taken name costs the door no scrypt
            if self.logins.taken(username) or self.people.labelled(username):
                raise door_people.PeopleRefusal("username_taken", "That username is taken. Choose another.", 409)
            if tries:
                self.fails.refund(tries, counted_at)
        except door_people.PeopleRefusal as exc:
            return self._json(exc.http_status, {"error": str(exc), "code": exc.code, "retry": True})
        # The limits on successful sign-ups, counted before the hash and before the invite's use is
        # recorded, and given back unless an account is made: a refusal costs the door no scrypt and the invite
        # no use.
        counted, limit = self.signups.take(door_logins.network_of(self._client_addr()))
        if limit:
            said, wait_s = SIGN_UP_LIMITED[limit]
            # the limit on the whole door's sign-ups a minute passes within it, so the join page sends again by itself
            again = {"again_s": wait_s, "again": SIGN_UP_AGAIN} if limit == "signups_per_minute" else {}
            return self._json(429, {"error": said, "code": "signup_limited", "retry": True, **again},
                              [("Retry-After", str(wait_s))])
        # The claim is bound only now, so a refused sign-up binds none and keeps no row in the door's table, which
        # a flood of refusals would otherwise fill. A sign-up whose claim cannot be bound is refused
        # before any account is made (_claim_begin): a second post of a browser whose first is still making its
        # account is told to wait, and makes no second account.
        try:
            claim = self._claim_begin()
        except door_people.PeopleRefusal as exc:
            self.signups.refund(counted)
            return self._json(exc.http_status, {"error": str(exc), "code": exc.code, "retry": True})
        # A refusal is answered only once the claim has ended, so the page's next ask, however soon, is told that no
        # sign-up is under way.
        person, refusal, stands = None, None, False
        try:
            person, refusal = self._make_account(invite, username, req["password"], claim)
        finally:
            if person is None:
                self.signups.refund(counted)
            stands = self._claim_end(claim, person.id if person is not None else "")
        if person is None:
            return self._json(*refusal)
        threading.Thread(target=self._prepare_person, args=(person.id,), daemon=True, name="prepare-person").start()
        if not stands:
            # a sign-out ended the claim while the account was made (this browser's, or the new person's elsewhere, or
            # an erase): the sign-up's own reply, which comes after it, signs the browser in no more than the claim
            # would. The account stays, for its password.
            return self._json(409, {"error": SIGNED_OUT_MEANWHILE, "code": "signed_out"},
                              [self._gone_cookie(CLAIM_COOKIE)])
        return self._json(200, {"ok": True, "next": KSCOPE_BASE + "/"},
                          self._person_cookies(person.id) + self._known_cookie(username))

    def _disk_low(self) -> bool:
        """Whether the disk the door keeps its accounts on has less free than the door's floor: one
        statvfs. People's workspaces share that disk on a self-host install, so new accounts stop while there is
        still room for the door to write its own files. A disk that cannot be asked is not called low."""
        if not self.signup_free_gib:
            return False
        try:
            disk = os.statvfs(self.people.path.parent)
        except OSError:
            return False
        return disk.f_bavail * disk.f_frsize < self.signup_free_gib << 30

    def _busy(self) -> "str | None":
        """Why the box is busy now (door_load.busy), on a door that sheds load (make_server's sheds_load); else
        None, and /proc is never read."""
        return door_load.busy() if self.sheds_load else None

    def _make_account(self, invite: SignupInvite | None, username: str, password: str,
                      claim: "str | None" = None):
        """(the new person, None) for a sign-up that passed _new_account's checks, with their login written and the
        invite's use recorded (none without an invite); or (None, why no account was made, as the
        answer to send), which the caller sends once the attempt's claim has ended. The attempt's ``claim``
        names the person before their login is written (_claim_person)."""
        digest, uses, exp = invite if invite is not None else (None, 0, 0)
        try:
            hashed = door_logins.hash_password(password)
        except door_people.PeopleRefusal as exc:
            return None, (exc.http_status, {"error": str(exc), "code": exc.code, "retry": True})
        with self.used_lock:
            closed = self._signups_closed()              # again, here where accounts are made one at a time
            if closed is not None:
                return None, closed
            if digest is not None and digest in self.invites_used:
                return None, (403, {"error": "This invite has been used up. Ask for a new link."})
            inviter = self.ledger.inviter_of(digest) if digest is not None and self.ledger is not None else None
            if self._maker_out(inviter):
                # suspended or gone while the password was hashed, with a withdrawal that could not be written
                return None, (403, {"error": INVITE_REFUSED["withdrawn"]})
            # The use is recorded first, so a door that stops between the writes has charged the invite for an
            # account it did not make, never made an account the invite was not charged for. A person or a
            # login that then cannot be written gives the use back.
            before = dict(self.invites_used), {d: list(v) for d, v in self.invite_counts.items()}
            if digest is not None and not self._spend_invite(digest, exp, uses):
                return None, (503, {"error": UNRECORDED_USE, "retry": True})
            # a person's own invite is theirs to count as used from now on (door_invites.py)
            counted = self.ledger.state() if inviter is not None else None
            if inviter is not None:
                try:
                    self.ledger.used(digest, self.invites_used)
                except OSError:
                    self._unspend(*before)
                    return None, (503, {"error": UNRECORDED_USE, "retry": True})
            person = None
            try:
                person = self.people.add(username)
                self._claim_person(claim, person.id)
                self.logins.add(username, hashed, person.id)
            except door_people.PeopleRefusal as exc:
                if person is not None:
                    self.people.remove(person.id)
                # the ledger first: a code given back while the ledger still counts it used would have no maker
                # to refuse it for, so where the ledger cannot be put back the code stays spent, the safe side
                restored = True
                if counted is not None:
                    try:
                        self.ledger.restore(counted, self.invites_used)
                    except OSError:
                        restored = False
                if digest is not None and restored:
                    self._unspend(*before)
                taken = exc.code in ("label_taken", "username_taken")
                return None, (409 if taken else exc.http_status,
                              {"error": "That username is taken. Choose another." if taken else str(exc),
                               "code": "username_taken" if taken else exc.code, "retry": True})
            if digest is not None:
                self._mark_invite(digest, "used" if digest in self.invites_used else None, person.id)
                self._public_joined(digest)
                used = uses if digest in self.invites_used else self.invite_counts[digest][0]
        # no invite id: the owner's note on the invite may name the person, and this line outlives them (PERSON_DATA.md)
        how = ("without an invite" if digest is None else f"with an invite (use {used} of {uses})" if inviter is None
               else f"with an invite guest-{inviter} made")
        _fd().audit(f"signed up {how} at {_utc(_fd().time.time())}: new person "
              f"guest-{person.id}, person session at most {PERSON_MAX_S // 86400} days")
        return person, None

    def _unspend(self, used: dict, counts: dict) -> None:
        """Put the spent codes and the counts back as they were before a use whose account was not made (under
        used_lock). A file that cannot be written keeps the use charged until the next write, the safe side."""
        from rsi_core.io import atomic_write_json
        self.invites_used.clear()
        self.invites_used.update(used)
        self.invite_counts.clear()
        self.invite_counts.update(counts)
        try:
            atomic_write_json(self.people.path.parent / INVITES_USED,
                              {"schema": "kernelgod-invites-used@1", "used": used, "counts": counts},
                              create_mode=0o600, fsync_dir=True)
        except OSError:
            pass

    def _spend_invite(self, digest: str, exp: int, uses: int = 1) -> bool:
        """Record one use of an invite good for ``uses`` (0: all that are left, a withdrawal) in memory and in
        INVITES_USED (private, written whole) under used_lock, and drop expired ones; False, with nothing
        recorded, when the file cannot be written. An invite with uses left is counted in the file's ``counts``;
        its last use moves it to ``used``, where a spent code of any kind is."""
        now = _fd().time.time()
        kept = {d: e for d, e in self.invites_used.items() if e >= now}
        counts = {d: v for d, v in self.invite_counts.items() if v[1] >= now and d != digest}
        n = self.invite_counts.get(digest, [0])[0] + 1
        if n >= uses:
            kept[digest] = exp
        else:
            counts[digest] = [n, exp]
        from rsi_core.io import atomic_write_json      # as door_people writes the people file
        try:
            # the directory too, so a power loss right after a join cannot bring the invite back
            atomic_write_json(self.people.path.parent / INVITES_USED,
                              {"schema": "kernelgod-invites-used@1", "used": kept, "counts": counts},
                              create_mode=0o600, fsync_dir=True)
        except OSError:
            return False
        self.invites_used.clear()
        self.invites_used.update(kept)
        self.invite_counts.clear()
        self.invite_counts.update(counts)
        return True

    def _note_invite(self, code: str, pid: "str | None", uses: int = 1, note: str = "",
                     inviter: "str | None" = None) -> None:
        """Record a minted invite in INVITES for the owner's list (never the code); a list that cannot be written
        loses only this row, because the code itself still works and a withdrawal is held by INVITES_USED. A
        sign-up invite names no person (``pid`` None): its row holds how many it is for, the owner's ``note``
        or the person who made it (``inviter``), and, as they sign up, the people it made, and a row that cannot
        be written refuses the mint."""
        row = {"person": pid, "exp": int(code.split(".", 1)[0]), "minted": int(_fd().time.time()),
               "digest": hashlib.sha256(code.encode("utf-8", "replace")).hexdigest()}
        if pid is None:
            row.update(uses=uses, note=note, people=[], **({"inviter": inviter} if inviter else {}))
        if self.people is None or self.people.read_only:
            return
        with self.used_lock:
            rows = dict(self.invites, **{short_id(code): row})
            try:
                _fd()._write_private_json(self.people.path.parent / INVITES, {"schema": "kernelgod-invites@1",
                                                                        "invites": rows})
            except OSError as exc:
                print(f"front door: the invite list could not be written ({exc.strerror})", file=sys.stderr,
                      flush=True)
                if pid is None:
                    # a sign-up invite names no person the owner could forget, so one that could never be
                    # listed or withdrawn is not handed out
                    raise door_people.PeopleRefusal("not_listed", "the invite could not be listed, so none was "
                                                    "made; try again", 500) from None
            self.invites.clear()
            self.invites.update(rows)

    def _mark_invite(self, digest: str, mark: "str | None", joined: "str | None" = None) -> None:
        """Mark the list's row for ``digest`` used or revoked (now), and add the person a sign-up made
        (``joined``), under used_lock, held by the caller. The list is advisory: INVITES_USED holds the code's
        use, so a list that cannot be written loses only the word."""
        hit = next((i for i, r in self.invites.items() if r.get("digest") == digest), None)
        if hit is None or self.people is None:
            return
        row = dict(self.invites[hit], **({mark: int(_fd().time.time())} if mark else {}))
        if joined:
            row["people"] = [*(row.get("people") or []), joined]
        rows = dict(self.invites, **{hit: row})
        try:
            _fd()._write_private_json(self.people.path.parent / INVITES, {"schema": "kernelgod-invites@1", "invites": rows})
        except OSError:
            pass
        self.invites.clear()
        self.invites.update(rows)

    def _withdraw_invites_of(self, pid: str) -> int:
        """Withdraw every open invite a person made, as they are suspended, resumed or
        forgotten, and answer how many stay open because their withdrawal could not be written. Each code is spent
        in INVITES_USED, as the owner's withdrawal spends it, and the list says withdrawn. A code still open is
        refused all the same while its maker is suspended or gone (_invite_state), and a resume withdraws it first
        or leaves the person suspended (_suspend), so none of a suspended person's invites ever comes back."""
        if self.ledger is None:
            return 0
        with self.used_lock:
            codes = self.ledger.open_now(pid, self.invites_used, _fd().time.time())
            gone = [d for d, exp in codes.items() if self._spend_invite(d, exp, 0)]
            for digest in gone:
                self._mark_invite(digest, "revoked")
            if pid in self.ledger.people and self.people.get(pid) is None:
                # an erase that ended before this drop kept their row for the codes still open (_forget_in_invites)
                with contextlib.suppress(OSError):   # else it goes at the ledger's next write
                    self.ledger.prune(self.invites_used)
        if codes:
            _fd().audit(f"withdrew {len(gone)} of the {len(codes)} open invite(s) guest-{pid} made, at {_utc(_fd().time.time())}"
                  + ("" if len(gone) == len(codes) else "; the rest stay refused while they are suspended or gone"))
        return len(codes) - len(gone)

    @classmethod
    def _forget_in_invites(cls, pid: str) -> None:
        """Drop a deleted person's id from the invite list (door_erase.py): the row of an invite that named them,
        their id among a sign-up invite's people and as its inviter, and their row of the ledger of their own invites
        once none of theirs is open (the erase's start withdrew them: _withdraw_invites_of); and once nobody a used or
        withdrawn sign-up invite made is left, the owner's note on it and the second it was used (unnamed_invite).
        INVITES_USED keeps the codes' uses, so a used invite stays used. A list that cannot be written refuses, and
        the erase tries again at its next pass."""
        with cls.used_lock:
            if cls.ledger is not None and pid in cls.ledger.people:
                try:
                    cls.ledger.prune(cls.invites_used)
                except OSError as exc:
                    raise door_people.PeopleRefusal("invites_unwritable", f"the ledger of people's invites could "
                                                    f"not be written ({exc.strerror})", 500) from None
            rows = {}
            for iid, r in cls.invites.items():
                if r.get("person") == pid:
                    continue
                if pid in (r.get("people") or []):
                    r = dict(r, people=[p for p in r["people"] if p != pid])
                    if not r["people"] and (r.get("used") or r.get("revoked")):
                        r = unnamed_invite(r)       # nobody it made is left, so nothing says whom it was for
                if r.get("inviter") == pid:
                    r = {k: v for k, v in r.items() if k != "inviter"}
                rows[iid] = r
            if rows == cls.invites:
                return
            try:
                _fd()._write_private_json(cls.people.path.parent / INVITES, {"schema": "kernelgod-invites@1", "invites": rows})
            except OSError as exc:
                raise door_people.PeopleRefusal("invites_unwritable", f"the invite list could not be written "
                                                f"({exc.strerror})", 500) from None
            cls.invites.clear()
            cls.invites.update(rows)

    def _invite_rows(self) -> list:
        """The owner's list of invites, newest first: id, person and label, when minted, expiry and state
        (open, used, withdrawn, expired)."""
        now, out = _fd().time.time(), []
        with self.used_lock:                   # a mint or a withdrawal replaces both meanwhile
            rows, spent = list(self.invites.items()), set(self.invites_used)
        for iid, r in rows:
            person = self.people.get(r.get("person")) if self.people is not None else None
            signup = r.get("person") is None
            # an older door's one-click invite for a person signs in no one now (Door._join), so it is never open
            state = ("withdrawn" if r.get("revoked") else "used" if r.get("used") or r.get("digest") in spent
                     else "expired" if r["exp"] < now or not signup else "open")
            inviter = self.people.get(r.get("inviter")) if self.people is not None and r.get("inviter") else None
            out.append({"id": iid, "person": r.get("person"),
                        # a person's own invite: who made it, and who signed up with it
                        **({"inviter": r["inviter"], "inviter_label": inviter.label if inviter else None,
                            "joined_labels": [p.label for p in map(self.people.get, r.get("people") or []) if p]}
                           if r.get("inviter") else {}),
                        "label": r.get("note") or None if signup else person.label if person else None,
                        "person_known": signup or person is not None, "minted": r.get("minted"),
                        "expires": r["exp"], "state": state,
                        **({"uses": r.get("uses"), "joined": list(r.get("people") or [])} if signup else {})})
        return sorted(out, key=lambda r: -(r["minted"] if isinstance(r["minted"], int) else 0))

    def _revoke_invite(self, req: dict, by: str = "owner action") -> dict:
        """Withdraw an unused invite by its id: its code joins INVITES_USED, so it can never be used, and the
        list says withdrawn; a person's own invite gives its place back so (door_invites.py). ``by`` names who
        withdrew it in the audit line. A used invite's person is signed out with `kernelgod people --forget`
        instead."""
        iid = req.get("id") if isinstance(req, dict) and set(req) == {"id"} else None
        if not isinstance(iid, str):
            raise ValueError('a withdrawal names the invite\'s "id" (GET /_kg/api/invites lists them)')
        with self.used_lock:
            row = self.invites.get(iid)
            if row is None:
                raise door_people.PeopleRefusal("unknown_invite", f"no invite {iid[:40]!r} in this door's list "
                                                "(GET /_kg/api/invites lists them)", 404)
            if row.get("revoked"):
                return {"ok": True, "id": iid, "state": "withdrawn", "already": True}
            if row.get("digest") in self.invites_used:
                raise door_people.PeopleRefusal("invite_used", "this invite was already used: sign its person out "
                                                "with the administrator's command instead", 409)
            if row["exp"] < _fd().time.time():
                return {"ok": True, "id": iid, "state": "expired", "already": True}
            if not self._spend_invite(row["digest"], row["exp"], 0):
                raise door_people.PeopleRefusal("not_recorded", "the withdrawal could not be recorded, so the "
                                                "invite still works; try again", 503)
            self._mark_invite(row["digest"], "revoked")   # INVITES_USED holds the withdrawal whatever this does
        _fd().audit(f"{by}: withdrew invite {iid} at {_utc(_fd().time.time())}")
        return {"ok": True, "id": iid, "state": "withdrawn"}

    def _invites_of(self, pid: str) -> "dict | None":
        """What the account page shows of a person's own invites, or None where they may make none: a door without
        install.json's person_invites or a ledger, the owner, or a person with no username, since an invitee is told
        who invited them by it. ``left`` is how many more they may make, ``used`` how many made an account, and
        ``open`` the ones still waiting, by id and expiry, which they may withdraw."""
        if not self.person_invites or self.ledger is None or pid == door_logins.OWNER or self.logins is None \
                or self.logins.username_of(pid) is None:
            return None
        now = _fd().time.time()
        with self.used_lock:
            left = self.ledger.left(pid, self.person_invites, self.invites_used, now)
            used = self.ledger.row(pid)["used"]
            waiting = sorted(({"id": iid, "expires": r["exp"]} for iid, r in self.invites.items()
                              if r.get("inviter") == pid and not r.get("revoked") and r["exp"] >= now
                              and r.get("digest") not in self.invites_used), key=lambda r: r["expires"])
        return {"left": left, "used": used, "open": waiting}

    def _person_invite(self, pid: str, req: dict):
        """POST ACCOUNT {"invite": "make"} or {"invite": "withdraw", "id"}: a signed-in person's own sign-up invite,
        one use for INVITE_MAX_S (door_invites.py), or the withdrawal of one of theirs that is still open, which gives
        its place back. The answer to a make holds the code, once; the door keeps only its digest, and no line it
        writes holds it. A make is refused when the person has none left, and while the door makes no account
        (_signups_closed), and a person makes or withdraws at most PERSON_INVITE_TRIES an hour. _account checked
        the page's origin, that the person is signed in and not suspended, and that a "person" the page named is
        them, and took that key off."""
        if self._invites_of(pid) is None:
            return self._json(403, {"error": "This studio's people do not send invites.", "code": "no_invites"})
        act = req.get("invite")
        if not (act == "make" and set(req) == {"invite"}
                or act == "withdraw" and set(req) == {"invite", "id"} and isinstance(req["id"], str)):
            return self._json(400, {"error": 'an invite request is {"invite": "make"} or {"invite": "withdraw", '
                                             '"id": ...}'})
        if not self.invite_tries.take("person:" + pid, _fd().PERSON_INVITE_TRIES):
            return self._json(429, {"error": PERSON_INVITES_LIMITED, "code": "invites_limited"},
                              [("Retry-After", "3600")])
        if act == "withdraw":
            with self.used_lock:
                row = self.invites.get(req["id"])
            if row is None or row.get("inviter") != pid:
                return self._json(404, {"error": "None of your invites has that id. Reload the page."})
            try:
                done = self._revoke_invite({"id": req["id"]}, by=f"guest-{pid}")
            except door_people.PeopleRefusal as exc:
                used = exc.code == "invite_used"
                return self._json(exc.http_status, {"error": "This invite was used already, so it cannot be "
                                                    "withdrawn." if used else str(exc), "code": exc.code})
            return self._json(200, {"ok": True, "state": done["state"], "invites": self._invites_of(pid)})
        code = self.tokens.mint_signup(INVITE_MAX_S, 1)
        digest, exp = hashlib.sha256(code.encode()).hexdigest(), int(code.split(".", 1)[0])
        with self.used_lock:
            # here, where a suspension's withdrawal and a sign-up wait their turn: a person suspended or gone since
            # _account let them in, or a studio that filled meanwhile, makes no code
            if self.people.get(pid) is None or self._is_suspended(pid):
                return self._json(403, {"error": SUSPENDED, "code": "suspended"})
            closed = self._signups_closed()
            if closed is not None:
                return self._json(*closed)
            if self.ledger.left(pid, self.person_invites, self.invites_used, _fd().time.time()) < 1:
                return self._json(409, {"error": "You have no invites left.", "code": "no_invites_left"})
            try:
                self.ledger.opened(pid, digest, exp, self.invites_used)
            except OSError:
                return self._json(503, {"error": "The studio could not record this invite, so none was made. Try "
                                                 "again in a minute.", "retry": True})
        try:
            self._note_invite(code, None, 1, inviter=pid)
        except door_people.PeopleRefusal as exc:
            with self.used_lock, contextlib.suppress(OSError):   # else the place comes back when the code expires
                self.ledger.unopened(pid, digest, self.invites_used)
            return self._json(exc.http_status, {"error": "The studio could not list this invite, so none was made. "
                                                         "Try again in a minute.", "retry": True})
        _fd().audit(f"guest-{pid} made invite {short_id(code)} at {_utc(_fd().time.time())}, expiring {_utc(exp)}, for 1 sign-up")
        return self._json(200, {"ok": True, "code": code, "share_code": self.tokens.short_signup(code),
                                "id": short_id(code), "join": JOIN,
                                "expires_s": INVITE_MAX_S, "invites": self._invites_of(pid)})

    def _invite_page_call(self):
        """POST INVITE: the owner's page mints a sign-up invite (an optional "label", the owner's note of whom it
        is for, and "uses", how many people may sign up with it), with the owner's session only. Like JOIN it
        takes only a same-origin JSON request, so no other site can mint one."""
        if self.command != "POST":
            self.close_connection = True
            return self._json(405, {"error": "POST"})
        if not _digits(self.headers.get("Content-Length") or "0") or \
                _length_over(self.headers.get("Content-Length") or "0", 4096):
            self.close_connection = True
            return self._json(413, {"error": "an invite request is at most 4 KB"})
        if not self._own_page_post():
            self.close_connection = True
            return self._json(403, {"error": "an invite is made from the studio's own page"})
        if not self._session():
            self.close_connection = True          # whatever body it sent is never read
            return self._json(403, {"error": "only the studio's owner sends invites"})
        body = self._body()
        if body is None:
            return
        try:
            req = _object(body or b"{}")
            if set(req) - {"label", "uses"}:
                raise ValueError("an invite from the page takes only a label and uses")
            if self.people is None or not self.guest_codes or self.people.read_only or self.logins is None:
                raise door_people.PeopleRefusal("invite_needs_person", "this studio has no people, so it sends "
                                                "no invites", 404)
            code, uses = self._mint_signup(INVITE_MAX_S, {k: v for k, v in req.items() if v not in ("", None)})
        except ValueError as exc:
            return self._json(getattr(exc, "http_status", 400), {"error": str(exc)})
        _fd().audit(f"owner action: minted invite code {short_id(code)} at {_utc(_fd().time.time())} from the owner's page "
              f"(owner session {short_id(self._cookie())}), expiring {_utc(int(code.split('.')[0]))} "
              f"for {uses} sign-up{'s' if uses != 1 else ''}")
        return self._json(200, {"ok": True, "code": code, "share_code": self.tokens.short_signup(code),
                                "join": JOIN, "expires_s": INVITE_MAX_S, "uses": uses})

    def _mint_signup(self, ttl: int, req: dict) -> "tuple[str, int]":
        """A sign-up invite's code and its uses, listed (INVITES): ``uses`` is 1 to INVITE_USES_MAX people, 1
        unless given, and ``label`` is the owner's note of whom the link is for."""
        uses = req.get("uses", 1)
        if not isinstance(uses, int) or isinstance(uses, bool) or not 1 <= uses <= INVITE_USES_MAX:
            raise ValueError(f"uses is a whole number of people from 1 to {INVITE_USES_MAX}")
        note = door_people.check_label(req.get("label", ""))
        code = self.tokens.mint_signup(ttl, uses)
        self._note_invite(code, None, uses, note)
        return code, uses

    # ------------------------------------------------------------------ the public invite (PUBLIC_INVITE)
    # One ordinary sign-up invite whose link every visitor's Welcome shows. The owner's limit is the accounts made
    # through the public invites before it plus its own uses, so the limit and the count are read (_public_counts)
    # and changed (_public_set) here alone, and a sign-up through it is any invite's sign-up (_signup).

    def _public_made(self, pub: dict) -> int:
        """The accounts made through the door's public invites, under used_lock, which the caller holds: those of
        the invites before the one in place (``before``) and that one's. An invite used up made all its uses.
        Otherwise PUBLIC_INVITE holds the count itself (``used``, _public_joined), because the door's own count of
        an invite (INVITE_COUNTS) ends when the invite expires or is withdrawn, and its row's people shrink as
        accounts are deleted. The largest of the three is taken, so a count that one failed write lost is held by
        another, and a deleted account keeps its place."""
        if not pub.get("code"):
            return pub.get("before", 0)
        row, used = self.invites.get(pub["id"]), pub.get("used", 0)
        uses = row.get("uses") if row is not None else None
        if type(uses) is not int:
            return pub["before"] + used                  # its row left the list, a week after its end
        if row.get("used") or (row["digest"] in self.invites_used and not row.get("revoked")):
            return pub["before"] + uses
        counted = (self.invite_counts.get(row["digest"]) or [0])[0]
        return pub["before"] + min(uses, max(used, counted, len(row.get("people") or [])))

    def _is_public(self, digest: str) -> bool:
        """Is the invite ``digest`` the public invite in place? Under used_lock, which the caller holds."""
        pub = self.public_invite
        row = self.invites.get(pub.get("id") or "") if pub.get("code") else None
        return row is not None and row.get("digest") == digest

    def _public_joined(self, digest: str) -> None:
        """One more account made with the invite ``digest``, under used_lock, which the caller holds
        (_make_account, once the account exists): where that is the public invite in place, PUBLIC_INVITE counts
        it (``used``), so the count outlives the invite and the account (_public_made). A file that cannot be
        written keeps the count in memory, and the door's own count of the invite holds it too while it is open."""
        if not self._is_public(digest):
            return
        pub = self.public_invite
        pub["used"] = pub.get("used", 0) + 1
        try:
            _fd()._write_private_json(self.people.path.parent / PUBLIC_INVITE, {"schema": PUBLIC_INVITE_SCHEMA, **pub})
        except OSError as exc:
            print(f"front door: the public invite's count could not be written ({exc.strerror})", file=sys.stderr,
                  flush=True)

    @classmethod
    def _keep_public_open(cls) -> None:
        """Move the end of the public invite in place PUBLIC_INVITE_S off, where it has INVITE_MAX_S or less, so it is
        good until its places run out or the owner turns it off. Called once as the door starts (make_server),
        when the port is this door's and no request is taken yet, so no sign-up holds the old end and no request can
        ask for this. The link everyone holds names the invite's id and digest and not its end
        (Tokens.signup_alias), so it stays as it is, and so do the invite's uses. Only an open invite is touched: one
        that has expired, was withdrawn or is used up by any count of its uses never comes back.

        The door forgets an invite's uses at the end written beside them (load_invite_counts), so the uses are
        written first, with the new end and at the largest count the door holds of them (_public_made), and only then
        the invite. A door that stops between the two, or cannot write one, leaves the invite its old end, and the
        next start does both again. An invite that has its far end already gets its uses' end put right, so they
        never end before it."""
        # the whole clock, fraction included, as everything else that reads an invite's end: an invite that ended within
        # this second has ended
        people, pub, now = cls.people, cls.public_invite, _fd().time.time()
        if people is None or people.read_only or not pub.get("code"):
            return
        with cls.used_lock:
            row = cls.invites.get(pub["id"])
            if (row is None or row.get("person") is not None or type(row.get("uses")) is not int
                    or not hmac.compare_digest(pub["code"], cls.tokens.signup_alias(pub["id"], row["digest"]))
                    or row["exp"] < now or row.get("revoked") or row.get("used") or row["digest"] in cls.invites_used):
                return
            held = cls.invite_counts.get(row["digest"])
            joined = row["people"] if isinstance(row.get("people"), list) else []
            spent = max(held[0] if held else 0, pub["used"], len(joined))
            if spent >= row["uses"]:
                return
            end = row["exp"] if row["exp"] - now > INVITE_MAX_S else int(now) + PUBLIC_INVITE_S
            home = people.path.parent
            try:
                if spent and held != [spent, end]:
                    counts = {**cls.invite_counts, row["digest"]: [spent, end]}
                    _fd()._write_private_json(home / INVITES_USED, {"schema": "kernelgod-invites-used@1",
                                                                    "used": cls.invites_used, "counts": counts})
                    cls.invite_counts.update(counts)
                if row["exp"] != end:
                    rows = {**cls.invites, pub["id"]: {**row, "exp": end}}
                    _fd()._write_private_json(home / INVITES, {"schema": "kernelgod-invites@1", "invites": rows})
                    cls.invites.update(rows)
            except OSError as exc:
                _fd().audit(f"THE PUBLIC INVITE ENDS {_utc(row['exp'])}: its end could not be moved ({exc.strerror}), so "
                            "the door's next start tries again")

    def _public_state(self, pub: dict) -> "tuple[str, int]":
        """("off", 0) where the owner set no limit, ("open", the places left) while the invite in place is good,
        ("full", 0) once the limit's accounts are made, and ("closed", 0) where the invite ended with places left
        (it expired, or was withdrawn by hand). The invite is read as the join page's ask reads one
        (_find_signup_invite, _invite_state), and nothing is spent."""
        if pub.get("limit") is None:
            return "off", 0
        signup = self._find_signup_invite(pub["code"]) if pub["code"] else None
        state, left, _uses, _inviter = self._invite_state(signup)
        if state == "ok":
            return "open", left
        return ("full" if state == "used" or not pub["code"] else "closed"), 0

    def _public_ask(self, shown):
        """A visitor's ask about the door's public invite, GET PUBLIC_INVITE_PATH, which the Welcome's guest bar
        shows (kernelscope webui/preview.js askPublic). Nothing of the request is read, so it cannot be asked about
        any other invite. It says {"state": "off"}, {"state": "full"} or {"state": "closed"} (_public_state), or
        {"state": "open"} with the public invite's short code, which is the link the bar shows every visitor, the
        places it has left and the owner's limit. A door that would refuse the sign-up itself never says open: it
        says closed while the owner has paused sign-ups, and full while the studio takes no more accounts
        (_signups_closed). The visitor's address is counted first, as for any preview request (``shown``, the
        preview _route checked), and the invite is read as the join page's ask reads one, with nothing spent or
        written."""
        if not shown.visits.take(self._client_addr()):
            self._unread_closes()
            return self._json(429, {"error": "Too many requests from your address. Try again in a few minutes.",
                                    "code": "visitor_too_many"}, [("Retry-After", "60")])
        if self.command != "GET" or door_preview.body_length(self.headers) != 0:
            self._unread_closes()
            return self._json(400, {"error": "The public invite is read with one GET.",
                                    "code": "public_invite_refused"})
        with self.used_lock:
            pub = dict(self.public_invite)
        state, left = self._public_state(pub)
        shut = self._signups_closed() if state == "open" else None
        if shut is not None:
            state = "closed" if shut[1]["code"] == "signups_paused" else "full"
        return self._json(200, {"state": state, **({"code": pub["code"], "left": left, "limit": pub["limit"]}
                                                   if state == "open" else {})})

    def _public_counts(self) -> dict:
        """What the owner reads of the public invite, counts and times and never a code: its state (_public_state),
        the owner's limit, the accounts made through the public invites (_public_made), the places left, when the
        invite in place ends, the accounts the studio holds in all, and whether the door takes sign-ups now
        (``signups``: "open", or "paused" or "capped" as _signups_closed says, when a visitor is told closed or
        full whatever places are left)."""
        with self.used_lock:
            pub = dict(self.public_invite)
            made = self._public_made(pub)
            row = self.invites.get(pub.get("id") or "")
        state, left = self._public_state(pub)
        shut = self._signups_closed()
        return {"state": state, "limit": pub.get("limit"), "made": made, "left": left,
                "expires": row["exp"] if row is not None and state == "open" else None,
                "people": self.people.count(),
                "signups": "open" if shut is None else "paused" if shut[1]["code"] == "signups_paused" else "capped"}

    def _public_write(self, pub: dict) -> None:
        """PUBLIC_INVITE as ``pub``, on disk first and in memory once it is there; a PeopleRefusal, with neither
        changed, when the file cannot be written."""
        try:
            _fd()._write_private_json(self.people.path.parent / PUBLIC_INVITE, {"schema": PUBLIC_INVITE_SCHEMA, **pub})
        except OSError as exc:
            raise door_people.PeopleRefusal("people_unwritable", "the public invite could not be written "
                                            f"({exc.strerror}); set the limit again", 500) from None
        with self.used_lock:
            self.public_invite.clear()
            self.public_invite.update(pub)

    def _public_set(self, limit: "int | None") -> None:
        """The owner's word on the public invite, reached from the owner's verb alone (_public_invite): at most
        ``limit`` accounts in all are made through the door's public invites, or None for off. Under used_lock,
        where accounts are made one at a time, the invite in place is counted and withdrawn, so no sign-up lands
        between its count and its end. So is any other open invite the owner's list labels PUBLIC_LABEL, which is
        this invite's label alone: one that a lost PUBLIC_INVITE no longer names, or one minted just before the door
        stopped, so a public invite never stays open beside the next. The count is then written with no invite
        named. For a limit above the count,
        one ordinary sign-up invite is minted for the difference (_mint_signup, as `kernelgod invite --uses` mints
        one), good for PUBLIC_INVITE_S, and PUBLIC_INVITE names it. A limit at or under the count mints none, so
        registration closes and no account is touched; off keeps the count for the next limit. A door that stops
        part-way has withdrawn the old invite and named no new one, so it never holds more places than the limit.
        A person on the join page with the old link is refused as for any withdrawn invite, with no account made,
        and finds the new link in the Welcome."""
        with self.public_lock:
            with self.used_lock:
                pub, now = dict(self.public_invite), _fd().time.time()
                made = self._public_made(pub)
                for iid, row in list(self.invites.items()):
                    named = bool(pub.get("code")) and iid == pub["id"]
                    if not named and not (row.get("note") == PUBLIC_LABEL and row.get("person") is None):
                        continue
                    # The invite in place is withdrawn even once it has expired: a sign-up that passed its check
                    # just before the end and is still hashing its password is then refused here, under this lock,
                    # and so never lands after this count.
                    if row.get("revoked") or row["digest"] in self.invites_used or (row["exp"] < now and not named):
                        continue
                    if not named:                        # still open, so the door's own count of it is exact
                        made += (self.invite_counts.get(row["digest"]) or [0])[0]
                    if not self._spend_invite(row["digest"], row["exp"], 0):
                        raise door_people.PeopleRefusal("not_recorded", "a public invite could not be withdrawn, "
                                                        "so the limit is as it was; try again", 503)
                    self._mark_invite(row["digest"], "revoked")
            self._public_write({"limit": limit, "id": "", "code": "", "before": made, "used": 0})
            if limit is None or limit <= made:
                return
            code, _uses = self._mint_signup(PUBLIC_INVITE_S, {"uses": limit - made, "label": PUBLIC_LABEL})
            try:
                self._public_write({"limit": limit, "id": short_id(code), "code": self.tokens.short_signup(code),
                                    "before": made, "used": 0})
            except door_people.PeopleRefusal:
                # never a good invite that no file names: nobody was given its code, and now nobody can use it
                digest = hashlib.sha256(code.encode("utf-8", "replace")).hexdigest()
                with self.used_lock:
                    if self._spend_invite(digest, int(code.split(".", 1)[0]), 0):
                        self._mark_invite(digest, "revoked")
                raise

    def _public_invite(self, req: "dict | None", where: str = "") -> dict:
        """The owner's read of the public invite (GET /_kg/api/public-invite) and the owner's word on it (POST
        {"limit": N}, or {"limit": null} for off), which `kernelgod invite --public` sends with the owner token
        (_api, the owner alone) and the owner's page with the owner's session (_public_page_call, whose audit line
        says so in ``where``). The answer is _public_counts."""
        if self.people is None or not self.guest_codes or self.people.read_only or self.logins is None:
            raise door_people.PeopleRefusal("invite_needs_person", "this studio has no people, so it has no public "
                                            "invite", 404)
        if req is not None:
            limit = req.get("limit") if set(req) == {"limit"} else False
            if limit is not None and (not isinstance(limit, int) or isinstance(limit, bool)
                                      or not 0 <= limit <= INVITE_USES_MAX):
                raise ValueError(f'the public invite takes "limit": a whole number of accounts from 0 to '
                                 f'{INVITE_USES_MAX}, or null for off')
            self._public_set(limit)
            said = self._public_counts()
            _fd().audit("owner action: the public invite " + ("turned off" if limit is None else f"set to {limit} "
                        f"accounts") + f" at {_utc(_fd().time.time())}{where}: {said['made']} made, "
                        f"{said['left']} left")
            return {"ok": True, **said}
        return {"ok": True, **self._public_counts()}

    def _public_page_call(self):
        """PUBLIC_PAGE: the owner's page reads the public invite's counts (GET) and sets its limit (POST {"limit": N},
        or {"limit": null} for off), with the owner's session only, as it mints an invite (_invite_page_call). A
        POST is a same-origin JSON request, so no other site can change the limit, and a read another site asks
        for is refused too. Whoever is not the owner is refused before anything is read: a visitor, a person with
        an account, and the owner's token without the page. The answer is _public_counts, which holds counts and a
        time and never a code or a person."""
        post = self.command == "POST"
        if self.command not in ("GET", "POST"):
            self.close_connection = True
            return self._json(405, {"error": "GET or POST"})
        length = self.headers.get("Content-Length") or "0"
        # a read carries no body of any kind (door_preview.body_length judges Transfer-Encoding and a repeated
        # Content-Length too), so none is ever left unread on a kept connection
        if ((not _digits(length) or _length_over(length, 4096)) if post
                else door_preview.body_length(self.headers) != 0):
            self.close_connection = True
            return self._json(413, {"error": "the public invite's limit is at most 4 KB, and a read sends nothing"})
        if (not self._own_page_post()) if post else bool(self._foreign_origin()):
            self.close_connection = True
            return self._json(403, {"error": "the public invite is read and set from the studio's own page"})
        if not self._session():
            self.close_connection = True          # whatever body it sent is never read
            return self._json(403, {"error": "only the studio's owner reads and sets the public invite"})
        body = self._body() if post else b""
        if body is None:
            return
        try:
            said = self._public_invite(_object(body or b"{}") if post else None,
                                       f" from the owner's page (owner session {short_id(self._cookie())})")
        except ValueError as exc:
            return self._json(getattr(exc, "http_status", 400), {"error": str(exc)})
        return self._json(200, said)

