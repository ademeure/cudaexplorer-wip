"""Tokens, sign-up ClaimTable, audit logging, and invite/session persistence for frontdoor."""
from __future__ import annotations

import base64
import hashlib
import heapq
import hmac
import json
import os
import re
import secrets
import stat
import sys
import threading
from collections import OrderedDict
from pathlib import Path

import door_logins
import door_people
import _frontdoor_pages
from _frontdoor_consts import (
    CLAIM_ARMS,
    CLAIM_ARMS_PER_NETWORK,
    CLAIM_BEGIN_S,
    CLAIM_MADE,
    CLAIM_PENDING,
    CLAIM_REDEEMING,
    CLAIM_REVOKED_MAX,
    CLAIM_SPENT,
    CLAIMS_MAX,
    FIRST_WORDS,
    INVITES,
    INVITES_USED,
    OWNER_SUBJECT,
    PERSON_MAX_S,
    PUBLIC_INVITE,
    PUBLIC_INVITE_SCHEMA,
    PUBLIC_LABEL,
    SESSION_S,
    SIGNED_OUT,
    VISITOR_ISA_BUSY_CODE,
    VISITOR_ISA_PER_ADDRESS,
    VISITOR_ISA_QUEUE_PER_ADDRESS,
    VISITOR_ISA_WAIT_S,
    _fd,
)
from _frontdoor_http import _digits


class Tokens:
    def __init__(self, raw: str):
        cfg = json.loads(raw or "{}")
        self.owner = str(cfg.get("owner") or "")
        if len(self.owner) < 24:
            raise SystemExit("KG_STUDIO_TOKENS_JSON needs an owner token of 24+ characters")
        # an agent a person owns (door_people.person_owned) is left out, so its token signs nothing in here
        self.agents = {str(aid): str(rec["token"])
                       for aid, rec in (cfg.get("agents") or {}).items()
                       if isinstance(rec, dict) and len(str(rec.get("token") or "")) >= 24
                       and not door_people.person_owned(rec)}
        # agent id -> the person id of an agent whose owner is guest-<id>. The table above leaves every such agent out,
        # so no request is one of theirs; a delete still drops theirs from both tables (drop_agents_of)
        self.agent_people = {str(aid): str(rec["owner"]).strip()[len("guest-"):]
                             for aid, rec in (cfg.get("agents") or {}).items()
                             if isinstance(rec, dict) and str(rec.get("owner") or "").strip().startswith("guest-")}
        # The key the owner token derives. It signs sign-up invites and their short codes only, which make new people
        # and never sign anyone in as a person who exists, so the maintainer's short-code link of 2026-12-06 keeps working.
        self.signup_key = hmac.new(self.owner.encode(), b"kg-studio-session-v1", "sha256").digest()
        # The key of sessions and everything else signed to last. A door with a registry mixes its own key into it
        # (use_door_key); a door with no registry has no people, and keeps this one.
        self.key = self.signup_key
        # While the door moves to its own key (use_door_key), the window (since, until) in which it still takes a session
        # cookie that this key alone signed before ``since``, the registry that says who existed then, and what removes
        # the window's record at its end. 0 and None when there is no window.
        self.old_since = self.old_until = 0
        self._old_people = None
        self._old_window_ended = None
        # the second of the move to the door's own key, by its lasting mark, which outlives the window (before_move)
        self.moved_at = 0
        # Sign-in codes and sign-up claims are signed with a key new at each start, so a code (single
        # use, but remembered only by this process) cannot be replayed after a restart, and a claim
        # (also remembered only here) is this door's own. make_server draws it again, because a
        # memory snapshot restores this object with its old key.
        self.code_key = secrets.token_bytes(32)

    # The kind an owner's session cookie is signed as. It was "session" until a guest's code could
    # make one (fixed in beta-guest-login), so a cookie of that old kind, which such a guest may
    # still hold, no longer signs anyone in; guests' sessions are untouched.
    OWNER_SESSION = "owner-session"

    def drop_agents_of(self, pid: str) -> None:
        """Forget the agent tokens of person ``pid`` (a delete, door_erase.py): new tables, never changed in place,
        because request threads iterate them (bearer)."""
        gone = {aid for aid, p in self.agent_people.items() if p == pid}
        self.agents = {aid: t for aid, t in self.agents.items() if aid not in gone}
        self.agent_people = {aid: p for aid, p in self.agent_people.items() if aid not in gone}

    def bearer(self, header: str) -> "tuple[str, str] | None":
        """('owner', '') or ('agent', id) for a valid Bearer header."""
        if not header.startswith("Bearer "):
            return None
        tok = header[7:].strip().encode("utf-8", "replace")   # a str compare refuses non-ASCII
        if hmac.compare_digest(tok, self.owner.encode()):
            return "owner", ""
        for aid, want in self.agents.items():
            if hmac.compare_digest(tok, want.encode()):
                return "agent", aid
        return None

    def _mac(self, what: str, key: "bytes | None" = None) -> str:
        # "replace" leaves any valid text as it was and turns a lone surrogate from a client's JSON into a MAC
        # that matches nothing, rather than an exception that drops the connection
        return hmac.new(key or self.key, what.encode("utf-8", "replace"), "sha256").hexdigest()

    def _key_for(self, kind: str) -> bytes:
        return self.code_key if kind in ("code", "person-code", "owner-code", "signup-claim") else self.key

    def known(self, name: str, subject: str) -> str:
        """The value of a kg_known cookie: a new browser id, signed as one that signed in to the login
        ``name`` of ``subject`` (a person's id, or the owner). The subject is in it so that the mark ends with
        the account: whoever takes a deleted person's username is a new subject."""
        browser = secrets.token_hex(8)
        return f"{browser}.{self._mac(f'known:{name}:{subject}:{browser}')}"

    def known_browser(self, value: str, name: str, subject: str) -> str:
        """The browser id of a kg_known cookie's ``value`` when it was signed for this login, else ''."""
        browser, _, mac = value.partition(".")
        ok = (re.fullmatch(r"[0-9a-f]{16}", browser)
              and self._mac_ok(mac, f"known:{name}:{subject}:{browser}", self.key))
        return browser if ok else ""

    def _mac_ok(self, mac: str, what: str, key: bytes) -> bool:
        # compared as bytes: compare_digest raises on a str with non-ASCII characters, and a
        # client's code or cookie may hold any
        return hmac.compare_digest(mac.encode("utf-8", "replace"), self._mac(what, key).encode())

    def mint(self, kind: str, ttl: int, subject: "str | None" = None, at: "int | None" = None) -> str:
        """``<exp>.<subject>.<mac>``: the subject is a fresh nonce unless one is given (a person's
        id, for a person's session cookie). ``exp`` is ``ttl`` after ``at``, or after now."""
        exp = str((int(_fd().time.time()) if at is None else at) + ttl)
        nonce = secrets.token_urlsafe(9) if subject is None else subject
        return f"{exp}.{nonce}.{self._mac(f'{kind}:{exp}:{nonce}', self._key_for(kind))}"

    def mint_code(self, ttl: int, subject: "str | None" = None, epoch: int = 0) -> str:
        """A sign-in code: ``<exp>.<nonce>.<mac>``, or ``<exp>.<nonce>.<subject>.<mac>`` with the
        subject under the MAC too, so a code names whom it signs in: a person's id, or OWNER_SUBJECT. An owner code's
        MAC also holds ``epoch``, the owner's login time when its maker was let in (Door._owner_since), so a change of
        the owner's login ends every owner code made before it (check_code)."""
        if subject is None:
            return self.mint("code", ttl)
        exp, nonce = str(int(_fd().time.time()) + ttl), secrets.token_urlsafe(9)
        return f"{exp}.{nonce}.{subject}.{self._mac(self._code_what(exp, nonce, subject, epoch), self.code_key)}"

    @staticmethod
    def _code_what(exp: str, nonce: str, subject: str, epoch: int) -> str:
        if subject == OWNER_SUBJECT:
            return f"owner-code:{exp}:{nonce}:{subject}:{epoch}"
        return f"person-code:{exp}:{nonce}:{subject}"

    def check_code(self, value: str, epoch: int = 0) -> "tuple[bool, str | None]":
        """(valid, the subject it names or None) for a sign-in code of any form. An owner code is valid only while the
        owner's login time is still ``epoch``, the one it was made under (mint_code)."""
        parts = value.split(".")
        if len(parts) == 3:
            return self.check("code", value), None
        if len(parts) != 4:
            return False, None
        exp, nonce, subject, mac = parts
        if subject != OWNER_SUBJECT and not door_people.PERSON_ID_RE.fullmatch(subject):
            return False, None
        ok = (_digits(exp) and len(exp) <= 12 and int(exp) >= _fd().time.time()
              and self._mac_ok(mac, self._code_what(exp, nonce, subject, epoch), self.code_key))
        return ok, (subject if ok else None)

    def use_door_key(self, door_key: bytes, old_window: "tuple[int, int] | None" = None, people=None,
                     window_ended=None, moved_at: int = 0) -> None:
        """Sign sessions and everything else that lasts with a key made from both the door's own key, which only the
        door holds (door_people.door_key), and the owner token's. Whoever holds the owner token alone cannot make a
        cookie for a person and work in their workspace, and a new owner token still ends every
        session, as replacing a leaked one must. It starts from signup_key, so a second call with the same key
        changes nothing.

        So that the move signs nobody out, ``old_window`` (door_people.door_session_key) is the window ``(since,
        until)`` in which a session cookie signed with signup_key before ``since`` still counts: a person's whose
        sign-in it carries is before ``since``, for a person ``people``'s record made before ``since`` and no later
        than that sign-in (person_session), or the owner's made before ``since`` (owner_session). Each is signed
        again with the new key at its first use (Door._slide_session), and no session whose sign-in is from before
        ``since`` sets a login (before_move), nor, by ``moved_at`` (door_people.door_moved_at, the lasting mark of the
        move), one from before the move once the window's record is gone. From ``until`` on no such cookie counts,
        whatever its date, and ``window_ended`` removes the window's record (old_window_open)."""
        self.key = hmac.new(door_key, self.signup_key, "sha256").digest()
        self.old_since, self.old_until = old_window or (0, 0)
        self.moved_at = moved_at or self.old_since
        self._old_people = people
        self._old_window_ended = window_ended

    def mint_signup(self, ttl: int, uses: int) -> str:
        """A sign-up invite's code, ``<exp>.<nonce>.u<uses>.<mac>``: it names no person, because each of its
        ``uses`` makes one at sign-up (Door._signup). Signed as kind ``signup-code`` with the owner token's key
        (Tokens.signup_key), as every sign-up invite has been, so the links already sent keep working."""
        exp, nonce = str(int(_fd().time.time()) + ttl), secrets.token_urlsafe(18)
        return f"{exp}.{nonce}.u{uses}.{self._mac(f'signup-code:{exp}:{nonce}:u{uses}', self.signup_key)}"

    def short_signup(self, code: str) -> str:
        return self.signup_alias(short_id(code), hashlib.sha256(code.encode()).hexdigest())

    def signup_alias(self, invite_id: str, digest: str) -> str:
        """The registry id and a 104-bit tag bound to the original invite's full digest, under the owner token's key as
        the invite itself is (mint_signup)."""
        tag = bytes.fromhex(self._mac(f"signup-alias:{invite_id}:{digest}", self.signup_key))[:13]
        return "i" + base64.urlsafe_b64encode(bytes.fromhex(invite_id) + tag).decode().rstrip("=")

    @staticmethod
    def signup_alias_id(value: str) -> str | None:
        """An untrusted lookup id. Check the entire alias against the corresponding row before using it."""
        if not re.fullmatch(r"i[A-Za-z0-9_-]{26}", value):
            return None
        return base64.urlsafe_b64decode(value[1:] + "==")[:6].hex()

    def signup_uses(self, value: str) -> "tuple[int | None, bool]":
        """(how many people a sign-up code is for, or None when it is not one of this door's; whether it expired)."""
        parts = value.split(".")
        if len(parts) != 4:
            return None, False
        exp, nonce, uses, mac = parts
        # u and up to five digits, as INVITE_USES_MAX needs (it took three once, which refused every link for 1,000)
        if not (_digits(exp) and len(exp) <= 12 and re.fullmatch(r"u[1-9][0-9]{0,4}", uses)
                and self._mac_ok(mac, f"signup-code:{exp}:{nonce}:{uses}", self.signup_key)):
            return None, False
        return int(uses[1:]), int(exp) < _fd().time.time()

    def mint_person(self, pid: str, signed_in: int) -> "tuple[str, int]":
        """A person's session cookie value, ``<exp>.<pid>-<signed_in>.<mac>``, and its life in
        seconds: SESSION_S, but never past PERSON_MAX_S after the sign-in it carries."""
        now = int(_fd().time.time())
        ttl = max(0, min(SESSION_S, signed_in + PERSON_MAX_S - now))
        return self.mint("person", ttl, f"{pid}-{signed_in}"), ttl

    def person_session(self, value: str) -> "tuple[str, int, int] | None":
        """(person id, sign-in time, expiry) of a valid person cookie, or None. A cookie whose
        sign-in is more than PERSON_MAX_S ago is no one's, whatever its expiry says. While the
        old key's window is open (use_door_key), a cookie the owner token's key alone signed counts
        too, but only for a sign-in before the window opened by a person made by then."""
        old = not self.check("person", value)
        if old and not self.check_old("person", value):
            return None
        exp, subject, _ = value.split(".")
        pid, _, signed = subject.partition("-")
        now = _fd().time.time()
        if not (door_people.PERSON_ID_RE.fullmatch(pid) and _digits(signed) and len(signed) <= 12):
            return None
        if not int(signed) - 60 <= now <= int(signed) + PERSON_MAX_S:
            return None
        if old:
            # the person was made before the window opened, and the sign-in is no earlier than that, with the 60
            # seconds of clock leeway the line above allows a sign-in too, and before the window opened
            person = self._old_people.get(pid) if self._old_people is not None else None
            if person is None or not (person.created < self.old_since
                                      and person.created - 60 <= int(signed) < self.old_since):
                return None
        return pid, int(signed), int(exp)

    def before_move(self, signed_in: int) -> "int | None":
        """The second the door moved to its own key (use_door_key) when a session's sign-in ``signed_in`` is from before
        it, else None. The owner token could have made such a session in the old key's window (person_session), so it
        sets no login, which would outlast the window (Door._account; the maintainer via the maintainer). It holds past the
        window's end too, so a request let in just before the end is refused just after it, and a record lost early
        changes nothing."""
        return self.moved_at if signed_in < self.moved_at else None

    def owner_session(self, value: str) -> bool:
        """Whether ``value`` is a valid owner session cookie. While the old key's window is open (use_door_key), one
        the owner token's key alone signed counts too, if it was made before the second the window opened: its expiry
        is then earlier than SESSION_S after that."""
        if self.check(self.OWNER_SESSION, value):
            return True
        return (self.check_old(self.OWNER_SESSION, value)
                and int(value.split(".")[0]) < self.old_since + SESSION_S)

    def old_window_open(self) -> bool:
        """Whether the door still takes a session cookie the owner token's key alone signed (use_door_key). The
        first call at or after the window's end closes it for good, in this door, and removes its record, so no
        later start opens it again. Every cookie check calls this, so the record goes at the first request with a
        cookie after the end, if no start removed it first."""
        if not self.old_until:
            return False
        if _fd().time.time() < self.old_until:
            return True
        self.old_since = self.old_until = 0
        ended, self._old_window_ended = self._old_window_ended, None
        if ended is not None:
            try:
                ended()
            except OSError as exc:
                audit(f"the record of the old key's window could not be removed ({exc.strerror}); the next start "
                      "removes it, and this door takes no cookie of that key")
            else:
                audit(f"the old key's window ended at {_utc(_fd().time.time())}: no cookie the owner token's key "
                      "alone signed signs anyone in from now on")
        return False

    def check_old(self, kind: str, value: str) -> bool:
        """check() with the owner token's key alone, while the old key's window is open, for a person's or the
        owner's session only."""
        return (kind in ("person", self.OWNER_SESSION) and self.key != self.signup_key and self.old_window_open()
                and self.check(kind, value, self.signup_key))

    def csrf(self, session: str) -> str:
        """The console's CSRF token for one session cookie value. It is made from the cookie's nonce, which a
        renewed owner cookie keeps (Door._slide_owner_session), so a console page stays good across a renewal."""
        parts = session.split(".")
        return self._mac(f"csrf:{parts[1] if len(parts) == 3 else session}")

    def csrf_form(self, session: str, given: str) -> str:
        """Which form of this session's CSRF token ``given`` is: "nonce" (Tokens.csrf), "cookie" or "" for none.
        A console page loaded before the token came from the nonce holds one made from the whole cookie value,
        which is still bound to that exact cookie. Its calls never renew the cookie (Door._api), so the page keeps
        working across the deploy until it reloads, the cookie lapses, or another tab's request renews the cookie;
        then its next call is refused and says to reload. Compared as bytes, as _mac_ok does."""
        got = given.encode("utf-8", "replace")
        if hmac.compare_digest(got, self.csrf(session).encode()):
            return "nonce"
        return "cookie" if hmac.compare_digest(got, self._mac(f"csrf:{session}").encode()) else ""

    def check(self, kind: str, value: str, key: "bytes | None" = None) -> bool:
        """Whether ``value`` is a cookie of ``kind`` that has not expired, signed with ``key`` or the kind's own. Each
        check first closes the old key's window once it has ended (old_window_open)."""
        self.old_window_open()
        try:
            exp, nonce, mac = value.split(".")
        except ValueError:
            return False
        return (_digits(exp) and len(exp) <= 12 and int(exp) >= _fd().time.time()
                and self._mac_ok(mac, f"{kind}:{exp}:{nonce}", key or self._key_for(kind)))


def short_id(value: str) -> str:
    """A sign-in code's or session cookie's id for a log line: 12 hex of the sha256 of its nonce,
    the same in every line about it. It cannot sign anyone in."""
    parts = value.split(".")
    return hashlib.sha256((parts[1] if len(parts) in (3, 4) else value).encode()).hexdigest()[:12]


_AUDIT_LOCK = threading.Lock()
# Where audit lines go instead of stdout: a self-hosted studio names its logs/door.log (kernelgod.py:Supervisor.start_door),
# which it rotates, because a line naming a person's id may outlive the person by a bounded time only
# (studio/cloud/docs/PERSON_DATA.md), and the journal that takes a service's stdout keeps lines as long as the box says.

def _session_digest(value: str) -> str:
    """What SIGNED_OUT keeps of a session cookie ``value``: the sha256 of its subject, never the cookie."""
    parts = value.split(".")
    return hashlib.sha256((parts[1] if len(parts) == 3 else "").encode("utf-8", "replace")).hexdigest()


def audit(msg: str) -> None:
    """One line of the door's record of who signed in and who let them, on its stdout (the Modal container's
    log; its request log stays off), or in AUDIT_FILE when one is named. A line never holds a code, a token, a
    cookie or a username. It is one write under a lock, so lines from concurrent requests never merge, and a
    write that fails loses the line, never the sign-in."""
    line = f"front door: {msg}\n"
    try:
        with _AUDIT_LOCK:
            if _fd().AUDIT_FILE is None:
                sys.stdout.write(line)
                sys.stdout.flush()
                return
            fd = os.open(_fd().AUDIT_FILE, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW | os.O_CLOEXEC
                         | os.O_NONBLOCK, 0o600)     # a FIFO planted there refuses rather than hold every sign-in
            try:
                if not stat.S_ISREG(os.fstat(fd).st_mode):
                    return
                os.write(fd, line.encode("utf-8", "replace"))
            finally:
                os.close(fd)
    except (OSError, ValueError):
        pass


def _utc(t: float) -> str:
    return _fd().time.strftime("%Y-%m-%dT%H:%M:%SZ", _fd().time.gmtime(t))


def _shim(base: str) -> bytes:
    """studio/gateway/proxy.py's: the viewer's absolute /api URLs under its mount."""
    return ("<script>(function(){var B=%s;"
            "function fix(u){return (typeof u==='string'&&u.charAt(0)==='/'"
            "&&u.substr(0,2)!=='//'&&u.indexOf(B+'/')!==0)?B+u:u;}"
            "var of=window.fetch;window.fetch=function(u,o){return of.call(window,fix(u),o);};"
            "var ox=XMLHttpRequest.prototype.open;"
            "XMLHttpRequest.prototype.open=function(m,u){var a=[].slice.call(arguments);"
            "a[1]=fix(u);return ox.apply(this,a);};})();</script>"
            % json.dumps(base)).encode()


def _visitor_retry() -> bytes:
    """The script the door puts after _shim in a page of the viewer's that it relays to a visitor (Door._relay), so
    the page comes again by itself after the door's busy answer (VISITOR_ISA_BUSY).

    A fetch that gets that answer is sent again after the seconds its Retry-After names, VISITOR_ISA_RETRIES times at
    most, and the caller gets the last answer. Only a fetch that can be sent again as it was is: one of a URL given
    as text, with no body or a text one. The door's answer is told from a backend's own 503 by its code, so a page
    that tries again itself after its backend's 503 is not made to try more often. A caller that gives up during the
    wait (its AbortSignal) is told at once.

    A browser asks once for a file that a tag or an import names, and a page with one script missing never starts.
    No browser says in the same way how such a file was answered, so when a script or a stylesheet does not load,
    the script asks for that tag's file itself, with the fetch above, which waits out the door's busy answers. When
    the file is there after all, or the door is busy still, the page loads again after the door's wait
    (VISITOR_ISA_RETRY_S), so that a load that fails at once (a module whose import is missing, say) does not spend
    its reloads in a burst. A file that is simply not there (a 404) loads nothing again. The page loads again
    VISITOR_ISA_RELOADS times in VISITOR_ISA_RELOAD_WINDOW_S at most, counted in the tab's sessionStorage, and asks
    for at most four tags' files in one load."""
    return ("<script>(function(){var T=%d,W=%d,R=%d,P=%d,C=%s,K='kg-isa-busy-reloads',of=window.fetch,asks=4;"
            "function busy(r){if(r.status!==503||!r.headers.get('Retry-After'))return Promise.resolve(false);"
            "return r.clone().json().then(function(j){return !!j&&j.code===C;},function(){return false;});}"
            "function wait(s,o){return new Promise(function(ok,no){var g=o&&o.signal,t=setTimeout(ok,s*1000);"
            "if(g)g.addEventListener('abort',function(){clearTimeout(t);no(g.reason);});});}"
            "window.fetch=function(u,o){var n=0;"
            "if(typeof u!=='string'||(o&&o.body!=null&&typeof o.body!=='string'))return of.call(window,u,o);"
            "function go(){return of.call(window,u,o).then(function(r){return busy(r).then(function(b){"
            "if(!b||++n>T)return r;"
            "return wait(Math.min(Math.max(+r.headers.get('Retry-After')||W,1),60),o).then(go);});});}"
            "return go();};"
            "addEventListener('error',function(e){var t=e.target,"
            "u=t&&(t.tagName==='SCRIPT'?t.src:t.tagName==='LINK'?t.href:'');"
            "if(!u||asks<1)return;"
            "asks--;window.fetch(u).then(function(r){var s,n,t0,now=Date.now();"
            "if(asks<0||(!r.ok&&r.status!==503))return;"
            "try{s=(sessionStorage.getItem(K)||'').split(',');n=+s[0]||0;t0=+s[1]||0;"
            "if(now-t0>P*1000){n=0;t0=now;}"
            "if(n>=R)return;sessionStorage.setItem(K,(n+1)+','+t0);}catch(x){return;}"
            "asks=-1;setTimeout(function(){location.reload();},W*1000);},function(){});},true);"
            "})();</script>"
            % (_fd().VISITOR_ISA_RETRIES, _fd().VISITOR_ISA_RETRY_S, _fd().VISITOR_ISA_RELOADS,
               _fd().VISITOR_ISA_RELOAD_WINDOW_S, json.dumps(VISITOR_ISA_BUSY_CODE))).encode()


def load_invites_used(people: "door_people.People | None") -> dict:
    """INVITES_USED beside a writable registry, as {sha256 of a spent code: its expiry}, dropping expired ones.
    A file that cannot be read refuses the start, because forgetting it would make spent invites good again."""
    if people is None or people.read_only:
        return {}
    path = people.path.parent / INVITES_USED
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        raise SystemExit(f"{path} cannot be read ({exc}); move it aside only if no invite is outstanding")
    used = doc.get("used") if isinstance(doc, dict) and doc.get("schema") == "kernelgod-invites-used@1" else None
    if not isinstance(used, dict):
        raise SystemExit(f"{path} is not a kernelgod-invites-used@1 file")
    now = _fd().time.time()
    return {str(d): int(e) for d, e in used.items() if isinstance(e, int) and e >= now}


def load_signed_out(people: "door_people.People | None", directory: "Path | None" = None) -> dict:
    """SIGNED_OUT beside a writable registry, as {sha256 of an ended session's subject: when to forget it},
    dropping the ones whose time has come. A file that cannot be read refuses the start, because forgetting
    it would sign those sessions in again. A door that only reads its registry reads this file too. A door
    without a registry reads it from ``directory`` (make_server's signed_out_dir), and with none of either
    its sign-outs last until it restarts."""
    home = people.path.parent if people is not None else directory
    if home is None:
        return {}
    path = home / SIGNED_OUT
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        raise SystemExit(f"{path} cannot be read ({exc}); move it aside only if nobody signed out in the last "
                         f"{SESSION_S // 86400} days")
    ended = doc.get("sessions") if isinstance(doc, dict) and doc.get("schema") == "kernelgod-signed-out@1" else None
    if not isinstance(ended, dict):
        raise SystemExit(f"{path} is not a kernelgod-signed-out@1 file")
    now = _fd().time.time()
    return {str(d): int(e) for d, e in ended.items() if isinstance(e, int) and e >= now}


def load_invite_counts(people: "door_people.People | None") -> dict:
    """The uses so far of each sign-up invite that still has some left, as {sha256 of the code: [uses, expiry]},
    from INVITES_USED's ``counts``. load_invites_used has refused a file that cannot be read by now."""
    if people is None or people.read_only:
        return {}
    try:
        doc = json.loads((people.path.parent / INVITES_USED).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    counts, now = (doc.get("counts") if isinstance(doc, dict) else None) or {}, _fd().time.time()
    return {str(d): [v[0], v[1]] for d, v in counts.items()
            if isinstance(v, list) and len(v) == 2 and all(isinstance(x, int) for x in v) and v[1] >= now} \
        if isinstance(counts, dict) else {}


def unnamed_invite(row: dict) -> dict:
    """A sign-up invite's list row once nobody it made is left: no people, no owner's note, which may name whom it was
    for (the door's own PUBLIC_LABEL names nobody, and _public_set matches it), and a bare 1 for the second it was used,
    which matched the sign-up's line in the door's log (PERSON_DATA.md). Every reader takes 1 as used."""
    out = dict(row, people=[])
    if out.get("note") and out["note"] != PUBLIC_LABEL:
        out["note"] = ""
    if out.get("used"):
        out["used"] = 1
    return out


def load_invites(people: "door_people.People | None") -> dict:
    """INVITES beside a writable registry, as {id: {person, exp, minted, digest, revoked?}}, dropping those that
    expired over a week ago. A file that cannot be read starts an empty list: it only lists and withdraws, and a
    withdrawal is held by INVITES_USED. A used sign-up invite whose list of people names nobody the registry still
    holds, or a withdrawn one whose list names people, none of them still held, is unnamed (unnamed_invite) and the
    list written once, so a list an older door kept is cleaned at this start, as the door's delete would have cleaned
    it (_frontdoor_signup._forget_in_invites); a withdrawn invite that made nobody keeps its note, and so does a row
    from a door that kept no list of people, because nothing says who it made."""
    if people is None or people.read_only:
        return {}
    path = people.path.parent / INVITES
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        rows = doc.get("invites") if isinstance(doc, dict) and doc.get("schema") == "kernelgod-invites@1" else None
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        rows = None
    if not isinstance(rows, dict):
        print(f"front door: {path} cannot be read, so the invite list starts empty", file=sys.stderr, flush=True)
        return {}
    keep = _fd().time.time() - 7 * 86400
    rows = {str(i): r for i, r in rows.items()
            if isinstance(r, dict) and isinstance(r.get("exp"), int) and r["exp"] >= keep
            and isinstance(r.get("digest"), str)}

    def nobody_left(r):
        made = r.get("people")
        return r.get("person") is None and isinstance(made, list) and (r.get("used") or r.get("revoked") and made) \
            and not any(isinstance(pid, str) and people.get(pid) is not None for pid in made)
    cleaned = {i: unnamed_invite(r) if nobody_left(r) else r for i, r in rows.items()}
    if cleaned != rows:
        try:
            _fd()._write_private_json(path, {"schema": "kernelgod-invites@1", "invites": cleaned})
        except OSError as exc:
            print(f"front door: {path} could not be written ({exc.strerror}), so the notes of invites whose people "
                  "are gone go at its next write", file=sys.stderr, flush=True)
    return cleaned


def load_public_invite(people: "door_people.People | None") -> dict:
    """PUBLIC_INVITE beside a writable registry, as {limit, id, code, before, used}, or {} where the owner set none
    (frontdoor.py Door._public_set). A file that cannot be read as the door writes it starts the door with no public
    invite, and says so: the invite it named still has only its own uses, and the owner's next word on the public
    invite withdraws it and counts the accounts it made."""
    if people is None or people.read_only:
        return {}
    path = people.path.parent / PUBLIC_INVITE
    count = lambda n: isinstance(n, int) and not isinstance(n, bool) and n >= 0      # noqa: E731
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        doc = None
    if not (isinstance(doc, dict) and doc.get("schema") == PUBLIC_INVITE_SCHEMA and count(doc.get("before"))
            and count(doc.get("used")) and (doc.get("limit") is None or count(doc["limit"]))
            and isinstance(doc.get("id"), str) and isinstance(doc.get("code"), str)
            and (not doc["code"] or Tokens.signup_alias_id(doc["code"]) == doc["id"])):
        _fd().audit(f"NO PUBLIC INVITE: {path} cannot be read, so the door started without it and no Welcome shows "
                    "its link. Setting the public invite again with the administrator's command withdraws the invite it named, if that is still "
                    "open, and counts the accounts it made; the count of the public invites that had ended is lost")
        return {}
    return {k: doc[k] for k in ("limit", "id", "code", "before", "used")}


def _spent_and_listed(people) -> dict:
    """INVITES_USED and INVITES as a start loads them, each unexpired used or withdrawn row of the list added to
    the spent codes, so a code stays spent while either file survives."""
    used, invites, counts = load_invites_used(people), load_invites(people), load_invite_counts(people)
    now = _fd().time.time()
    for r in invites.values():
        if (r.get("revoked") or r.get("used")) and r["exp"] >= now and isinstance(r.get("digest"), str):
            used.setdefault(r["digest"], r["exp"])
        elif isinstance(r.get("people"), list) and r["people"] and r["exp"] >= now and r["digest"] not in used:
            # a sign-up invite's uses are never fewer than the people its row says it made
            n = max(len(r["people"]), counts.get(r["digest"], [0])[0])
            if isinstance(r.get("uses"), int) and n >= r["uses"]:
                used[r["digest"]] = r["exp"]
            else:
                counts[r["digest"]] = [n, r["exp"]]
    return {"invites_used": used, "invites": invites,
            "invite_counts": {d: v for d, v in counts.items() if d not in used}}


def _write_private_json(path, doc: dict) -> None:
    """``doc`` as ``path`` (mode 600), whole or not at all, and its directory synced."""
    from rsi_core.io import atomic_write_json
    atomic_write_json(path, doc, create_mode=0o600, fsync_dir=True)


def signin_page(extra: str = "") -> bytes:
    """The sign-in page of a door that keeps logins (delegates template filling to _frontdoor_pages)."""
    return _frontdoor_pages.signin_page(extra, login_words=_fd().FIRST_WORDS["login"])


class ClaimTable:
    """A door's sign-up claims (CLAIM_COOKIE), by the sha256 of each cookie, in memory, under one lock.

    ``rows`` holds the claims sign-ups bound, as [state, expiry, network, person]: pending while the attempt runs,
    made once it made the person, redeeming while a browser is being signed in by it, and spent when its attempt made
    nobody, when it was used, or when a sign-out or an erase ended it. A row goes once it is past its expiry, in order
    of expiry (``expiries``, a heap, so nothing scans the whole table), but never while its attempt or its sign-in
    still runs: that one goes when it ends (end, finish). ``live`` counts the rows not spent, and ``people`` names the
    live rows of each person their attempt made.

    ``revoked`` holds the claims a sign-out carried before any attempt bound them, until each one's own expiry, so a
    sign-up already on its way with one binds nothing. It keeps at most CLAIM_REVOKED_MAX, the oldest
    going first. ``arms`` is the arming budget (may_arm)."""

    def __init__(self):
        self.lock = threading.Lock()
        self.rows: "dict[str, list]" = {}
        self.expiries: "list[tuple[int, str]]" = []
        self.live = 0
        self.people: "dict[str, set[str]]" = {}
        self.revoked: "OrderedDict[str, int]" = OrderedDict()
        self.arms = door_logins.Fails(window_s=60.0)

    # The caller of each underscored method holds the lock.

    def _expire(self, now: float) -> None:
        while self.expiries and self.expiries[0][0] < now:
            expiry, digest = heapq.heappop(self.expiries)
            row = self.rows.get(digest)
            if row is not None and row[1] == expiry and row[0] not in (CLAIM_PENDING, CLAIM_REDEEMING):
                self._remove(digest, row)
        while self.revoked and next(iter(self.revoked.values())) < now:
            self.revoked.popitem(last=False)

    def _spend(self, digest: str, row: list) -> None:
        if row[0] == CLAIM_SPENT:
            return
        row[0] = CLAIM_SPENT
        self.live -= 1
        named = self.people.get(row[3])
        if named is not None:
            named.discard(digest)
            if not named:
                del self.people[row[3]]

    def _remove(self, digest: str, row: list) -> None:
        self._spend(digest, row)
        del self.rows[digest]

    def state(self, digest: str) -> "str | None":
        """The state of claim ``digest``'s row, spent for a claim a sign-out ended, or None for one no attempt bound."""
        with self.lock:
            self._expire(_fd().time.time())
            row = self.rows.get(digest)
            return CLAIM_SPENT if digest in self.revoked else row[0] if row is not None else None

    def begin(self, digest: str, expiry: int, network: str) -> None:
        """Bind claim ``digest`` to a new attempt, pending, or refuse, to be tried again (Door._claim_begin): a claim
        whose attempt runs or made an account refuses a second one (this browser's other post, which must not race
        into a second account); a claim spent by an attempt that made nobody, or by a sign-out, refuses, as does one
        with less than CLAIM_BEGIN_S left, and the page's next ask gives a new one; CLAIMS_MAX live claims refuse,
        rather than make an account that no claim keeps from being lost."""
        now = _fd().time.time()
        with self.lock:
            self._expire(now)
            row = self.rows.get(digest)
            if digest in self.revoked or (row is not None and row[0] == CLAIM_SPENT):
                raise door_people.PeopleRefusal("claim_spent", "That sign-up did not go through. Try again.", 409)
            if row is not None and row[0] == CLAIM_PENDING:
                raise door_people.PeopleRefusal("signup_pending", "Your account is still being made. Wait a moment.",
                                                409)
            if row is not None:
                raise door_people.PeopleRefusal("signup_made", "This browser has made its account already. Sign in "
                                                               "with it.", 409)
            if expiry - now < CLAIM_BEGIN_S:
                raise door_people.PeopleRefusal("claim_old", "That sign-up was sent too late. Try again.", 409)
            if self.live >= _fd().CLAIMS_MAX:
                raise door_people.PeopleRefusal("signups_busy", "The studio is making many accounts just now. Try "
                                                                "again in a minute.", 503)
            self.rows[digest] = [CLAIM_PENDING, expiry, network, ""]
            heapq.heappush(self.expiries, (expiry, digest))
            self.live += 1

    def name(self, digest: str, pid: str) -> None:
        """Name person ``pid`` on pending claim ``digest``, whose attempt has just made them."""
        with self.lock:
            row = self.rows.get(digest)
            if row is not None and row[0] == CLAIM_PENDING:
                row[3] = pid
                self.people.setdefault(pid, set()).add(digest)

    def end(self, digest: str, pid: str) -> bool:
        """The end of claim ``digest``'s attempt, which made person ``pid`` or nobody (''), and whether the claim
        stands, made, so that the attempt's own reply may sign its browser in. Only a pending claim changes, so one
        that a sign-out or an erase ended meanwhile stays spent and does not stand; one that expired
        while its attempt ran goes now, whatever its state, because _expire passed it by then."""
        with self.lock:
            row = self.rows.get(digest)
            if row is None:
                return False
            if row[0] == CLAIM_PENDING and pid and row[3] == pid:
                row[0] = CLAIM_MADE
            elif row[0] == CLAIM_PENDING:
                self._spend(digest, row)
            made = row[0] == CLAIM_MADE
            if row[1] < _fd().time.time():
                self._remove(digest, row)
            return made

    def reserve(self, digest: str, network: str) -> "tuple[list | None, str]":
        """(made claim ``digest``'s row, now redeeming, '') when it may sign in a browser of ``network``; else None
        and why not: "pending" while its attempt runs or another request is signing a browser in by it, "network"
        when it made its account but its sign-up came from another network, and '' when it holds no account to sign
        in to (no attempt bound it, or it is spent or expired)."""
        with self.lock:
            row = self.rows.get(digest)
            if row is None or row[1] < _fd().time.time() or row[0] == CLAIM_SPENT:
                return None, ""
            if row[0] != CLAIM_MADE:
                return None, "pending"
            if row[2] != network:
                return None, "network"
            row[0] = CLAIM_REDEEMING
            return row, ""

    def finish(self, digest: str, row: list) -> bool:
        """The end of a sign-in by claim ``digest`` (reserve gave ``row``), which spends the claim: whether it still
        stands, by a clock read now. A claim that a sign-out or an erase ended meanwhile, or that expired, does not
       ."""
        with self.lock:
            stands = self.rows.get(digest) is row and row[0] == CLAIM_REDEEMING and row[1] >= _fd().time.time()
            if self.rows.get(digest) is row:
                self._spend(digest, row)
                if row[1] < _fd().time.time():
                    self._remove(digest, row)
            return stands

    def drop(self, pid: str, digest: "str | None" = None, expiry: int = 0, unbound_only: bool = False) -> None:
        """End every live claim that names person ``pid`` ('' for none), and claim ``digest`` whatever its state, or,
        with ``unbound_only``, only while no attempt has bound it; a ``digest`` no attempt bound gets a row in
        ``revoked`` until ``expiry``. Whether an attempt has bound it is asked under the lock that binding takes, so
        an attempt that binds it while the caller decides keeps it (round five)."""
        with self.lock:
            self._expire(_fd().time.time())
            for d in self.people.pop(pid, ()) if pid else ():
                row = self.rows.get(d)
                if row is not None:
                    self._spend(d, row)
            if digest is None:
                return
            row = self.rows.get(digest)
            if row is not None:
                if not unbound_only:
                    self._spend(digest, row)
                return
            self.revoked[digest] = expiry
            if len(self.revoked) > _fd().CLAIM_REVOKED_MAX:
                # _expire stops at the first row not yet expired, so a full table first loses every expired row;
                # within the arming budget that always makes room (CLAIM_ARMS)
                now = _fd().time.time()
                for d in [d for d, e in self.revoked.items() if e < now]:
                    del self.revoked[d]
            while len(self.revoked) > _fd().CLAIM_REVOKED_MAX:
                self.revoked.popitem(last=False)

    def spend_person(self, pid: str) -> None:
        """Spend person ``pid``'s claims: a request came in signed in as them, so their sign-up's reply reached a
        browser, and a claim that stayed live would be a credential for nothing. Without the lock
        when they hold none, as nearly every request finds."""
        if pid in self.people:
            self.drop(pid)

    def may_arm(self, network: str) -> bool:
        """Whether the arming budget gives a request from ``network`` a new claim, counting it when it does. A request
        from '' (door_logins.network_of: no address, or one many clients may share) counts toward the whole door's
        alone."""
        at = self.arms.take_at("network " + network, _fd().CLAIM_ARMS_PER_NETWORK) if network else None
        if network and at is None:
            return False
        if self.arms.take("all", _fd().CLAIM_ARMS):
            return True
        if network:
            self.arms.refund("network " + network, at)
        return False


def _object(body: bytes) -> dict:
    try:
        req = json.loads(body or b"{}")
    except ValueError:
        req = None
    if not isinstance(req, dict):
        raise ValueError("a JSON object body")
    return req


def _visitor_isa_take(addr: str, gone=lambda: False) -> bool:
    """Wait at most VISITOR_ISA_WAIT_S for one of ``addr``'s VISITOR_ISA_PER_ADDRESS turns and then one of the door's
    VISITOR_ISA_AT_ONCE (Door._visitor_isa) -> whether this read holds both, which _visitor_isa_give gives back. It
    waits for neither, and says False at once, when VISITOR_ISA_QUEUE of all visitors' reads wait already, or
    VISITOR_ISA_QUEUE_PER_ADDRESS of the address's. A read counts as waiting from here until it holds both turns or
    gives up. It gives up as well once ``gone()`` says its client has left, which it asks at least every
    VISITOR_ISA_LOOK_S while it waits. An address of '' (a door that cannot tell clients apart) takes the door's turn
    alone, and its reads count among all visitors'."""
    until = _fd().time.monotonic() + _fd().VISITOR_ISA_WAIT_S
    look = _fd().VISITOR_ISA_LOOK_S
    with _fd()._VISITOR_ISA_MU:
        waiting = _fd()._VISITOR_ISA_WAITING
        if (sum(waiting.values()) >= _fd().VISITOR_ISA_QUEUE
                or addr and waiting.get(addr, 0) >= VISITOR_ISA_QUEUE_PER_ADDRESS):
            return False
        waiting[addr] = waiting.get(addr, 0) + 1
    try:
        if addr:
            with _fd()._VISITOR_ISA_MU:
                while _fd()._VISITOR_ISA_HELD.get(addr, 0) >= VISITOR_ISA_PER_ADDRESS:
                    left = until - _fd().time.monotonic()
                    if left <= 0 or gone():
                        return False
                    _fd()._VISITOR_ISA_MU.wait(min(left, look))
                _fd()._VISITOR_ISA_HELD[addr] = _fd()._VISITOR_ISA_HELD.get(addr, 0) + 1
        while True:
            left = until - _fd().time.monotonic()
            if _fd()._VISITOR_ISA.acquire(timeout=max(0.0, min(left, look))):
                return True
            if left <= look or gone():
                break
        _visitor_isa_give(addr, door_turn=False)
        return False
    finally:
        with _fd()._VISITOR_ISA_MU:
            still = waiting.pop(addr) - 1
            if still:
                waiting[addr] = still
            _fd()._VISITOR_ISA_MU.notify_all()


def _visitor_isa_give(addr: str, door_turn: bool = True) -> None:
    """Give back what _visitor_isa_take took: the door's turn, unless ``door_turn`` is False, and the address's."""
    if door_turn:
        _fd()._VISITOR_ISA.release()
    if addr:
        with _fd()._VISITOR_ISA_MU:
            left = _fd()._VISITOR_ISA_HELD.pop(addr) - 1
            if left:
                _fd()._VISITOR_ISA_HELD[addr] = left
            _fd()._VISITOR_ISA_MU.notify_all()

