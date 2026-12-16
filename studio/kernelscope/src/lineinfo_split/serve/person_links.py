"""A people front's share links (install.sh --share-links).

A person shares one kernel by a link that anyone opens with no account, as a compile-only guest. The people front
keeps the links, since each person's serve is jailed and has no store:

- **Making one.** The person's page posts ``share_create``, which the front answers itself (:func:`answer_person`),
  one at a time for each person. It asks the person's own serve for the link's bytes: that serve's ``share_create``
  answers them in a personal workspace whose links are on (share_ops.py), as ``share_store.encode`` makes them. The
  front checks those bytes again, re-encoding them through the same closed projection (``artifact_view.view_of``), and
  keeps them here. A link is a copy, so it never reads or writes the person's workspace again.
- **Its token.** 256 random bits, which name the link in its address (``#share=<token>``) and, when the page reads
  it, in a header (share_store.SHARE_HEADER), never in a URL path or query. Its files are named by the token's
  SHA-256, so no listing of the store shows one. A token signs no one in.
- **Opening one.** Every live link opens for a person, and for a visitor whose door sends the read on
  (``GET api/share``, guests.GuestServe.relay), which makes the visitor's network one of the link's guests. A
  link takes a new network only while fewer than :data:`GUESTS` of its guests have read or built in the last
  :data:`GUEST_WINDOW_S`. A revoked, expired or unknown token gets one answer (:data:`GONE_REPLY`). Every answer
  carries ``no-store`` and ``Referrer-Policy: no-referrer``.
- **A guest's builds.** Every build of a network counts among the builds of each live link that network read or
  built in the last :data:`ATTRIBUTION_S` (:meth:`PersonLinks.build_turn`), :data:`BUILDS_PER_MINUTE` a minute per link,
  and renews that. It keeps a place the network holds among the link's guests, and gives none back. The front keeps each
  link's guests beside it, so a restart still counts their builds. The page sends nothing for it, so no request can
  leave its link out. A build carries only its source, so a network that opened no link builds as any visitor of the
  preview does, under the door's per-network limits: that is all a client that reads a link from one network and builds
  its copy from another meets.
- **Listing and revoking.** ``share_list`` and ``share_revoke`` show and remove the person's own links only. The
  owner alone takes down any one link, a visitor's too, through the door's console (PersonLinks.take_down).
  Erasing, resetting or holding the person revokes them all (PersonalFront.remove, hold), a link being made then
  included, and while the index cannot be read, when no link can be told from another, any of those removes every
  link. A front that starts with links off removes them all (PersonalFront.__init__).
- **The store's two parts.** A temporary account's links, live or detached at its expiry, fill at most
  :data:`TEMPORARY_STORE_MAX_BYTES`, and everyone else's the rest, so neither refuses the other's.

The store's folder exists only while it holds a link, so a people directory with none holds nothing of it. Nothing
here logs a token.
"""
from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import os
import secrets
import threading
import time
from collections import deque

from .. import share_store as _ss

#: how long a link lives from its making; opening it never extends that
KEEP_S = _ss.KEEP_S
#: the live links one person may have, and the bytes all links may take (a link past it is refused, never evicted)
PER_PERSON = 50
STORE_MAX_BYTES = _ss.STORE_MAX_BYTES
GUEST_STORE_MAX_BYTES = STORE_MAX_BYTES // 2
#: the bytes of the links all visitors without an account may make in a day, together: the links of KEEP_S then never
#: fill GUEST_STORE_MAX_BYTES, so visitors from many addresses of one network, which the per-address limits cannot see
#: as one, can stop new visitor links for a day at most, never for a link's whole week. In
#: bytes, so tiny links use it up no sooner than the store itself (the confirm read). Counted from the index's
#: rows, so a restart forgets none.
GUEST_BYTES_PER_DAY = GUEST_STORE_MAX_BYTES * 86400 // KEEP_S
#: what a visitor link counts against GUEST_BYTES_PER_DAY at the least, so a day's tiny links stay a few thousand
#: rows and a week of them never fills INDEX_MAX_BYTES, which would refuse everyone's links (the takedown's read)
GUEST_CHARGE_MIN = 64 << 10
#: the bytes of every link a temporary account made, live or detached at its expiry (detach_all), together: their own
#: part of the store, past which only a temporary account's new link is refused (TEMPORARY_FULL), none evicted. The rest
#: of the store is everyone else's, so a few networks of throwaway accounts never refuse a registered person's link
#:. The door marks a temporary account's requests (people.py TEMPORARY_HEADER).
TEMPORARY_STORE_MAX_BYTES = 1 << 30
#: a link's guests: the networks among them that read or built in the last GUEST_WINDOW_S, and their builds a minute
BUILDS_PER_MINUTE, GUESTS, GUEST_WINDOW_S = 20, 20, 300.0
#: how long a network's builds count on a link after it last read or built it: longer than a pause to edit, short
#: enough that a link read long ago neither counts nor refuses a network's other builds
ATTRIBUTION_S = 3600.0
#: how often, at most, a renewal of a link's guests is written beside it; the front's close writes those held back
SAVE_S = 60.0
#: the front's paths, below the page's base; a link is read by OPEN with its token in share_store.SHARE_HEADER
CREATE, LIST, REVOKE, OPEN = "/api/share_create", "/api/share_list", "/api/share_revoke", "/api/share"
#: a request's body: the page's small JSON
MAX_BODY = 4096
#: the person's serve's answer: a link of at most share_store.MAX_STORED_BYTES, in base64, inside its JSON
MAX_REPLY = 1 << 20
HOP_TIMEOUT_S = 60.0

#: what anyone reads of a token that opens nothing: revoked, expired or never made
GONE = "This shared link has expired or was removed."
FULL = "This link has 20 visitors right now. Try again in a few minutes."
BUSY = "This link's visitors have built 20 times in the last minute. Try again in a minute."
TOO_MANY = "You have 50 share links. Revoke one in Shared links… to make another."
STORE_FULL = "This studio keeps no more share links for now. Try again tomorrow."
TEMPORARY_FULL = ("This studio keeps no more share links from temporary accounts for now. Keep your account with a "
                  "username and a password to share.")
GUESTS_DAY = ("Visitors without an account have made as many share links today as this studio keeps. Try again "
              "tomorrow, or sign in to share.")
BUSY_MAKING = "Your last share link is still being made. Try again in a moment."
CHANGED = "Your account was reset or suspended while this link was made, so it was not kept."
UNREADABLE = "Your workspace answered a link that could not be read."
UNREADABLE_STORE = "Share links cannot be saved because the share index on disk is unreadable."
UNREADABLE_INDEX = "No share link can be found while the share index on disk is unreadable."
INDEX_MAX_BYTES = 64 << 20
#: the headers of every answer about a link, besides no-store: never named in another site's Referer
HEADERS = (("Referrer-Policy", "no-referrer"), ("X-Content-Type-Options", "nosniff"))

_INDEX = "index.json"
_BLOB, _GUESTS = ".json.gz", ".guests"


def _sha(token: str) -> str:
    return hashlib.sha256(token.encode("ascii")).hexdigest()


def _index_bytes(rows: dict) -> bytes:
    """The index as it is written: the size a publish checks against INDEX_MAX_BYTES is then the size a start reads
    back, so no publish can write an index the next start refuses."""
    from rsi_core.io import json_bytes
    return json_bytes(rows, separators=(",", ":"))


def link_token(link) -> "str | None":
    """The token of ``link``: a link's token, or its whole address (share.js linkOf, ``<page>#share=<token>``), whose
    fragment is read as the page reads it (subject.js parseHash), other keys beside ``share`` ignored. Anything else,
    two addresses pasted together included, names no link."""
    if not isinstance(link, str):
        return None
    link = link.strip()
    if "#" in link:
        from urllib.parse import parse_qs
        fragment = link.split("#", 1)[1]
        if "#" in fragment or "://" in fragment or any(c.isspace() for c in fragment):
            return None                                         # more than one address
        shares = parse_qs(fragment, keep_blank_values=True).get("share", [])
        link = shares[0] if len(shares) == 1 else ""            # share= twice, the page and the owner could differ
    return link if _ss.valid_id(link) else None


def _sync_dir(path: str) -> None:
    """Make the names in folder ``path`` durable, so a power loss after a removal never brings a link back. Best
    effort: the change is already in place, so a sync that fails leaves the memory and the disk agreeing."""
    from rsi_core.io import sync_dir
    with contextlib.suppress(OSError):
        sync_dir(path)


def _refusal(status: int, code: str, error: str) -> tuple:
    return status, {"ok": False, "stage": "request", "code": code, "error": error}


GONE_REPLY = _refusal(404, "share_not_found", GONE)


class PersonLinks:
    """The links of one people front, in ``root``: ``index.json`` holds a row per live link, keyed by its token's
    SHA-256 ({token, person, name, created, expires, bytes}), ``<sha>.json.gz`` the link's bytes, and
    ``<sha>.guests`` its guests, a line each of a network tag (the door's keyed hash) and when its builds last
    counted there. The index is written whole after each change, atomically, before the change is made in memory; a
    blob is written before its row, and a link's files are removed after it, so a row always has its blob. One lock
    covers them all. The folder is made with the first link and removed with the last."""

    def __init__(self, root: str, clock=time.time):
        self.root, self.clock = root, clock
        self._mu = threading.Lock()
        self._unreadable = False
        self._rows = self._load()
        self._builds: dict = {}         # sha -> deque of its guests' build times in the last minute
        # sha -> {network: [when it last read the link or built as one of its GUESTS, when its builds last counted
        # there]}: the networks that read or built it in the last ATTRIBUTION_S, at most GUESTS new ones in any
        # GUEST_WINDOW_S, so a few hundred at the most. A restart keeps the second time, and the places start again,
        # as the minute's builds do.
        self._guests: dict = {sha: self._load_guests(sha) for sha in self._rows}
        self._saved: dict = {}          # sha -> when its guests were last written
        self._unsaved: set = set()      # the links whose guests changed since then, which save() writes
        self._making: set = set()       # the people with a link being made now: one at a time each
        self._epochs: dict = {}         # person -> how many times revoke_all ran for them in this process
        with self._mu:
            self._sweep_locked()

    @staticmethod
    def remove_all(root: str) -> None:
        """Remove every link under ``root``: a front that starts with links off keeps none, so an erasure while they
        were off leaves no copy, and turning them on again opens none of before."""
        import shutil
        if os.path.isdir(root) and not os.path.islink(root):
            shutil.rmtree(root)

    # -- the files ----------------------------------------------------------------------
    def _path(self, sha: str, kind: str = _BLOB) -> str:
        return os.path.join(self.root, sha + kind)

    def _load_guests(self, sha: str) -> dict:
        """Link ``sha``'s guests as last written, those whose builds counted in the last ATTRIBUTION_S, none holding a
        place."""
        from ..nofollow import read_regular
        try:
            lines = read_regular(self._path(sha, _GUESTS), max_bytes=1 << 20).decode("ascii").splitlines()
        except (OSError, ValueError):
            return {}
        since, guests = self.clock() - ATTRIBUTION_S, {}
        for line in lines:
            network, _, when = line.partition(" ")
            with contextlib.suppress(ValueError):
                if float(when) > since:
                    guests[network] = [float("-inf"), float(when)]
        return guests

    def _guests_of(self, sha: str, now: float) -> dict:
        """Link ``sha``'s guests, without those whose builds last counted ATTRIBUTION_S ago or more. A place the clock
        has stepped back past lapses, as at a restart, or else it would be held for as long as
        the step. Call under the lock."""
        guests = self._guests.setdefault(sha, {})
        for network, guest in list(guests.items()):
            if now - guest[1] >= ATTRIBUTION_S:
                del guests[network]
            elif guest[0] > now:
                guest[0] = float("-inf")
        return guests

    def _save_guests(self, sha: str, now: float, joined: bool = False) -> None:
        """Write link ``sha``'s guests beside it: at once when a network ``joined`` them, which takes a place, so at
        most GUESTS times in any GUEST_WINDOW_S, and a restart forgets no
        guest; else at most once in SAVE_S, and what waits is written by save() at the front's close. Call under
        the lock."""
        if not joined and 0.0 <= now - self._saved.get(sha, float("-inf")) < SAVE_S:
            self._unsaved.add(sha)
            return
        self._write_guests(sha, now)

    def save(self) -> None:
        """Write the guests of each link that changed since their last write: the front's close calls it, so a restart
        forgets no renewal either. A crash can lose the renewals since a link's last
        write, which on a quiet link can be up to ATTRIBUTION_S old."""
        with self._mu:
            now = self.clock()
            for sha in [sha for sha in self._unsaved if sha in self._rows]:
                self._write_guests(sha, now)
            self._unsaved.clear()

    def _write_guests(self, sha: str, now: float) -> None:
        """Write link ``sha``'s guests beside it. One that cannot be written counts until a restart. The file is not
        synced, since losing it loses only that. Call under the lock."""
        self._saved[sha] = now
        self._unsaved.discard(sha)
        from rsi_core.io import atomic_write_bytes
        text = "".join(f"{network} {counted:.0f}\n" for network, (_place, counted) in self._guests[sha].items())
        with contextlib.suppress(OSError):
            atomic_write_bytes(self._path(sha, _GUESTS), text.encode("ascii"), mode=0o600, fsync=False)

    def _load(self) -> dict:
        """The index as last written; empty when missing. When an existing index is unreadable or oversized, mark
        _unreadable so _sweep_locked preserves existing blobs on disk instead of wiping them."""
        from ..nofollow import read_regular
        path = os.path.join(self.root, _INDEX)
        try:
            raw = read_regular(path, max_bytes=INDEX_MAX_BYTES)
        except FileNotFoundError:
            self._unreadable = False
            return {}
        except OSError as exc:
            self._unreadable = True
            print(f"[share] {path} could not be read ({exc}); keeping existing blobs untouched", flush=True)
            return {}
        try:
            rows = json.loads(raw)
        except (ValueError, RecursionError) as exc:
            self._unreadable = True
            print(f"[share] {path} is malformed ({exc}); keeping existing blobs untouched", flush=True)
            return {}
        if not isinstance(rows, dict):
            self._unreadable = True
            print(f"[share] {path} is not a JSON object; keeping existing blobs untouched", flush=True)
            return {}
        self._unreadable = False
        return {sha: row for sha, row in rows.items() if isinstance(row, dict)}

    def _write_index(self, rows: dict) -> None:
        """``rows`` as the index, or no index and no folder when there are none. The folder is synced each time, so a
        link a revoke or takedown removed stays removed after a power loss; a blob left
        behind is harmless, since no row names it, and the next sweep removes it. The sync is best effort, after the
        index is in place, so a sync that fails never leaves the memory and the disk telling different stories."""
        from rsi_core.io import atomic_write_bytes
        path = os.path.join(self.root, _INDEX)
        if rows:
            os.makedirs(self.root, mode=0o700, exist_ok=True)
            atomic_write_bytes(path, _index_bytes(rows), mode=0o600)
            _sync_dir(self.root)
            return
        with contextlib.suppress(FileNotFoundError):
            os.unlink(path)
            _sync_dir(self.root)
        self._tidy()

    def _tidy(self) -> None:
        """Remove the folder once it holds nothing: not while a blob is left, which the next sweep removes."""
        with contextlib.suppress(OSError):
            os.rmdir(self.root)

    def _sweep_locked(self) -> None:
        """Drop expired rows, then every link file that no row names (a crash between a blob and its row leaves one).
        Skips cleanup when the index could not be loaded so unreadable/oversized indexes never destroy live blobs."""
        if self._unreadable:
            return
        now = self.clock()
        gone = [sha for sha, row in self._rows.items() if row.get("expires", 0) <= now]
        if gone:
            self._drop_locked(gone)
        try:
            names = os.listdir(self.root)
        except FileNotFoundError:
            return
        for name in names:
            if name != _INDEX and name.split(".", 1)[0] not in self._rows:
                with contextlib.suppress(OSError):          # a folder no link makes stays, and the front starts
                    os.unlink(os.path.join(self.root, name))
        if not self._rows:
            self._write_index({})

    def _drop_locked(self, shas) -> None:
        """Remove rows ``shas``: the index first, so a failed write undoes nothing a revoke said it did."""
        self._write_index({sha: row for sha, row in self._rows.items() if sha not in shas})
        for sha in shas:
            self._rows.pop(sha, None)
            self._builds.pop(sha, None)
            self._guests.pop(sha, None)
            self._saved.pop(sha, None)
            self._unsaved.discard(sha)
            for kind in (_BLOB, _GUESTS):
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(self._path(sha, kind))
        if not self._rows:
            self._tidy()

    def _live(self, token) -> "str | None":
        """The row key of a live link, or None for a token that opens nothing. Call under the lock."""
        if not _ss.valid_id(token):
            return None
        sha = _sha(token)
        row = self._rows.get(sha)
        if row is None:
            return None
        if row["expires"] <= self.clock():
            self._drop_locked([sha])
            return None
        return sha

    def _count(self, person: str) -> int:
        now = self.clock()
        return sum(1 for row in self._rows.values() if row["person"] == person and row["expires"] > now)

    # -- a person's links ---------------------------------------------------------------
    def begin(self, person: str) -> tuple:
        """Start making a link of ``person``'s -> (the epoch create() checks, None), or (None, a refusal) while
        another of theirs is being made, so share_create's limits, checked before and counted after, hold for requests
        sent at once, or when they have PER_PERSON links, before their serve is asked anything."""
        with self._mu:
            if person in self._making:
                return None, _refusal(429, "share_busy", BUSY_MAKING)
            if self._count(person) >= PER_PERSON:
                return None, _refusal(429, "share_too_many", TOO_MANY)
            self._making.add(person)
            return self._epochs.get(person, 0), None

    def end(self, person: str) -> None:
        with self._mu:
            self._making.discard(person)

    def _publish_locked(self, person: str, name: str, gz: bytes, *, guest: bool = False,
                        temporary: bool = False) -> tuple:
        """Publish one link blob and index row under self._mu, enforcing the store's two parts (a temporary
        account's links in TEMPORARY_STORE_MAX_BYTES, everyone else's in the rest of STORE_MAX_BYTES) and
        INDEX_MAX_BYTES."""
        if self._unreadable:
            return _refusal(503, "share_store_unreadable", UNREADABLE_STORE)
        held = sum(row["bytes"] for row in self._rows.values() if bool(row.get("temporary")) == temporary)
        if temporary and held + len(gz) > TEMPORARY_STORE_MAX_BYTES:
            return _refusal(507, "share_temporary_full", TEMPORARY_FULL)
        if not temporary and held + len(gz) > STORE_MAX_BYTES - TEMPORARY_STORE_MAX_BYTES:
            return _refusal(507, "share_store_full", STORE_FULL)
        token = secrets.token_urlsafe(32)
        sha, now = _sha(token), int(self.clock())
        row = {"token": token, "person": person, "name": name, "created": now, "expires": now + KEEP_S,
               "bytes": len(gz), **({"guest": True} if guest else {}), **({"temporary": True} if temporary else {})}
        next_rows = {**self._rows, sha: row}
        # Refuse before writing if the index as written would exceed what _load() reads (INDEX_MAX_BYTES).
        if len(_index_bytes(next_rows)) > INDEX_MAX_BYTES:
            return _refusal(507, "share_store_full", STORE_FULL)
        from rsi_core.io import atomic_write_bytes
        os.makedirs(self.root, mode=0o700, exist_ok=True)
        atomic_write_bytes(self._path(sha), gz, mode=0o600)
        try:
            self._write_index(next_rows)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(self._path(sha))
            raise
        self._rows[sha] = row
        # the page says what a link shares (share.js showLink)
        return 200, {"ok": True, "stage": "done", "id": token, "name": name, "expires_at": now + KEEP_S}

    def create(self, person: str, name: str, gz: bytes, epoch: int = 0, *, temporary: bool = False) -> tuple:
        """Keep ``gz`` (share_store.encode's bytes) as a new link of ``person``'s, called ``name``, a ``temporary``
        account's in their part of the store -> (status, reply). Refused past PER_PERSON live links, past that
        person's part of the store or INDEX_MAX_BYTES in all, and when the person was erased, reset or held since
        begin() gave ``epoch``, whose revoke_all this link would otherwise outlive."""
        with self._mu:
            if self._epochs.get(person, 0) != epoch:
                return _refusal(409, "share_person_changed", CHANGED)
            self._sweep_locked()
            if self._count(person) >= PER_PERSON:
                return _refusal(429, "share_too_many", TOO_MANY)
            return self._publish_locked(person, name, gz, temporary=temporary)

    def listing(self, person: str) -> list:
        """``person``'s live links, newest first: {id (the token), name, created, expires_at}."""
        if not person:
            return []
        now = self.clock()
        with self._mu:
            rows = [row for row in self._rows.values() if row["person"] == person and row["expires"] > now]
        return [{"id": row["token"], "name": row["name"], "created": row["created"], "expires_at": row["expires"]}
                for row in sorted(rows, key=lambda row: -row["created"])]

    def revoke(self, person: str, token) -> bool:
        """Remove ``person``'s link ``token``; False when it is not a live link of theirs."""
        if not person:
            return False
        with self._mu:
            sha = self._live(token)
            if sha is None or self._rows[sha]["person"] != person:
                return False
            self._drop_locked([sha])
            return True

    def _read_again_or_remove_all_locked(self) -> bool:
        """An erasure, a reset, a hold or an expiry while the index is unreadable. It reads the index again first, as
        an error at the start may have passed (EMFILE, say), and then goes on as usual ->
        False. Else no link can be told from another, so every link goes, as at a start with links off
        (remove_all) -> True. None of the person's opens again, after the index is mended and the front restarts
        too, and the erasure never says it removed links it could not find. A removal that fails raises, so the
        erasure reports a failure and the door asks again. Call under the lock."""
        rows = self._load()
        if not self._unreadable:
            self._rows, self._guests = rows, {sha: self._load_guests(sha) for sha in rows}
            return False
        PersonLinks.remove_all(self.root)
        try:
            os.lstat(self.root)                 # only "not there" is removed: any other error raises (confirm)
        except FileNotFoundError:
            pass
        else:
            raise OSError(f"{self.root}: the share links could not be removed while their index is unreadable")
        _sync_dir(os.path.dirname(self.root))   # so a power loss never brings the store back (the confirm)
        self._rows, self._builds, self._guests, self._saved, self._unsaved = {}, {}, {}, {}, set()
        self._unreadable = False
        return True

    def revoke_all(self, person: str) -> int:
        """Remove every link of ``person``'s (their erasure or reset, or the owner's hold), and keep none that is
        being made now -> how many were removed. While the index stays unreadable every link goes
        (_read_again_or_remove_all_locked)."""
        if not person:
            return 0
        with self._mu:
            self._epochs[person] = self._epochs.get(person, 0) + 1
            if self._unreadable and self._read_again_or_remove_all_locked():
                return 0
            shas = [sha for sha, row in self._rows.items() if row["person"] == person]
            if shas:
                self._drop_locked(shas)
            return len(shas)

    def detach_all(self, person: str) -> int:
        """Clear ``person`` from every live link of theirs so an expired temporary account's share links live their
        full week without keeping any trace of the deleted person, still in the temporary accounts' part of the store,
        and keep none that is being made now -> how many were detached. While the index stays unreadable every link
        goes instead (_read_again_or_remove_all_locked)."""
        if not person:
            return 0
        with self._mu:
            self._epochs[person] = self._epochs.get(person, 0) + 1
            if self._unreadable and self._read_again_or_remove_all_locked():
                return 0
            count = sum(1 for row in self._rows.values() if row["person"] == person)
            if not count:
                return 0
            updated = {sha: ({**row, "person": ""} if row["person"] == person else row)
                       for sha, row in self._rows.items()}
            self._write_index(updated)
            self._rows = updated
            return count

    def take_down(self, link) -> tuple:
        """The owner's removal of one live link, whoever made it (people_ops.py ``workspaces {take_down}``), with its
        stored build and guests -> (200, {"made_by": "visitor" or "account", "link": its files' name, never the
        token}), the refusal a token that opens nothing gets, or a refusal while the index is unreadable, when no link
        can be found. ``link`` is the token or the link's whole address (link_token)."""
        token = link_token(link)
        with self._mu:
            if self._unreadable:
                return _refusal(503, "share_store_unreadable", UNREADABLE_INDEX)
            sha = self._live(token) if token is not None else None
            if sha is None:
                return GONE_REPLY
            made_by = "visitor" if self._rows[sha].get("guest") else "account"
            self._drop_locked([sha])
        return 200, {"ok": True, "made_by": made_by, "link": sha[:12]}

    def create_guest(self, name: str, gz: bytes) -> tuple:
        """Keep ``gz`` (share_store.encode's bytes) as a new 7-day link made by a compile-only visitor -> (status,
        reply). Refused past GUEST_BYTES_PER_DAY of guest links made in the last day, each counted as at least
        GUEST_CHARGE_MIN, GUEST_STORE_MAX_BYTES of guest
        links, STORE_MAX_BYTES or INDEX_MAX_BYTES in all."""
        with self._mu:
            self._sweep_locked()
            day_ago = self.clock() - 86400
            charge = lambda size: max(size, GUEST_CHARGE_MIN)     # noqa: E731
            if sum(charge(row["bytes"]) for row in self._rows.values() if row.get("guest") and row["created"] > day_ago) \
                    + charge(len(gz)) > GUEST_BYTES_PER_DAY:
                return _refusal(429, "share_guests_day", GUESTS_DAY)
            if sum(row["bytes"] for row in self._rows.values() if row.get("guest")) + len(gz) > GUEST_STORE_MAX_BYTES:
                return _refusal(507, "share_store_full", STORE_FULL)
            return self._publish_locked("", name, gz, guest=True)

    # -- a guest's reads and builds -----------------------------------------------------
    def open(self, token, network: "str | None" = None) -> tuple:
        """(gzip bytes, when it expires) of live link ``token`` and None, or (None, a refusal). A visitor's
        ``network`` becomes one of the link's guests, which it takes only while fewer than GUESTS of them read or
        built in the last GUEST_WINDOW_S, a network among those keeping its place."""
        from ..nofollow import read_regular
        with self._mu:
            sha = self._live(token)
            if sha is None:
                return None, GONE_REPLY
            if network is not None:
                now = self.clock()
                guests = self._guests_of(sha, now)
                place = guests.get(network, [float("-inf")])[0]
                if now - place >= GUEST_WINDOW_S and \
                        sum(1 for seen, _counted in guests.values() if now - seen < GUEST_WINDOW_S) >= GUESTS:
                    return None, _refusal(429, "share_guests_full", FULL)
                joined = network not in guests
                guests[network] = [now, now]
                self._save_guests(sha, now, joined)
            expires = self._rows[sha]["expires"]
            try:
                gz = read_regular(self._path(sha), max_bytes=_ss.MAX_STORED_BYTES)
            except (OSError, ValueError):
                return None, GONE_REPLY
        return (gz, expires), None

    def build_turn(self, network: str) -> "tuple | None":
        """None when network ``network`` may build now, which counts the build among the builds of every live link it
        read or built in the last ATTRIBUTION_S, and renews that; else the refusal of the first such link with
        BUILDS_PER_MINUTE builds in the last minute. A build keeps a place the network holds among a link's guests,
        and gives none back: a guest whose place lapsed reads the link again, under GUESTS, to have
        one. A network that counts on no link builds as any visitor of the preview does."""
        with self._mu:
            now = self.clock()
            # only the links this network is a guest of are pruned, so a build that counts on none scans no guests
            links = [sha for sha, guests in list(self._guests.items())
                     if network in guests and sha in self._rows and self._rows[sha]["expires"] > now
                     and network in self._guests_of(sha, now)]
            for sha in links:
                # a build a minute old goes, and so does any the clock has stepped back past, which would else hold
                # the link's builds for as long as the
                # step: at most BUILDS_PER_MINUTE to look at
                builds = self._builds[sha] = deque(t for t in self._builds.get(sha, ()) if 0.0 <= now - t < 60.0)
                if len(builds) >= BUILDS_PER_MINUTE:
                    return _refusal(429, "share_builds_used", BUSY)
            for sha in links:
                self._builds[sha].append(now)
                guest = self._guests[sha][network]
                guest[:] = [now if now - guest[0] < GUEST_WINDOW_S else guest[0], now]
                self._save_guests(sha, now)
            return None


# -- the front's answers ------------------------------------------------------------------
def handles(command: str, path: str) -> bool:
    """Whether the front answers a person's request itself here."""
    return (command == "POST" and path in (CREATE, LIST, REVOKE)) or (command == "GET" and path == OPEN)


def send_json(handler, status: int, payload) -> None:
    from .guests import answer
    answer(handler, status, payload, HEADERS)


def send_link(handler, links: PersonLinks, network: "str | None" = None) -> None:
    """Answer a read of the link the request's header names (GET api/share): its bundle, gzip-encoded when the client
    takes it, or a refusal. ``network``: a visitor's, which counts among the link's guests (PersonLinks.open)."""
    got, refusal = links.open(handler.headers.get(_ss.SHARE_HEADER, ""), network)
    if refusal is not None:
        return send_json(handler, *refusal)
    gz, expires = got
    try:
        body = gz if handler._accepts_gzip() else _ss.inflate(gz)
    except _ss.ShareRefused:
        return send_json(handler, *GONE_REPLY)
    from email.utils import formatdate
    handler.close_connection = True
    handler.send_response(200)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(body)))
    if body is gz:
        handler.send_header("Content-Encoding", "gzip")
    handler.send_header("Vary", "Accept-Encoding")
    handler.send_header("Expires", formatdate(expires, usegmt=True))
    handler.send_header("Cache-Control", "no-store")
    for name, value in HEADERS:
        handler.send_header(name, value)
    handler.end_headers()
    with contextlib.suppress(OSError):
        handler.wfile.write(body)


def _body(handler, length: int):
    """The request's JSON object, or None for a body that is not one of at most MAX_BODY bytes."""
    if not 0 <= length <= MAX_BODY:
        return None
    handler.body_unread = 0
    try:
        body = json.loads(handler.rfile.read(length) or b"{}")
    except (OSError, ValueError, RecursionError):
        return None
    return body if isinstance(body, dict) else None


def rate_refusal(key: str, addr: str) -> "tuple | None":
    """(429, payload) when share_ops._LIMITS refuses ``key``/``addr``, else None."""
    from . import share_ops
    with share_ops._LIMITS.lock:
        hit = share_ops._LIMITS.refusal(key, addr)
    if hit is None:
        return None
    words, retry = hit
    return 429, {"ok": False, "stage": "request", "code": "share_rate_limited",
                 "error": f"over the limit of {words}; try again in {retry} s",
                 "retry_after_s": retry}


def answer_person(front, handler, key: str, actor, path: str, length: int) -> None:
    """Answer person ``key``'s share request (:func:`handles`) in the people front ``front``."""
    from . import share_ops
    links = front.links
    if handler.command == "GET":
        return send_link(handler, links)
    body = _body(handler, length)
    if body is None:
        return send_json(handler, 400, {"ok": False, "stage": "request", "code": "bad_request",
                                        "error": "a share request is one small JSON object"})
    if path == LIST:
        return send_json(handler, 200, {"ok": True, "links": links.listing(key)})
    if path == REVOKE:
        if not links.revoke(key, body.get("id")):
            return send_json(handler, *GONE_REPLY)
        return send_json(handler, 200, {"ok": True})
    # share_create, one at a time for each person: the person's limits (share_ops.Limits), then their serve's bytes,
    # checked again, then the link. The limits are read and counted inside that one turn, so two requests sent at once
    # cannot both pass them (the confirm read). A person's address at the front is the door's, so the
    # per-address limit counts the person too.
    epoch, refusal = links.begin(key)
    if refusal is not None:
        return send_json(handler, *refusal)
    addr = "person:" + key
    try:
        limited = rate_refusal(key, addr)
        if limited is not None:
            return send_json(handler, *limited)
        status, reply = _bundle_of(front, key, actor, {k: body[k] for k in ("name", "label") if k in body})
        if status != 200:
            return send_json(handler, status, reply)
        try:
            bundle = json.loads(_ss.inflate(base64.b64decode(reply["bundle"], validate=True)))
            _sid, _raw, gz = _ss.encode(bundle)
        except (_ss.ShareRefused, ValueError, TypeError, KeyError, RecursionError):
            return send_json(handler, *_refusal(502, "share_bad_bundle", UNREADABLE))
        # a temporary account's link, by the door's mark on its request, goes in their part of the store
        from .people import TEMPORARY_HEADER
        status, reply = links.create(key, bundle["name"], gz, epoch,
                                     temporary=handler.headers.get(TEMPORARY_HEADER) == "1")
        if status == 200:
            with share_ops._LIMITS.lock:
                share_ops._LIMITS.count(key, addr)
        return send_json(handler, status, reply)
    finally:
        links.end(key)


def _bundle_of(front, key: str, actor, body: dict) -> tuple:
    """(status, reply) of person ``key``'s serve to ``share_create`` ``body``, started first if it is stopped: its
    reply when it answers JSON, else a refusal of the front's. The person waits at the front meanwhile
    (Backend.waiting), so no idle stop cuts the ask."""
    from .people import Unavailable, post_to_serve
    try:
        entry = front.admit(key)
    except Unavailable as exc:
        return _refusal(503, exc.code, str(exc))
    with entry.mu:
        entry.waiting += 1
        activity = {"last_activity": entry.last, "kernel": entry.kernel}
        # the serve it is admitted to: the ask goes only to that serve's socket, which a stop closes, so after a stop,
        # and a serve a request of theirs started since, it is answered as one whose serve went away (people.py:_proxy)
        served = (entry.listener, entry.boot_key)
    try:
        status, raw = post_to_serve(front, entry, CREATE, json.dumps(body).encode(), actor, MAX_REPLY,
                                    HOP_TIMEOUT_S, activity, front._front_word(key), served=served)
        reply = json.loads(raw or b"null")
    except (OSError, ValueError, RecursionError):
        return _refusal(503, "personal_backend_unavailable", "Your workspace is not answering. Try again.")
    finally:
        with entry.mu:
            entry.waiting -= 1
    if not isinstance(reply, dict):
        return _refusal(502, "share_bad_bundle", UNREADABLE)
    if status != 200 or reply.get("stage") != "bundle":
        # the serve's own refusal (no build yet, an imported kernel, a bad name), in its words
        code, error = reply.get("code"), reply.get("error")
        if isinstance(code, str) and isinstance(error, str) and len(code) < 64 and len(error) < 1024:
            return status if 400 <= status < 600 else 502, {"ok": False, "stage": "request", "code": code,
                                                             "error": error}
        return _refusal(502, "share_bad_bundle", UNREADABLE)
    return 200, reply
