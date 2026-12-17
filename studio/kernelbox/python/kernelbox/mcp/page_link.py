"""The page link: a browser page calls this KernelBox directly, signing every call with a key it
cannot export (docs/PAGE_LINK.md has the protocol and the threat model).

A page makes an ECDSA P-256 key with WebCrypto (``extractable: false``) and swaps a one-time code
for a place on this server's list of linked keys (``POST /page/v1/link``). From then on it signs
each request: method, this server's origin, path, key id, time, nonce, the body's digest and the
boot id of the router process it signs for. The server checks, in this order and before any tool
runs, that the page's Origin is one it serves and the body is within its cap, that the key is
linked, that the time is within WINDOW_S of its clock and after its own start and the boot id is
its own, that the nonce is new for that key, and that the signature verifies. There is no bearer
token in the browser.

Two classes of key, so no key can add or keep anyone by construction. A cell key was linked with a
code the install cell wrote, which took the person's Modal access, so the cell is the one root of
trust: a cell key may call, read the status and the key list, mint a code for another browser, and
revoke any key. A browser key was linked with a code a cell key minted (``/page/v1/code``): it may
call, read the status and the key list, and revoke only itself. The codes have one slot each in
the Dict ``kbox-page-link`` (``code/cell``, ``code/browser``), so a browser code never replaces the
cell's. Linking with a cell code removes every browser key and the pending browser code; revoking a
key removes the browser keys it added and the code it minted. The cell also keeps ``deployed`` and
``installed_by`` in that Dict, which this module never touches.

A ``/page/v1/call`` runs only the tools of PAGE_TOOLS, within PAGE_TOOL_ARGS, as the synthetic
agent ``page:<key id>`` (standard tier, so no admin tool; human class; trusted posture), through
the same argument checks, rate limit and GPU queue an MCP ``tools/call`` takes
(``app._StrictArgsMCP.call_tool_value``). The person's own GPU controls (the warm pools and their
keep-warm windows, every page's queued work, the daily limit, a stop of one warm pool, and a stop
of everything that could cost money) are ``/page/v1/gpu``, one of GPU_ACTIONS per request, run by an injected controller
(``page_gpu.controller``). They are a route and never a page tool, because a KernelScope serve
relays to the page whatever tool calls its page worker streams, so a tool in PAGE_TOOLS is open to
that worker too, while this route is signed only by the page's own UI.

The linked keys are files that only ever grow (``KeyDir``), so a router that is behind can never
undo another's revoke or take-back: on Modal the Volume ``kbox-page-keys``, which only the router
mounts (a Dict entry would expire after 7 days without use, and a key lasts 30); the task store
locally; a temporary directory in tests. The nonces live in this process's memory, and the boot
id (``PageLink.boot_id``) ties each request to the process that remembers its nonce; docs/PAGE_LINK.md
("The boot id", "Threat model") says what that closes and what a request signed without one leaves
open. ``make_page_app`` takes the tool dispatcher too, so a browser test can mount the real routes
over a stub dispatcher."""
from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import hashlib
import hmac
import json
import logging
import math
import os
import re
import secrets
import sys
import threading
import time
from pathlib import Path
from types import MappingProxyType

from rsi_core import http_guard
from rsi_core.io import atomic_write_text

from kernelbox.mcp import limits
from kernelbox.mcp.cpu_pool import CpuPoolBusy
from kernelbox.volume_gate import VolumeBusy, VolumeGate

log = logging.getLogger("kbox.mcp")

PREFIX = "/page/v1/"
LINK_DICT = "kbox-page-link"
#: The two code slots in LINK_DICT, one pending code each: only the install cell writes the first,
#: only a cell key's ``/page/v1/code`` the second.
CELL_SLOT = "code/cell"
BROWSER_SLOT = "code/browser"
CODE_TTL_S = 300
KEY_CLASSES = ("cell", "browser")
#: How far a signed time may be from this server's clock.
WINDOW_S = 60
MAX_KEYS = 32
#: A key unused this long is unlinked.
KEY_IDLE_S = 30 * 86400
#: A key's last use is written at most this often, not on every call.
LAST_USED_EVERY_S = 60
#: The nonces one key may have in memory at once (its calls of the last 2 * WINDOW_S s).
NONCES_PER_KEY = 4096
SMALL_BODY_BYTES = 64 * 1024
LABEL_MAX = 64
DEFAULT_TIMEOUT_S = 300.0
MAX_TIMEOUT_S = 900.0
CORS_MAX_AGE_S = 600
SIGNED_HEADERS = ("x-kbox-key", "x-kbox-time", "x-kbox-nonce", "x-kbox-signature")
#: The router process a request was signed for (``PageLink.boot_id``), sent once the page knows it;
#: a page that has heard no boot id (an installed router from before it) sends none.
BOOT_HEADER = "x-kbox-boot"
TEXT_TAG = "kbox-page-v1"

# The page's tools and their argument rules. A tool or argument added here is open to every linked
# page. No admin tool is ever on it, and the page's agent is standard tier besides.
PAGE_TOOLS = frozenset(("run_cubin_batch", "submit_cubin_batch", "batch_status", "batch_result",
                        "batch_cancel", "profile_cubin", "server_status", "gpu_queue",
                        "gpu_catalog", "gpu_warm"))
# For each key, the set of values it may take, the type its value must have, or ``object`` for any
# value; any other key is refused, even one sent as null. keep_warm_s and posture are not there: the
# server keeps the window and the posture.
_BATCH_ARGS = MappingProxyType({key: object for key in (
    "items", "numscope", "gpu_type", "gpu_task_timeout_s", "priority", "whole_step", "compact",
    "wait_s", "session")})
PAGE_TOOL_ARGS = MappingProxyType({
    "gpu_warm": MappingProxyType({"action": frozenset(("boot", "status")), "gpu_type": str}),
    "run_cubin_batch": _BATCH_ARGS,
    "submit_cubin_batch": MappingProxyType({**_BATCH_ARGS, "placement_wait_s": object})})
#: The synthetic agent of a page's calls is this prefix and its key id.
PAGE_AGENT_PREFIX = "page:"
#: The /page/v1/gpu actions and the keys each takes beside "action"; any other key is refused.
#: docs/PAGE_LINK.md has their answers.
GPU_ACTIONS = MappingProxyType({
    "status": frozenset(), "keep_warm": frozenset(("gpu_type", "keep_warm_s")),
    "cancel": frozenset(("id",)), "limit": frozenset(("usd_per_day",)), "stop": frozenset(),
    "stop_warm": frozenset(("gpu_type", "force"))})
#: The longest a gpu action may take, well inside the 120 s Modal gives a request; each action's
#: own waits are shorter (page_gpu.py).
GPU_TIMEOUT_S = 90.0


def page_arg_refusal(tool: str, args: dict) -> "str | None":
    """Why ``args`` fall outside ``tool``'s rule in PAGE_TOOL_ARGS, or None."""
    rule = PAGE_TOOL_ARGS.get(tool)
    if rule is None:
        return None
    bad = sorted(str(k) for k in args if k not in rule)
    if bad:
        return f"{tool} from a page takes only {', '.join(sorted(rule))}, not {bad[0][:40]!r}"
    for key, allowed in rule.items():
        value = args.get(key)
        if isinstance(allowed, frozenset):
            if not isinstance(value, str) or value not in allowed:
                return f"{tool} from a page takes {key} {' or '.join(sorted(allowed))} only"
        elif value is not None and not isinstance(value, allowed):
            return f"{tool} from a page takes {key} as a {allowed.__name__}"
    return None


# ── the pure core: encodings, key id, the signed text, the signature ─────────


_B64URL_RE = re.compile(r"[A-Za-z0-9_-]*")


def b64url(data: bytes) -> str:
    """base64url without padding, as JWK and WebCrypto write it."""
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def b64url_decode(text, n: "int | None" = None) -> bytes:
    """The bytes of an unpadded base64url ``text`` (``n`` of them when given). Refuses any other
    spelling of the same bytes, so one value has one text."""
    if not isinstance(text, str) or not _B64URL_RE.fullmatch(text) or len(text) % 4 == 1:
        raise ValueError("not unpadded base64url")
    raw = base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))
    if b64url(raw) != text:
        raise ValueError("not the canonical base64url of its bytes")
    if n is not None and len(raw) != n:
        raise ValueError(f"{len(raw)} bytes, not {n}")
    return raw


def jwk_coords(jwk) -> "tuple[bytes, bytes]":
    """(x, y), 32 bytes each, of a P-256 public JWK; ValueError for anything else."""
    if not isinstance(jwk, dict) or jwk.get("kty") != "EC" or jwk.get("crv") != "P-256":
        raise ValueError("the key must be a JWK with kty EC and crv P-256")
    return b64url_decode(jwk.get("x"), 32), b64url_decode(jwk.get("y"), 32)


def key_id(jwk) -> str:
    """base64url(sha256(x || y)), its first 22 characters (132 bits)."""
    x, y = jwk_coords(jwk)
    return b64url(hashlib.sha256(x + y).digest())[:22]


def public_key(jwk):
    """The ``cryptography`` public key of ``jwk``; ValueError when the point is not on P-256."""
    from cryptography.hazmat.primitives.asymmetric import ec
    x, y = jwk_coords(jwk)
    return ec.EllipticCurvePublicNumbers(int.from_bytes(x, "big"), int.from_bytes(y, "big"),
                                         ec.SECP256R1()).public_key()


def body_digest(body: bytes) -> str:
    return b64url(hashlib.sha256(body).digest())


def canonical_text(method: str, origin: str, path: str, kid: str, signed_at: int, nonce: str,
                   body: bytes, boot: "str | None" = None) -> bytes:
    """The UTF-8 text a page signs: with a boot id, a ninth line holds it."""
    lines = (TEXT_TAG, method.upper(), origin.lower(), path, kid, str(int(signed_at)), nonce,
             body_digest(body))
    return "\n".join(lines + ((boot,) if boot is not None else ())).encode("utf-8")


def raw_to_der(sig: bytes) -> bytes:
    """WebCrypto's ECDSA signature (r || s, 32 bytes each) as the DER that ``cryptography`` reads."""
    from cryptography.hazmat.primitives.asymmetric.utils import encode_dss_signature
    if len(sig) != 64:
        raise ValueError("a P-256 signature is 64 bytes")
    return encode_dss_signature(int.from_bytes(sig[:32], "big"), int.from_bytes(sig[32:], "big"))


def verify(jwk, sig: bytes, text: bytes) -> bool:
    """Whether ``sig`` (raw r || s) is ``jwk``'s ECDSA P-256 SHA-256 signature of ``text``."""
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import ec
    try:
        public_key(jwk).verify(raw_to_der(sig), text, ec.ECDSA(hashes.SHA256()))
    except (InvalidSignature, ValueError):
        return False
    return True



# ── one-time codes ───────────────────────────────────────────────────────


def new_code() -> str:
    """43 base64url characters: 32 random bytes."""
    return b64url(secrets.token_bytes(32))


def _digest(code: str) -> str:
    return hashlib.sha256(code.encode("ascii")).hexdigest()


def code_record(code: str, now: float, *, minted_by: "str | None" = None,
                ttl_s: float = CODE_TTL_S) -> dict:
    """What the store keeps of a code: its sha256, never the code; a browser code also names the
    cell key that minted it."""
    rec = {"sha256": _digest(code), "expires": int(now + ttl_s)}
    if minted_by is not None:
        rec["minted_by"] = minted_by
    return rec


def mint_code(store, *, now: "float | None" = None) -> str:
    """A cell code (the install cell writes the same record itself), replacing a pending one.
    -> the code."""
    code = new_code()
    store.put(CELL_SLOT, code_record(code, time.time() if now is None else now))
    return code


def mint_browser_code(store, minted_by: str, *, now: float) -> str:
    """A code for another browser, minted by the cell key ``minted_by``. -> the code."""
    code = new_code()
    store.put(BROWSER_SLOT, code_record(code, now, minted_by=minted_by))
    return code


def _code_ok(rec, digest: str, now: float) -> bool:
    return (isinstance(rec, dict) and isinstance(rec.get("sha256"), str)
            and isinstance(rec.get("expires"), (int, float)) and now < rec["expires"]
            and hmac.compare_digest(rec["sha256"], digest))


def match_slot(store, code: str, now: float) -> "tuple[str, dict] | tuple[None, None]":
    """(the slot whose pending code is ``code``, its record), compared with reads only, so a wrong
    code never touches the store."""
    digest = _digest(code)
    for slot in (CELL_SLOT, BROWSER_SLOT):
        rec = store.get(slot, None)
        if _code_ok(rec, digest, now):
            return slot, rec
    return None, None


def take_code(store, slot: str, code: str, now: float) -> "dict | None":
    """Use ``code`` from ``slot`` once. -> its record, or None when another request took it first.

    The record is taken with an atomic ``pop`` and compared again, so of two requests with the same
    code only the one whose pop returned it succeeds. A record popped in a race that is not this
    code's (a newer code) goes back unless one is there already."""
    popped = store.pop(slot, None)
    if _code_ok(popped, _digest(code), now):
        return popped
    put_back(store, slot, popped, now)
    return None


def put_back(store, slot: str, rec, now: float) -> None:
    """Return a taken, unexpired code record to its slot, unless a newer code is there."""
    if isinstance(rec, dict) and isinstance(rec.get("expires"), (int, float)) \
            and now < rec["expires"]:
        store.put(slot, rec, skip_if_exists=True)


def drop_browser_code(store, minted_by: "set[str]", now: float) -> None:
    """Remove the pending browser code when one of ``minted_by`` minted it."""
    rec = store.get(BROWSER_SLOT, None)
    if not isinstance(rec, dict) or rec.get("minted_by") not in minted_by:
        return
    popped = store.pop(BROWSER_SLOT, None)
    if isinstance(popped, dict) and popped.get("minted_by") not in minted_by:
        put_back(store, BROWSER_SLOT, popped, now)       # a newer code, minted by another key


# ── stores ────────────────────────────────────────────────────────────────


class Unavailable(Exception):
    """The key store cannot be read fresh enough, or a change to it was not saved."""


class KeyNotWritten(Exception):
    """A link wrote no key file (the code may go back to its slot)."""


class KeyDir:
    """The linked keys as files that only ever grow, so no writer can undo another's change: a
    router that is behind (a deploy overlap) can add facts, but never bring a revoked key back or
    undo a take-back.

    - ``keys/<kid>.json``: a key's record, written once, at its link;
    - ``revoked/<kid>``: its revocation, never removed;
    - ``epochs/<ms>``: a take-back (a cell link) at that time; the newest one counts;
    - ``used/<kid>``: its last use, rewritten at most once a minute; losing it is harmless.

    A key is valid while its file exists, it has no revocation, it is a cell key or was linked after
    the newest take-back by a cell key that is not revoked, and it was used within KEY_IDLE_S.

    On Modal the directory is the Volume ``kbox-page-keys``, which only the router mounts:
    ``reload`` pulls what other routers committed, at most RELOAD_S apart, and a read that cannot
    reload when its copy is older refuses (Unavailable) rather than answer from it; ``commit``
    pushes each change, and a change is done only once it is committed. A reload takes the mount
    away while it runs, so the reads and writes of the files go through a gate of this Volume's
    own (volume_gate.py), which keeps them apart from its reloads and commits. With no ``root``
    the keys live in a temporary directory of this process (tests)."""

    RELOAD_S = 5.0

    def __init__(self, root=None, *, commit=None, reload=None, clock=time.monotonic):
        if root is None:
            import tempfile
            root = tempfile.mkdtemp(prefix="kbox-page-keys-")
        self.root = Path(root).expanduser()
        for sub in ("keys", "revoked", "epochs", "used"):
            (self.root / sub).mkdir(mode=0o700, parents=True, exist_ok=True)
        self._commit, self._reload, self._clock = commit, reload, clock
        self._gate = VolumeGate()
        self._lock = threading.Lock()
        self._reloaded_at = -math.inf
        self._bad_logged: set = set()

    # -- the Volume --

    def fresh(self) -> None:
        """Reload when the copy is older than RELOAD_S; Unavailable when that fails."""
        if self._reload is None:
            return
        with self._lock:
            if self._clock() - self._reloaded_at <= self.RELOAD_S:
                return
            try:
                self._gate.reload(self._reload)
            except Exception as exc:                # noqa: BLE001 — refuse, never serve stale
                raise Unavailable(f"reloading the keys failed: {type(exc).__name__}") from None
            self._reloaded_at = self._clock()

    def _save(self) -> None:
        if self._commit is None:
            return
        try:
            self._gate.commit(self._commit)
        except Exception as exc:                    # noqa: BLE001 — the change is not done
            raise Unavailable(f"committing the keys failed: {type(exc).__name__}") from None

    @contextlib.contextmanager
    def _files(self):
        """Inside the Volume's gate, which stays shut only while a reload or a commit runs."""
        try:
            with self._gate.inside():
                yield
        except VolumeBusy:
            raise Unavailable("the keys' volume stayed busy reloading or committing") from None

    # -- facts --

    def _record(self, kid: str) -> "dict | None":
        """The key file of ``kid``, or None (none, or one that is not a key record, logged once)."""
        path = self.root / "keys" / f"{kid}.json"
        try:
            rec = json.loads(path.read_text())
        except FileNotFoundError:
            return None
        except (OSError, ValueError):
            rec = None
        jwk = rec.get("jwk") if isinstance(rec, dict) else None
        try:
            ok = jwk is not None and key_id(jwk) == kid and rec.get("class") in KEY_CLASSES
        except ValueError:
            ok = False
        if not ok:
            if kid not in self._bad_logged:
                self._bad_logged.add(kid)
                log.error("page: %s is not a key record; it counts as no key", path)
            return None
        return rec

    def exists(self, kid: str) -> bool:
        with self._files():
            return (self.root / "keys" / f"{kid}.json").exists()

    def _revoked(self, kid: str) -> bool:
        return (self.root / "revoked" / kid).exists()

    def _epoch(self) -> float:
        newest = 0
        for p in (self.root / "epochs").iterdir():
            if p.name.isdigit():
                newest = max(newest, int(p.name))
        return newest / 1000.0

    def _last_use(self, kid: str, rec: dict) -> float:
        try:
            used = float((self.root / "used" / kid).read_text())
        except (OSError, ValueError):
            used = 0.0
        return max(_number(rec.get("created")), used if math.isfinite(used) else 0.0)

    def _valid(self, kid: str, rec, now: float, epoch: float) -> "dict | None":
        if rec is None or self._revoked(kid):
            return None
        if rec["class"] == "browser":
            adder = rec.get("added_by")
            if _number(rec.get("created")) <= epoch or not isinstance(adder, str) \
                    or not _KID_RE.fullmatch(adder) or self._revoked(adder) \
                    or (self._record(adder) or {}).get("class") != "cell":
                return None
        last = self._last_use(kid, rec)
        if now - last > KEY_IDLE_S:
            return None
        return dict(rec, last_used=last)

    def get(self, kid: str, now: float) -> "dict | None":
        """``kid``'s record when it is valid now (with ``last_used``), else None."""
        self.fresh()
        with self._files():
            return self._valid(kid, self._record(kid), now, self._epoch())

    def valid(self, now: float) -> dict:
        """Every valid key: ``{kid: record}``."""
        self.fresh()
        with self._files():
            epoch, out = self._epoch(), {}
            for p in (self.root / "keys").glob("*.json"):
                kid = p.name[:-5]
                if _KID_RE.fullmatch(kid):
                    rec = self._valid(kid, self._record(kid), now, epoch)
                    if rec is not None:
                        out[kid] = rec
        return out

    # -- changes --

    def _create(self, path: Path, text: str) -> None:
        """Write ``path`` once: FileExistsError when it is there already."""
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())

    def link(self, kid: str, record: dict, *, take_back: bool) -> None:
        """Write a new key (and, for a cell link, a take-back at its time first), then commit.
        KeyNotWritten when no key file was written; Unavailable when it was but is not saved."""
        try:
            with self._gate.inside():
                if take_back:
                    try:
                        self._create(self.root / "epochs" / str(int(record["created"] * 1000)),
                                     "")
                    except FileExistsError:
                        pass                        # a take-back at the same millisecond
                self._create(self.root / "keys" / f"{kid}.json",
                             json.dumps(record, separators=(",", ":")))
        except (OSError, VolumeBusy) as exc:        # FileExistsError: linked meanwhile
            raise KeyNotWritten(type(exc).__name__) from exc
        self._save()

    def revoke(self, kid: str) -> None:
        """Mark ``kid`` revoked, for good, and commit (Unavailable when not saved)."""
        with self._files():
            try:
                self._create(self.root / "revoked" / kid, "")
            except FileExistsError:
                pass
        self._save()

    def touch(self, kid: str, now: float) -> None:
        """Record ``kid``'s last use (best effort: losing it only shortens the key's life)."""
        try:
            with self._files():
                atomic_write_text(self.root / "used" / kid, str(int(now)), create_mode=0o600)
            self._save()
        except (OSError, Unavailable) as exc:
            log.warning("page: writing a key's last use failed: %s", exc)

class MemoryStore:
    """A store in this process's memory with a Modal Dict's calls (get, pop, put, items). Values
    are copied in and out, as a Dict serializes them."""

    def __init__(self):
        self._data: dict = {}
        self._lock = threading.Lock()

    def get(self, key, default=None):
        with self._lock:
            return json.loads(self._data[key]) if key in self._data else default

    def pop(self, key, default=None):
        with self._lock:
            raw = self._data.pop(key, None)
        return default if raw is None else json.loads(raw)

    def put(self, key, value, *, skip_if_exists: bool = False) -> bool:
        with self._lock:
            if skip_if_exists and key in self._data:
                return False
            self._data[key] = json.dumps(value)
            return True

    def items(self):
        with self._lock:
            return [(k, json.loads(v)) for k, v in self._data.items()]


class FileStore:
    """A store in a directory (a local ``kbox mcp``), one 0600 file per key, safe across processes:
    ``pop`` renames the file away (atomic), ``put`` replaces it, and ``put(skip_if_exists=True)``
    links it in, which fails when one is there."""

    def __init__(self, directory):
        self.dir = Path(directory).expanduser()
        self.dir.mkdir(mode=0o700, parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        return self.dir / ("k-" + b64url(str(key).encode("utf-8")))

    def get(self, key, default=None):
        try:
            return json.loads(self._path(key).read_text())
        except FileNotFoundError:
            return default

    def pop(self, key, default=None):
        taken = self.dir / f".taken-{secrets.token_hex(8)}"
        try:
            os.rename(self._path(key), taken)
        except FileNotFoundError:
            return default
        try:
            return json.loads(taken.read_text())
        finally:
            taken.unlink(missing_ok=True)

    def put(self, key, value, *, skip_if_exists: bool = False) -> bool:
        try:
            atomic_write_text(self._path(key), json.dumps(value), create_mode=0o600, fsync=False,
                              overwrite=not skip_if_exists)
        except FileExistsError:
            if not skip_if_exists:
                raise
            return False
        return True

    def items(self):
        out = []
        for path in self.dir.glob("k-*"):
            try:
                out.append((b64url_decode(path.name[2:]).decode("utf-8"),
                            json.loads(path.read_text())))
            except (FileNotFoundError, ValueError):
                continue
        return out



# ── the routes ────────────────────────────────────────────────────────────


class Refusal(Exception):
    """A page request refused: its HTTP status and the ``{"ok": false, ...}`` body."""

    def __init__(self, status: int, code: str, error: str, hint: str = "", **extra):
        super().__init__(f"{code}: {error}")
        self.status = status
        self.body = {"ok": False, "code": code, "error": error, "hint": hint, **extra}


class ToolRefusal(Exception):
    """A dispatched tool's refusal or failure, answered as ``{"ok": false, code, error, hint}``."""

    def __init__(self, code: str, error: str, hint: str = ""):
        super().__init__(f"{code}: {error}")
        self.code, self.error, self.hint = code, error, hint


_KID_RE = re.compile(r"[A-Za-z0-9_-]{22}")
_TIME_RE = re.compile(r"[0-9]{1,12}")


def _unknown_key() -> Refusal:
    return Refusal(401, "unknown_key", "This browser is not linked to this KernelBox",
                   "Link it again with a new code from the install cell, or from a browser the "
                   "install cell linked.")


def _already_linked() -> Refusal:
    return Refusal(409, "already_linked", "This browser is already linked",
                   "It can call this KernelBox now.")


def _bad_code() -> Refusal:
    return Refusal(403, "bad_code", "The code is wrong, used or expired",
                   "Run the install cell again, or get a new code from a browser it linked.")


def _cell_only(what: str) -> Refusal:
    return Refusal(403, "forbidden", f"Only a browser the install cell linked may {what}",
                   "Use a browser you linked with the install cell's link.")


def _label(raw) -> str:
    text = "".join(ch for ch in str(raw or "") if ch.isprintable()).strip()
    return text[:LABEL_MAX] or "browser"


def _json_object(body: bytes) -> dict:
    if not body.strip():
        return {}
    try:
        data = json.loads(body)
    except (ValueError, UnicodeDecodeError):
        raise Refusal(400, "bad_request", "The body is not JSON") from None
    if not isinstance(data, dict):
        raise Refusal(400, "bad_request", "The body must be a JSON object")
    return data


def _number(value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return 0.0
    return float(value)


def _class(rec: dict) -> str:
    return "cell" if rec.get("class") == "cell" else "browser"


class PageLink:
    """The ``/page/v1/*`` routes over injected stores and a tool dispatcher (an ASGI app)."""

    def __init__(self, *, origins, dispatch, link_store, keys_store: KeyDir, scheme=None,
                 clock=time.time, max_call_bytes: int = 64 << 20, bundle_sha256=None,
                 spend_status=None, ready=None, browser_codes: bool = True, gpu=None,
                 cpu_pool=None, body_bytes=None):
        self.origins = frozenset(origins)
        # ``gpu(action, args, *, agent_id)``: the /page/v1/gpu controller; without one (a test's
        # stub dispatcher) the route is not served, as on a KernelBox from before it.
        self.gpu = gpu
        self.cpu_pool = cpu_pool
        # Whether a cell key may mint a code for another browser. A page-only KernelBox mints none: a key
        # a page mints could outlive the page, so every browser links with the install command's code.
        self.browser_codes = browser_codes
        self.dispatch = dispatch
        self.link_store, self.keys = link_store, keys_store
        # On Modal every request reached the router over https, whatever its scope says.
        self.scheme = scheme
        self.clock = clock
        self.max_call_bytes = int(max_call_bytes)
        # The bytes of every body being held, shared with /mcp's (ServerState.body_bytes); with
        # none, no budget.
        self.body_bytes = limits.BodyBytes(0) if body_bytes is None else body_bytes
        self.bundle_sha256 = bundle_sha256
        self.spend_status = spend_status
        self.ready = ready
        self.start = clock()
        # The first whole second wholly after this process's start: anything signed earlier may
        # have reached a router whose nonce memory this one does not have.
        self.floor = math.floor(self.start) + 1
        # This process, drawn here and never at import, so two restores of one memory snapshot
        # differ. A request signed for another boot id was meant for another process, whose nonce
        # memory this one does not have, so it is refused (stale) with this one.
        self.boot_id = b64url(secrets.token_bytes(16))
        self._lock = threading.Lock()
        # key id -> {nonce: (forget at, the request that holds it)} of verified requests. Kept until
        # each nonce's window passes, whatever becomes of the key, so a key revoked and linked again
        # cannot replay what it sent before.
        self._nonces: dict = {}
        # The same for requests still being read and checked: a copy of one is refused as replayed,
        # and they never count toward the key's NONCES_PER_KEY, which only verified requests fill.
        self._reading: dict = {}
        self._swept_at = -math.inf
        self._used_written: dict = {}       # key id -> when this router last wrote its last use
        self._origin_logged = False
        self._keys_lock = asyncio.Lock()
        self._routes = {"link": self._link, "call": self._call, "status": self._status,
                        "code": self._code, "keys": self._keys, "revoke": self._revoke}
        if gpu is not None:
            self._routes["gpu"] = self._gpu

    # -- ASGI --

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            return
        # Every body chunk counts against the bytes all requests together may hold, until this
        # request ends.
        held_receive, give_back = self.body_bytes.hold(receive, _bodies_busy)
        try:
            await self._serve(scope, held_receive, send)
        finally:
            give_back()

    async def _serve(self, scope, receive, send):
        raw_headers = [(bytes(k).decode("latin-1"), bytes(v).decode("latin-1"))
                       for k, v in scope.get("headers", [])]
        dup = http_guard.duplicate_security_header(
            raw_headers, extra_single=frozenset(SIGNED_HEADERS) | {BOOT_HEADER})
        if dup is not None:
            await _send(send, 400, {"ok": False, "code": "bad_request",
                                    "error": f"Duplicate security header: {dup}"})
            return
        path = scope.get("path", "")
        method = scope.get("method", "GET").upper()
        headers = {bytes(k).lower(): bytes(v) for k, v in scope.get("headers", [])}
        if path == PREFIX + "health" and method in ("GET", "HEAD"):
            # For the install cell's wait: no CORS, no names, nothing to fingerprint.
            up = self.ready is None or self.ready()
            await _send(send, 200 if up else 503, {"status": "ok" if up else "starting"})
            return
        origin = headers.get(b"origin", b"").decode("latin-1")
        cors = self._cors(origin)
        try:
            if cors is None:
                raise Refusal(403, "origin", "This page's origin may not use this KernelBox",
                              "Its install cell names the pages that may (KBOX_PAGE_ORIGINS).")
            if method == "OPTIONS":
                await _send(send, 204, None, dict(cors, **{
                    "access-control-allow-methods": "POST",
                    "access-control-allow-headers": ", ".join(
                        ("content-type",) + SIGNED_HEADERS + (BOOT_HEADER,)),
                    "access-control-max-age": str(CORS_MAX_AGE_S)}))
                return
            if method != "POST":
                raise Refusal(405, "bad_request", "The page routes take POST only")
            if scope.get("query_string"):
                raise Refusal(400, "bad_request", "The page routes take no query string")
            handler = self._routes.get(path[len(PREFIX):])
            if handler is None:
                raise Refusal(404, "not_found", "No such page route")
            # Every answer of a link or a verified request names this process, so the page signs
            # its next request for it.
            status, body = 200, dict(await handler(scope, headers, receive), boot_id=self.boot_id)
        except Refusal as r:
            status, body = r.status, r.body
            if r.status in (401, 403):
                log.info("page: %d %s %s", r.status, r.body["code"], path)
        except Exception as exc:                    # noqa: BLE001 — a store failed: say so, with CORS
            log.warning("page: %s failed: %s", path,
                        exc if isinstance(exc, Unavailable) else type(exc).__name__)
            status, body = 503, {"ok": False, "code": "unavailable",
                                 "error": "This KernelBox could not reach its own store",
                                 "hint": "Retry in a moment."}
        await _send(send, status, body, cors or {})

    def _cors(self, origin: str) -> "dict | None":
        """The CORS headers for an allowed ``origin`` (exact match), else None."""
        if not origin or origin not in self.origins:
            return None
        return {"access-control-allow-origin": origin, "vary": "Origin"}

    # -- the request's parts --

    async def _body(self, headers, receive, cap: int) -> bytes:
        self._declared_size(headers, cap)
        chunks, total = [], 0
        while True:
            msg = await receive()
            if msg.get("type") == "http.disconnect":
                raise Refusal(400, "bad_request", "The client left")
            chunk = msg.get("body", b"")
            total += len(chunk)
            if total > cap:
                raise _too_large(cap)
            chunks.append(chunk)
            if not msg.get("more_body", False):
                return b"".join(chunks)

    def _origin_of_server(self, scope, headers) -> str:
        host = headers.get(b"host", b"").decode("latin-1").strip().lower()
        if not host:
            raise Refusal(400, "bad_request", "The request has no Host")
        return f"{self.scheme or scope.get('scheme', 'http')}://{host}"

    def _declared_size(self, headers, cap: int) -> None:
        declared = headers.get(b"content-length")
        if declared is None:
            return
        text = declared.decode("latin-1").strip()
        if not (text and text.isascii() and text.isdigit()):
            raise Refusal(400, "bad_request", "Content-Length is not a number")
        stripped = text.lstrip("0") or "0"
        cap_s = str(max(0, int(cap)))
        if len(stripped) > len(cap_s) or (len(stripped) == len(cap_s) and stripped > cap_s):
            raise _too_large(cap)

    async def _signed(self, scope, headers, receive, cap: int,
                      *, parse_json: bool = False):
        """Verify a signed request: size, key, time and boot id, nonce, signature, in that order.
        The nonce is taken before the body is read, so of two copies of one request in flight the
        second is refused, and given back when the request fails. -> (key id, the key's record,
        the body)."""
        self._declared_size(headers, cap)
        vals = {}
        for name in SIGNED_HEADERS:
            raw = headers.get(name.encode("ascii"))
            if raw is None:
                raise Refusal(400, "bad_request", f"The request is not signed ({name} is missing)")
            vals[name] = raw.decode("latin-1").strip()
        kid = vals["x-kbox-key"]
        if not _KID_RE.fullmatch(kid):
            raise _unknown_key()
        rec = await asyncio.to_thread(self.keys.get, kid, self.clock())
        if rec is None:
            raise _unknown_key()
        jwk = rec["jwk"]
        # Read after the key lookup's await, with no await before the nonce is taken: a time read
        # before it could still pass the window after another request had swept this nonce out
        # of the memory with a later clock, and the copy then ran again.
        now = self.clock()
        if not _TIME_RE.fullmatch(vals["x-kbox-time"]):
            raise Refusal(400, "bad_request", "X-Kbox-Time must be whole Unix seconds")
        signed_at = int(vals["x-kbox-time"])
        if signed_at < self.floor or abs(now - signed_at) > WINDOW_S:
            raise self._stale(now, "The request's time is too far from this KernelBox's clock")
        # A page from before boot ids signs none, and is checked as before (docs/PAGE_LINK.md,
        # "Threat model", says what that leaves open).
        boot = headers.get(BOOT_HEADER.encode("ascii"))
        boot = None if boot is None else boot.decode("latin-1").strip()
        if boot is not None and boot != self.boot_id:
            raise self._stale(now, "The request was signed for another start of this KernelBox")
        nonce = vals["x-kbox-nonce"]
        try:
            b64url_decode(nonce, 16)
        except ValueError:
            raise Refusal(400, "bad_request", "X-Kbox-Nonce must be 16 bytes of base64url") from None
        held = self._take_nonce(kid, nonce, signed_at, now)
        try:
            body = await self._body(headers, receive, cap)
            try:
                sig = b64url_decode(vals["x-kbox-signature"], 64)
            except ValueError:
                sig = b""
            origin = self._origin_of_server(scope, headers)
            method = scope.get("method", "POST")
            path = scope.get("path", "")
            if not self._origin_logged:
                # What the signed text binds, as this router sees it behind its proxy; the first
                # deploy reads it here.
                self._origin_logged = True
                log.info("page: this router signs requests for the origin %s", origin)
            if not sig:
                raise Refusal(401, "bad_signature",
                              "The signature does not match this browser's key")
            pool = self.cpu_pool
            if pool is not None and not getattr(pool, "_closed", False) and len(body) >= 64 << 10:
                try:
                    verified = await pool.run(_verify_signed_payload, method, origin, path,
                                              kid, signed_at, nonce, body, boot, jwk, sig)
                    parsed = await pool.run(_json_object, body) if (verified and parse_json) else None
                except CpuPoolBusy:
                    raise _pool_busy() from None
            else:
                verified = _verify_signed_payload(method, origin, path,
                                                  kid, signed_at, nonce, body, boot, jwk, sig)
                parsed = _json_object(body) if (verified and parse_json) else None
            if not verified:
                raise Refusal(401, "bad_signature",
                              "The signature does not match this browser's key")
            # verified: from now on the nonce counts toward the key's NONCES_PER_KEY
            self._keep_nonce(kid, nonce, signed_at, held, now)
        except BaseException:
            # Nothing ran, so the nonce goes back: its request may come again whole.
            self._give_back_nonce(kid, nonce, held)
            raise
        await self._note_use(kid, rec, now)
        return kid, rec, (parsed if parse_json else body)

    def _stale(self, now: float, error: str) -> Refusal:
        """Sign again with this clock and this process's boot id: one retry mends both."""
        return Refusal(401, "stale", error, "Sign it again with server_time and boot_id.",
                       server_time=max(int(now), self.floor), boot_id=self.boot_id)

    def _take_nonce(self, kid: str, nonce: str, signed_at: int, now: float) -> object:
        """Hold ``nonce`` while its request is read and checked, or refuse it as replayed when it is
        held or kept already. One check under the lock, so two copies in flight cannot both pass
        it. A held nonce never counts toward the key's NONCES_PER_KEY (_keep_nonce), so requests
        that are never verified cannot crowd out the key's own calls. -> this request's hold on
        it, the only thing that can keep it or give it back."""
        with self._lock:
            if now - self._swept_at > WINDOW_S:
                self._swept_at = now
                for k in list(self._nonces):
                    live = {n: e for n, e in self._nonces[k].items() if e[0] > now}
                    if live:
                        self._nonces[k] = live
                    else:
                        del self._nonces[k]
            kept = self._nonces.get(kid, {}).get(nonce, (-math.inf,))[0]
            reading = self._reading.get(kid, {}).get(nonce, (-math.inf,))[0]
            if max(kept, reading) > now:
                raise _replayed()
            held = object()
            self._reading.setdefault(kid, {})[nonce] = (signed_at + WINDOW_S + 1, held)
            return held

    def _keep_nonce(self, kid: str, nonce: str, signed_at: int, held: object, now: float) -> None:
        """Keep the verified request's ``nonce`` until its signed time leaves the window, or refuse
        it busy when the key has kept NONCES_PER_KEY in the window already (its caller then gives
        the nonce back)."""
        with self._lock:
            seen = self._nonces.setdefault(kid, {})
            if len(seen) >= NONCES_PER_KEY:
                for old in [n for n, e in seen.items() if e[0] <= now]:
                    del seen[old]
                if len(seen) >= NONCES_PER_KEY:
                    raise Refusal(429, "busy", "Too many calls from this browser in the last "
                                  "minutes", "Retry in a minute.")
            reading = self._reading.get(kid, {})
            if reading.get(nonce, (None, None))[1] is held:
                del reading[nonce]
                if not reading:
                    del self._reading[kid]
            seen[nonce] = (signed_at + WINDOW_S + 1, held)

    def _give_back_nonce(self, kid: str, nonce: str, held: object) -> None:
        """Forget ``nonce`` only while ``held`` is still what holds or keeps it. A failed copy whose
        own time let its hold lapse never removes the hold of a later copy, which may have run."""
        with self._lock:
            for table in (self._reading, self._nonces):
                seen = table.get(kid, {})
                if seen.get(nonce, (None, None))[1] is held:
                    del seen[nonce]
                    if not seen:
                        del table[kid]

    async def _note_use(self, kid: str, rec: dict, now: float) -> None:
        with self._lock:
            last = self._used_written.get(kid, _number(rec.get("last_used")))
            if now - last < LAST_USED_EVERY_S:
                return
            self._used_written[kid] = now
        # Beside the request rather than before it: the write's Volume commit takes a second or
        # more on Modal, a page's first call after a pause always makes one, and losing the record
        # only shortens the key's life (KeyDir.touch logs the failures it expects).
        def said(fut):
            exc = None if fut.cancelled() else fut.exception()
            if exc is not None:
                log.warning("page: writing key %s's last use failed: %s", kid, type(exc).__name__)
        asyncio.get_running_loop().run_in_executor(None, self.keys.touch, kid, now) \
            .add_done_callback(said)

    # -- routes --

    async def _link(self, scope, headers, receive) -> dict:
        now = self.clock()
        data = _json_object(await self._body(headers, receive, SMALL_BODY_BYTES))
        code, v = data.get("code"), data.get("v")
        if type(v) is not int or v != 1 or not isinstance(code, str):
            raise Refusal(400, "bad_request", 'The link body is {"v": 1, "code", "jwk", "label"}')
        try:
            b64url_decode(code, 32)
        except ValueError:
            raise Refusal(400, "bad_request", "The code is 43 base64url characters") from None
        jwk = data.get("jwk")
        try:
            public_key(jwk)                 # on the curve, or ValueError
            kid = key_id(jwk)
        except (ValueError, TypeError) as exc:
            raise Refusal(400, "bad_request", f"The key is not a P-256 public JWK: {exc}") from None
        slot, code_rec = await asyncio.to_thread(match_slot, self.link_store, code, now)
        if slot is None:
            raise _bad_code()
        cls = "cell" if slot == CELL_SLOT else "browser"
        minted_by = code_rec.get("minted_by") if cls == "browser" else None
        async with self._keys_lock:
            valid = await asyncio.to_thread(self.keys.valid, now)
            if kid in valid:
                raise _already_linked()
            if await asyncio.to_thread(self.keys.exists, kid):
                raise Refusal(409, "retired_key", "This browser's key was unlinked",
                              "Make a new key in this browser and link that one.")
            if cls == "browser" and _class(valid.get(minted_by, {})) != "cell":
                raise _bad_code()           # its cell key was revoked, or is idle
            stays = [k for k, r in valid.items() if cls == "browser" or _class(r) == "cell"]
            if len(stays) >= MAX_KEYS and cls == "browser":
                raise Refusal(409, "keys_full", f"This KernelBox has {MAX_KEYS} linked browsers",
                              "Revoke one first.")
            taken = await asyncio.to_thread(take_code, self.link_store, slot, code, now)
            if taken is None:
                raise _bad_code()
            # The install command's code proves Modal access, so at the cap it makes room by dropping
            # the keys used least recently (a private window's, or a cleared browser's), once its own
            # key is written.
            evict = sorted(stays, key=lambda k: valid[k]["last_used"])[:max(0, len(stays) - MAX_KEYS + 1)]
            x, y = jwk_coords(jwk)
            record = {"jwk": {"kty": "EC", "crv": "P-256", "x": b64url(x), "y": b64url(y)},
                      "label": _label(data.get("label")), "class": cls, "added_by": minted_by,
                      "created": round(now, 3)}
            # The write, the code's return and the browser code's removal all run in one thread
            # that a client leaving cannot stop half-way.
            done = asyncio.ensure_future(asyncio.to_thread(
                self._link_write, kid, record, slot, taken, now, evict))
            done.add_done_callback(_consumed)
            await asyncio.shield(done)
        with self._lock:
            self._used_written.pop(kid, None)
        log.info("page: a %s key was linked", cls)
        spend = self._spend()
        return {"ok": True, "key_id": kid, "server_time": int(now), "class": cls,
                "usd_per_day": spend["usd_per_day"]}

    def _link_write(self, kid: str, record: dict, slot: str, taken: dict, now: float, evict=()) -> None:
        """Link ``kid``, then revoke ``evict``; the code goes back to its slot only when no key file was
        written."""
        try:
            self.keys.link(kid, record, take_back=record["class"] == "cell")
        except KeyNotWritten as exc:
            put_back(self.link_store, slot, taken, now)
            if isinstance(exc.__cause__, FileExistsError):
                raise _already_linked() from None
            raise Unavailable("the key could not be written") from None
        if record["class"] == "cell":
            # The take-back's browser code: a browser key linked with it would predate nothing.
            self.link_store.pop(BROWSER_SLOT, None)
        for old in evict:
            self.keys.revoke(old)

    async def _call(self, scope, headers, receive) -> dict:
        kid, _rec, data = await self._signed(scope, headers, receive, self.max_call_bytes,
                                             parse_json=True)
        tool, args = data.get("tool"), data.get("args", {})
        if not isinstance(tool, str) or tool not in PAGE_TOOLS:
            return _tool_reply("tool", f"{str(tool)[:40]!r} is not a tool a page may call",
                               f"A page calls {', '.join(sorted(PAGE_TOOLS))}.")
        if not isinstance(args, dict):
            return _tool_reply("args", "args must be a JSON object")
        why = page_arg_refusal(tool, args)
        if why is not None:
            return _tool_reply("args", why)
        timeout_s = data.get("timeout_s", DEFAULT_TIMEOUT_S)
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) \
                or not 0 < timeout_s <= MAX_TIMEOUT_S:
            return _tool_reply("args", f"timeout_s must be a number of seconds up to "
                                       f"{MAX_TIMEOUT_S:g}")
        try:
            result = await asyncio.wait_for(
                self.dispatch(tool, args, timeout_s=float(timeout_s),
                              agent_id=PAGE_AGENT_PREFIX + kid),
                timeout=float(timeout_s))
        except asyncio.TimeoutError:
            return _tool_reply("timeout", f"{tool} took longer than its {timeout_s:g} s",
                               "Ask for a longer timeout_s, or use submit_cubin_batch.")
        except ToolRefusal as exc:
            return _tool_reply(exc.code, exc.error, exc.hint)
        except Exception as exc:                    # noqa: BLE001 — answered, never a bare 500
            log.warning("page: %s failed: %s", tool, type(exc).__name__)
            return _tool_reply("tool_error", f"{tool} failed: {type(exc).__name__}")
        return {"ok": True, "result": result}

    async def _status(self, scope, headers, receive) -> dict:
        kid, rec, _body = await self._signed(scope, headers, receive, SMALL_BODY_BYTES)
        try:
            catalog = await self.dispatch("gpu_catalog", {}, timeout_s=30.0,
                                          agent_id=f"page:{kid}")
        except Exception as exc:                    # noqa: BLE001 — the status still answers
            log.warning("page: gpu_catalog for a status failed: %s", type(exc).__name__)
            catalog = None
        return {"ok": True, "key_id": kid, "class": _class(rec), "server_time": int(self.clock()),
                "bundle_sha256": self.bundle_sha256, **self._spend(), "gpu_catalog": catalog}

    async def _gpu(self, scope, headers, receive) -> dict:
        """One of GPU_ACTIONS, signed as every route is, run by the controller as the page's agent.
        A change runs to its end in its own task when the page leaves, as a link's write does."""
        kid, _rec, body = await self._signed(scope, headers, receive, SMALL_BODY_BYTES)
        data = _json_object(body)
        action = data.get("action")
        keys = GPU_ACTIONS.get(action) if isinstance(action, str) else None
        if keys is None:
            raise Refusal(400, "bad_request", f"action is one of {', '.join(GPU_ACTIONS)}")
        bad = sorted(str(k) for k in data if k != "action" and k not in keys)
        if bad:
            takes = ", ".join(sorted(keys)) or "nothing else"
            raise Refusal(400, "bad_request", f"{action} takes {takes}, not {bad[0][:40]!r}")
        # Its own task, so the page identity it sets never reaches this request's context.
        run = asyncio.ensure_future(self.gpu(action, {k: data.get(k) for k in keys},
                                             agent_id=PAGE_AGENT_PREFIX + kid))
        if action != "status":
            run.add_done_callback(_consumed)
        try:
            return await asyncio.wait_for(run if action == "status" else asyncio.shield(run),
                                          timeout=GPU_TIMEOUT_S)
        except asyncio.TimeoutError:
            return _tool_reply("timeout", f"{action} took longer than {GPU_TIMEOUT_S:g} s",
                               "Ask for the status to see what it did.")
        except Refusal:
            raise                                   # a body the action cannot take: its status
        except ToolRefusal as exc:
            return _tool_reply(exc.code, exc.error, exc.hint)
        except Exception as exc:                    # noqa: BLE001 — answered, never a bare 500
            log.warning("page: gpu %s failed: %s", action, type(exc).__name__)
            return _tool_reply("gpu_error", f"{action} failed: {type(exc).__name__}",
                               "Retry in a moment.")

    async def _code(self, scope, headers, receive) -> dict:
        kid, rec, _body = await self._signed(scope, headers, receive, SMALL_BODY_BYTES)
        if not self.browser_codes:
            raise Refusal(403, "forbidden", "This KernelBox adds browsers only through the install command",
                          "Run the install command for the other browser's page.")
        if _class(rec) != "cell":
            raise _cell_only("add a browser")
        now = self.clock()
        code = await asyncio.to_thread(mint_browser_code, self.link_store, kid, now=now)
        return {"ok": True, "code": code, "expires": int(now + CODE_TTL_S)}

    async def _keys(self, scope, headers, receive) -> dict:
        kid, _rec, _body = await self._signed(scope, headers, receive, SMALL_BODY_BYTES)
        valid = await asyncio.to_thread(self.keys.valid, self.clock())
        keys = [{"key_id": k, "label": r.get("label") or "browser", "class": _class(r),
                 "added_by": r.get("added_by") if _class(r) == "browser" else None,
                 "created": int(_number(r.get("created"))), "last_used": int(r["last_used"]),
                 "this": k == kid} for k, r in valid.items()]
        return {"ok": True, "keys": sorted(keys, key=lambda k: (k["created"], k["key_id"]))}

    async def _revoke(self, scope, headers, receive) -> dict:
        kid, rec, body = await self._signed(scope, headers, receive, SMALL_BODY_BYTES)
        target = _json_object(body).get("key_id", kid)
        if not isinstance(target, str) or not _KID_RE.fullmatch(target):
            raise Refusal(400, "bad_request", "key_id is a key id from /page/v1/keys")
        if target != kid and _class(rec) != "cell":
            raise _cell_only("revoke another browser")
        now = self.clock()
        async with self._keys_lock:
            valid = await asyncio.to_thread(self.keys.valid, now)
            if target not in valid:
                raise Refusal(404, "not_found", "No linked browser has that key id")
            # The browsers it added go with it: a browser key is valid only while its cell key is.
            gone = [target] + [k for k, r in valid.items() if r.get("added_by") == target]

            def write() -> None:
                self.keys.revoke(target)            # done only once committed
                drop_browser_code(self.link_store, {target}, now)
            done = asyncio.ensure_future(asyncio.to_thread(write))
            done.add_done_callback(_consumed)
            await asyncio.shield(done)
        with self._lock:
            for k in gone:
                self._used_written.pop(k, None)
        log.info("page: %d key(s) revoked (%s)", len(gone),
                 "its own" if target == kid else "another")
        return {"ok": True, "key_id": target, "revoked": gone}

    def _spend(self) -> dict:
        if self.spend_status is None:
            return {"usd_per_day": None, "usd_today": None, "resets_at": None,
                    "usd_ceiling": None}
        return self.spend_status()


def _verify_signed_payload(method: str, origin: str, path: str, kid: str,
                           signed_at: int, nonce: str, body: bytes, boot: str,
                           jwk: dict, sig: bytes) -> bool:
    text = canonical_text(method, origin, path, kid, signed_at, nonce, body, boot)
    return verify(jwk, sig, text)


def _consumed(fut) -> None:
    """A shielded write's outcome, read when its request left before it ended."""
    if not fut.cancelled():
        fut.exception()


def _too_large(cap: int) -> Refusal:
    return Refusal(413, "too_large", f"The request is larger than this KernelBox takes "
                                     f"({cap / (1 << 20):g} MiB)")


def _replayed() -> Refusal:
    return Refusal(401, "replayed", "This request was received already",
                   "Sign each request with a new nonce.")


def _pool_busy() -> Refusal:
    return Refusal(429, "busy", "Server validation pool is busy",
                   "Retry in a second.")


def _bodies_busy() -> Refusal:
    wait = limits.BODY_BUSY_RETRY_S
    return Refusal(503, "busy", "This KernelBox holds as many request bodies as it takes at once",
                   f"Retry in {wait} s.", retry_after_s=wait)


def _tool_reply(code: str, error: str, hint: str = "") -> dict:
    return {"ok": False, "code": code, "error": error, "hint": hint}


async def _send(send, status: int, body, headers=None) -> None:
    raw = b"" if body is None else json.dumps(body, separators=(",", ":")).encode("utf-8")
    hdrs = [(b"cache-control", b"no-store")]
    if body is not None:
        hdrs += [(b"content-type", b"application/json"),
                 (b"content-length", str(len(raw)).encode("ascii"))]
    hdrs += [(k.encode("ascii"), v.encode("latin-1")) for k, v in (headers or {}).items()]
    await send({"type": "http.response.start", "status": status, "headers": hdrs})
    await send({"type": "http.response.body", "body": raw})


# ── wiring ────────────────────────────────────────────────────────────────


def make_page_app(st=None, *, origins, dispatch, link_store, keys_store: KeyDir, scheme=None,
                  clock=time.time, max_call_bytes: "int | None" = None,
                  bundle_sha256: "str | None" = None, browser_codes: "bool | None" = None,
                  gpu=None, cpu_pool=None) -> PageLink:
    """The page routes as an ASGI app. ``dispatch(tool, args, *, timeout_s, agent_id)`` runs a
    tool and returns its value or raises ToolRefusal (``tool_dispatcher`` for the real tools, a
    stub in a test). ``gpu(action, args, *, agent_id)`` runs a /page/v1/gpu action the same way
    (``page_gpu.controller``, a stub, or none: no such route). ``keys_store`` is a KeyDir
    (``KeyDir()`` keeps them in a temp dir). With a ServerState ``st``, the spend cap, the body
    cap, the bundle, the health answer and the GPU controls come from it, and a page-only server
    (KBOX_PAGE_ONLY) mints no browser codes."""
    spend_status = ready = body_bytes = None
    if st is not None:
        if browser_codes is None:
            browser_codes = not st.settings.page_only
        from kernelbox.mcp import page_gpu, spend

        def spend_status():
            return spend.status(st)

        def ready():
            return bool(st.server_config)
        if max_call_bytes is None:
            max_call_bytes = st.settings.max_request_body_bytes
        if bundle_sha256 is None:
            bundle_sha256 = st.settings.bundle_sha256
        if gpu is None:
            gpu = page_gpu.controller(st)
        if cpu_pool is None:
            cpu_pool = getattr(st, "cpu_pool", None)
        body_bytes = getattr(st, "body_bytes", None)
    return PageLink(origins=origins, dispatch=dispatch, link_store=link_store,
                    keys_store=keys_store, scheme=scheme, clock=clock,
                    max_call_bytes=64 << 20 if max_call_bytes is None else max_call_bytes,
                    bundle_sha256=bundle_sha256, spend_status=spend_status, ready=ready,
                    browser_codes=True if browser_codes is None else browser_codes, gpu=gpu,
                    cpu_pool=cpu_pool, body_bytes=body_bytes)


def tool_dispatcher(mcp_app):
    """Run a page tool on ``mcp_app`` (``app._StrictArgsMCP``) as an MCP tools/call runs: the same
    argument checks, validation, rate limit and GPU queue, under the page's synthetic agent."""
    from kernelbox.mcp import auth
    from rsi_core import serve_mode

    async def dispatch(tool: str, args: dict, *, timeout_s: float, agent_id: str):
        # Set in this call's own task (asyncio.wait_for runs it in one), whose context ends with it.
        auth.enter_page_identity(agent_id)
        try:
            with serve_mode.request_scope(False):
                value = await mcp_app.call_tool_value(tool, args)
        except ValueError as exc:                   # refused before the tool ran
            raise ToolRefusal("args", str(exc)) from None
        except Exception as exc:                    # noqa: BLE001 — the SDK's ToolError
            cause = exc.__cause__ or exc
            code = getattr(cause, "code", None)
            if isinstance(code, str) and code:
                raise ToolRefusal(code, str(getattr(cause, "error", None) or cause),
                                  str(getattr(cause, "hint", "") or "")) from None
            raise ToolRefusal("tool_error", str(cause) or type(cause).__name__) from None
        from pydantic_core import to_jsonable_python
        return to_jsonable_python(value)
    return dispatch


def route(page_app, inner=None):
    """``page_app`` on ``/page/v1/*`` and ``inner`` on every other path, or, with no ``inner`` (a
    page-only server), nothing else: a 404 that names the one path served."""
    async def app(scope, receive, send):
        kind = scope.get("type")
        if kind == "http" and scope.get("path", "").startswith(PREFIX):
            await page_app(scope, receive, send)
        elif inner is not None:
            await inner(scope, receive, send)
        elif kind == "lifespan":
            while True:
                msg = await receive()
                if msg["type"] == "lifespan.startup":
                    await send({"type": "lifespan.startup.complete"})
                elif msg["type"] == "lifespan.shutdown":
                    await send({"type": "lifespan.shutdown.complete"})
                    return
        elif kind == "http":
            await _send(send, 404, {"error": "not_found",
                                    "hint": "This KernelBox serves only the page link (/page/v1/)."})
        elif kind == "websocket":
            await send({"type": "websocket.close", "code": 4004})
    return app


def check(s) -> "str | None":
    """Why settings ``s`` cannot serve the page link, or the ceiling of the limit a page sets, as
    asked, or None. Settings only, so the deploy shell can ask it without the server's packages
    (``check_runtime`` asks those)."""
    if s.page_only and not s.page_origins:
        return "KBOX_PAGE_ONLY=1 needs KBOX_PAGE_ORIGINS, the pages that may use this KernelBox"
    # The ceiling bounds the limit a page may set (/page/v1/gpu limit), so it needs a cap to bound.
    if s.gpu_usd_ceiling is not None and s.gpu_usd_per_day is None:
        return ("KBOX_GPU_USD_CEILING needs KBOX_GPU_USD_PER_DAY, the daily GPU spend cap at "
                "the start")
    if s.gpu_usd_per_agent_day is not None and s.gpu_usd_per_day is None:
        return ("KBOX_GPU_USD_PER_AGENT_DAY needs KBOX_GPU_USD_PER_DAY, the daily GPU spend cap it "
                "shares out")
    if s.gpu_usd_ceiling is not None and s.gpu_usd_per_day > s.gpu_usd_ceiling:
        return (f"KBOX_GPU_USD_PER_DAY={s.gpu_usd_per_day:g} is above KBOX_GPU_USD_CEILING="
                f"{s.gpu_usd_ceiling:g}, the highest cap a page may set")
    return None


def check_runtime(s) -> "str | None":
    """Why this process cannot serve the page link that ``s`` asks for, or None. At start, in the
    server's own image: without it no signature could be checked."""
    if not s.page_origins:
        return None
    try:
        from cryptography.hazmat.primitives.asymmetric import ec  # noqa: F401
    except ImportError:
        return "the page link needs the cryptography package to check signatures"
    return None


def serve_routes(st, mcp_app, inner, *, link_store, keys_store, scheme=None):
    """The server's ASGI app with the page routes in front of ``inner`` (None: page only), as
    both entry points (mcp/modal.py, app.serve) mount them."""
    from kernelbox.mcp import auth
    page = make_page_app(st, origins=st.settings.page_origins,
                         dispatch=tool_dispatcher(mcp_app), link_store=link_store,
                         keys_store=keys_store, scheme=scheme)
    # A page that leaves cancels its call, as an MCP client does. The page routes sit in front of the
    # bearer auth, so the removed keep-nothing mark's refusal goes in front of them too.
    return auth.RetiredMarkApp(st, route(auth._CancelOnDisconnectApp(page), inner))


def local_root(s) -> Path:
    """A local server's state dir: its task store (Mode C's default when none is given)."""
    return Path(s.task_store or "~/.cache/kernelbox/mcp").expanduser()


def local_stores(s) -> "tuple[FileStore, KeyDir]":
    """A local server's code store and keys, under its state dir."""
    root = local_root(s) / "page"
    return FileStore(root / "link"), KeyDir(root / "keys")


def main(argv=None) -> int:
    """``python -m kernelbox.mcp.page_link code``: a cell code for a local ``kbox mcp``."""
    ap = argparse.ArgumentParser(prog="python -m kernelbox.mcp.page_link")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("code", help="write a one-time link code for this machine's kbox mcp")
    c.add_argument("--task-store", default=None,
                   help="the server's --task-store (default ~/.cache/kernelbox/mcp)")
    args = ap.parse_args(argv)
    root = Path(args.task_store or "~/.cache/kernelbox/mcp").expanduser() / "page"
    code = mint_code(FileStore(root / "link"))
    print(f"code={code}  (valid {CODE_TTL_S // 60} minutes, once)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
