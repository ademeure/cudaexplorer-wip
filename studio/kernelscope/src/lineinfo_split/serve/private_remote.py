"""A private operation's form, and the retry of session pins older serves left behind.

A private operation against a storeless KernelBox sends its requests as its person's own client id,
and nothing else leaves it (track_calls).

No operation pins anything now. An operation from before the ephemeral KernelBox mode's removal on
2026-11-02 wrote a token-free record of its session (a pin) before sending any input, and a killed one
left its pin for the front to retry, independently of the local bytes. A KernelBox answers session_end
for such a pin with supported: false, because it keeps no session apart, so the pin goes (retry).
"""
from __future__ import annotations

import contextlib
import contextvars
import hashlib
import hmac
import json
import logging
import os
from pathlib import Path
import random
import re
import secrets
import time

from rsi_core import mcp
from rsi_core.io import atomic_write_bytes, atomic_write_json

from .. import nofollow
from ..items import ItemError

_ACTIVE = contextvars.ContextVar("kscope_private_remote", default=None)
_DIR = ".remote-sessions"
_PIN_MAX_BYTES = 64 * 1024   # a pin held a few ids and one digest per held kernel
_PER_PASS = 64          # pins one folder may cost a retry pass, so one person cannot spend the others' share
_PIN_SCAN_MAX = 10_000  # names one pass reads from a pin folder, which its person can fill with any number
_ANY_CLIENT = re.compile(r"p-[0-9a-f]{16}-[0-9a-f]{24}")   # client_id of any kbox_client_id principal
_log = logging.getLogger(__name__)


# This person's backend's own KernelBox client id, which its front computes
# (person_client_id) and hands it at start-up (personal_backend._bootstrap); its forks inherit it.
_PERSON_CLIENT: list = []
_CLIENT_RULE = re.compile(r"[A-Za-z0-9_.@-]{1,64}")
# the front's secret that person_client_id keys on, in the people folder no person's serve can read
_SECRET_NAME = ".kbox-client-key"
_SECRET_BYTES = 32
#: How long a person's KernelBox credential lasts from its making (person_credential's ``until``): the
#: front stops their serve before then, and their next request starts it with a new one (people.py,
#: FORCED_STOP_MARGIN_S)
CREDENTIAL_LIFE_S = 86400


def set_person_client(client) -> None:
    """Keep ``client``, the id the front gave this person's backend, for its operations."""
    if client is not None and not (isinstance(client, str) and _CLIENT_RULE.fullmatch(client)):
        raise ValueError("a person's KernelBox client id must be 1 to 64 letters, digits or _.@-")
    _PERSON_CLIENT[:] = [client] if client else []


def person_client():
    """The id the front gave this person's backend (set_person_client), or None."""
    return _PERSON_CLIENT[0] if _PERSON_CLIENT else None


# The transport reads this process identity through the engine's hook, including after a fork.
from .. import kbox_client as _identity_transport
_identity_transport._person_client_source(person_client)


def storeless_client():
    """The one client id all this person's operations send (track_calls' storeless form): the id
    the front gave this serve, where the KernelBox said it is storeless and answers this serve's
    token as person tier. None in every other form, which sends nothing."""
    from .. import kbox_client
    client = person_client()
    return client if client is not None and kbox_client.private_mode() == "storeless" else None


def person_client_id(secret: bytes, person_key: str) -> str:
    """A person's KernelBox client id: ``k-`` and 32 hex digits of an
    HMAC of their workspace key under the front's secret (front_secret). It is stable for the person
    across restarts, differs between people, and cannot be computed from a login name without the
    secret, which no person's serve holds; the persons' token keeps people apart by this id, which
    each person's own credential names (person_credential)."""
    return "k-" + hmac.new(secret, b"kscope-person-kbox-client\0" + person_key.encode("utf-8", "replace"),
                           hashlib.sha256).hexdigest()[:32]


def person_credential(token: str, client: str, until: int) -> str:
    """A person's own KernelBox credential until the Unix time ``until``: ``kp-<client>.<until>.<mac>``,
    ``<until>`` in 10 digits and the mac the first 32 hex digits of HMAC-SHA256 of ``kbox-person-until``,
    a zero byte, their client id (person_client_id), a zero byte and ``<until>``, keyed by the persons'
    token. KernelBox checks it the same way (kernelbox/mcp/auth.py:person_dated_mac, its twin;
    studio/cloud/tests/test_selfhost_personal_kbox.py holds the two together), refuses it from ``until``
    on, and runs each call that bears it as that client id, whatever X-Kbox-Client says, so a serve that
    holds it can act only as its own person, never holds the persons' token, and a copy of it ends with
    its date."""
    stamp = f"{int(until):010d}"
    mac = hmac.new(token.encode("utf-8"), b"kbox-person-until\0" + client.encode("ascii") + b"\0"
                   + stamp.encode("ascii"), hashlib.sha256)
    return f"kp-{client}.{stamp}.{mac.hexdigest()[:32]}"


def person_kbox(people: tuple, client, until: int) -> tuple:
    """(url, credential until the Unix time ``until``) of the people's KernelBox for the person whose
    client id is ``client``, for their serve's start config, from ``people``, the (url, persons' token)
    pair the front holds (zygote.people_kbox). ("", "") when the install names no people's KernelBox or
    the front has no id for the person, which leaves that serve GPU-off."""
    url, token = people
    if not (url and token and client):
        return "", ""
    return url, person_credential(token, client, until)


def front_secret(people_dir) -> bytes:
    """The front's secret for person_client_id: ``<people>/.kbox-client-key``, made once (mode 600)
    and read back without following a symlink. It is written whole under another name and linked
    into place, so a front starting beside another never reads half of it."""
    path = os.path.join(str(people_dir), _SECRET_NAME)
    if not os.path.lexists(path):
        # linked, never replacing a front's that won the race; its directory entry is synced too,
        # because a secret lost in a crash would change every person's client id
        with contextlib.suppress(FileExistsError):
            atomic_write_bytes(path, secrets.token_bytes(_SECRET_BYTES), create_mode=0o600,
                               overwrite=False, fsync_dir=True)
    data = nofollow.read_regular(path, max_bytes=_SECRET_BYTES)
    if len(data) != _SECRET_BYTES:
        raise ValueError(f"{path} is not a {_SECRET_BYTES}-byte key")
    return data


def client_id(workdir: str) -> str:
    """The KernelBox client id of a private operation's GPU calls: the person's own (person_client),
    the same for each of their operations. An operation that may send only status and catalog queries
    has no such id, or no use for it, so those name this process's own (KBOX_MCP_CLIENT_ID,
    zygote.person_kernelbox), though KernelBox runs every call that bears the person's credential as
    that person's id whatever it names (kernelbox/mcp/auth.py:_person_credential)."""
    active = _ACTIVE.get()
    if active is None or os.path.realpath(workdir) != active.workdir:
        raise ItemError("private_remote_scope_missing", "private remote work has no operation lifetime")
    return person_client() if active.storeless else mcp.client_id()


#: Queries that take no user input. A KernelBox's public status must be readable before admission
#: refuses it, and only these ever reach one that an operation may send nothing to.
_PROTOCOL_QUERIES = frozenset({"session_end", "server_status", "gpu_catalog", "compileiq_capabilities"})


class _Operation:
    def __init__(self, workdir, storeless=False, refused=None):
        self.workdir = os.path.realpath(workdir)
        # going to a storeless KernelBox as the person's own client id (kbox_client.private_mode)
        self.storeless = bool(storeless)
        # the form in which it sends nothing but status and catalog queries (kbox_client.SILENT_FORMS),
        # or None
        self.refused = refused

    def observe(self, tool, url, token, client):
        if not self.refused or tool in _PROTOCOL_QUERIES:
            return
        from ..kbox_client import form_refusal
        refusal = form_refusal(self.refused)
        if refusal is not None:
            raise refusal
        # offline: the transport refuses in the op's own words

    __call__ = observe

    def carry(self, fn, user):
        """A helper that outlives the reply takes its own form when it runs, since the KernelBox
        may have changed its answer by then, and goes as the person with the op's weight."""
        _client, weight = user

        def run(*args, **kwargs):
            with track_calls(self.workdir):
                with mcp.user_client(client_id(self.workdir), weight):
                    return fn(*args, **kwargs)
        return run


@contextlib.contextmanager
def track_calls(workdir: str):
    """Choose the form of one private operation and hold it for the operation's life.

    Its form comes from what the KernelBox last said it is (kbox_client.private_mode, which asks
    once when this process has no answer yet). Against a storeless KernelBox the operation sends its
    requests as its person's own client id. Its runs refuse a KernelBox that keeps runs before they
    are sent (kbox_client._require_storeless_server)."""
    from .. import kbox_client
    # The storeless form needs the id the front gave this serve, and a serve given none (its front
    # could not keep its secret) is refused by name rather than sent under any other id
    # (kbox_client.operation_form). It joins a KernelBox that may not be used, keeps runs, or did not
    # answer: the operation sends nothing but status and catalog queries.
    form = kbox_client.operation_form()
    operation = _Operation(workdir, storeless=form == "storeless",
                           refused=form if form in kbox_client.SILENT_FORMS else None)
    token = _ACTIVE.set(operation)
    try:
        from rsi_core import serve_mode
        with serve_mode.remote_scope(), mcp.observing_calls(operation), \
                kbox_client.private_mode_scope(form):
            yield operation
    finally:
        _ACTIVE.reset(token)


def retry(root, *, principal=None, parked=False, base=None, timeout_s=10.0) -> None:
    """Retry exact sessions; a failed endpoint or missing credential leaves its record intact.

    The unconfined front passes ``principal``, the KernelBox principal of the person who can write
    ``root`` (principal.kbox_client_id), so it ends with the owner's credential only a client id
    of the form that person's operations were given (_owned_clients). For its own folder of parked
    records it passes ``parked``: a record names the principal park checked, and one parked before
    park recorded it must at least have that form. ``base`` is a folder the front owns, and every part of
    ``root`` below it is opened without following a symlink. The person's own serve passes none
    of these for its own records. A pass handles at most _PER_PASS records, stops at its deadline
    and logs one line for whatever stays pending.
    """
    owned = None if principal is None else _owned_clients(principal)
    deadline = time.monotonic() + timeout_s
    pending = []
    try:
        folder = _open_pins(root, base)
    except FileNotFoundError:
        return
    except OSError as exc:
        _log.warning("Private GPU session records in %s are unreadable (%s).", root, type(exc).__name__)
        return
    try:
        for name, _pin, record in _each_pin(folder, owned, parked, deadline, pending):
            try:
                _retry_pin(folder, name, record, deadline)
            except Exception as exc:
                pending.append(exc)
    finally:
        os.close(folder)
    if pending:
        _log.warning("%d private GPU session record(s) in %s remain pending or were refused (first: %s).",
                     len(pending), root, type(pending[0]).__name__)


def _owned_clients(principal):
    """The client ids that a release older than the header's removal gave the operations of
    ``principal``, which is what the pins it left name."""
    return re.compile(re.escape(principal[:24]) + "-[0-9a-f]{24}")


def _open_pins(root, base=None):
    """The pin folder, never through a symlink: its last part when ``base`` is None, else every part below
    ``base``, because a person's serve can rename and replace any folder in their home."""
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC
    if base is None:
        return nofollow.open_nofollow(str(root), flags)
    parts = Path(os.path.relpath(root, base)).parts
    if not parts or parts[0] == os.pardir:
        raise ValueError(f"{root} is not below {base}")
    fd = os.open(base, flags)
    try:
        for part in parts:
            try:
                child = os.open(part, flags | os.O_NOFOLLOW, dir_fd=fd)
            except OSError as exc:
                if exc.errno in nofollow._SYMLINK_ERRNOS:
                    raise nofollow.SymlinkRefused(exc.errno, f"{part} is a symlink; refused", str(root)) from exc
                raise
            os.close(fd)
            fd = child
        return fd
    except BaseException:
        os.close(fd)
        raise


def _each_pin(folder, owned, parked, deadline, refused, limit=_PER_PASS):
    """(name, open file, record) for each valid pin, at most ``limit`` opened and none after
    ``deadline``. A pin that is not a regular file of a valid record of the right client goes to
    ``refused``. Past ``limit``, each pass takes a fresh random sample, so records that fail for good
    never keep the others from their turn."""
    for name in _pin_names(folder, limit):
        if time.monotonic() >= deadline:
            refused.append(TimeoutError("the remote cleanup deadline expired"))
            return
        try:
            with os.fdopen(nofollow.open_regular(name, max_bytes=_PIN_MAX_BYTES, dir_fd=folder), "rb") as pin:
                data = pin.read(_PIN_MAX_BYTES + 1)
                record = json.loads(data)
                if len(data) > _PIN_MAX_BYTES or not isinstance(record, dict) \
                        or not isinstance(record.get("kernels"), list) \
                        or not all(isinstance(record.get(k), str) for k in ("operation", "client", "url_digest", "agent")):
                    raise ValueError("bad private session pin")
                if parked:
                    owned = _owned_clients(record["principal"]) if isinstance(record.get("principal"), str) \
                        else _ANY_CLIENT
                if owned is not None and not owned.fullmatch(record["client"]):
                    raise ValueError("the pin names a client id that this person's operations were never given")
                yield name, pin, record
        except FileNotFoundError:
            continue  # Another exact-session retry already removed it.
        except (OSError, ValueError, RecursionError) as exc:
            refused.append(exc)


def _pin_names(folder, limit):
    """At most ``limit`` pin names of ``folder``, a random sample when it holds more, from a listing that stops
    after _PIN_SCAN_MAX names. The person can write this folder, so it may hold any number of names, and the
    front reads it every few seconds: nothing here keeps the whole listing."""
    sample, pins = [], 0
    with os.scandir(folder) as entries:
        for read, entry in enumerate(entries, 1):
            if read > _PIN_SCAN_MAX:
                _log.warning("A private GPU session folder holds more than %d names; this pass read only those.",
                             _PIN_SCAN_MAX)
                break
            name = entry.name
            if not name.endswith(".json") or name.startswith("."):
                continue
            pins += 1
            if len(sample) < limit:
                sample.append(name)
            elif (slot := random.randrange(pins)) < limit:
                sample[slot] = name     # each pin seen so far stays in the sample with chance limit/pins
    return sample


def _people_config(record):
    """(url, token) of the KernelBox the install names for people, when the pin's session went
    there. A person's backend sends its GPU work there (serve/zygote.py:person_kernelbox), and the
    front, which keeps both names, retries what a killed operation of that backend left."""
    url = os.environ.get("KSCOPE_PERSONAL_KBOX_URL", "").strip()
    token = os.environ.get("KSCOPE_PERSONAL_KBOX_TOKEN", "").strip()
    if url and token and hashlib.sha256(url.encode()).hexdigest() == record.get("url_digest") \
            and mcp.token_fingerprint(token) == record.get("agent"):
        return url, token
    return None


def _retry_pin(folder, name, record, deadline):
    config = mcp.recorded_config(record["url_digest"], record["agent"]) or _people_config(record)
    if config is None:
        raise ValueError("the recorded KernelBox credential is unavailable")
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError("the remote cleanup deadline expired")
    try:
        with mcp.user_client(record["client"]):
            result = mcp.call("session_end", {}, timeout_s=left, config=config, deadline=deadline)
    except mcp.KboxMcpError:
        # A KernelBox may refuse a person's session_end outright (one that keeps runs refuses every
        # call of theirs but server_status). Then it holds no session either.
        if not _keeps_no_session(record, config, deadline):
            raise
        result = {"supported": False}
    # A KernelBox with no ephemeral mode keeps no session apart (supported: false), so the pin has
    # nothing left to end.
    if isinstance(result, dict) and result.get("supported") is False:
        result = dict(result, ended=True)
    if not isinstance(result, dict) or result.get("ended") is not True:
        raise ValueError("KernelBox did not confirm that the session ended")
    with contextlib.suppress(FileNotFoundError):
        os.unlink(name, dir_fd=folder)


def _keeps_no_session(record, config, deadline) -> bool:
    """Whether the pin's KernelBox answers its status now and does not say it is ephemeral, as one
    older than that mode's removal may."""
    left = deadline - time.monotonic()
    if left <= 0:
        return False
    try:
        with mcp.user_client(record["client"]):
            status = mcp.call("server_status", {}, timeout_s=left, config=config, deadline=deadline,
                              keep_open=False)
    except mcp.KboxMcpError:
        return False
    return isinstance(status, dict) and status.get("ok") is not False and status.get("ephemeral") is not True


def park(workdir, root, principal, *, base=None):
    """Durably hand retry records to the front before erasing a person's home.

    Only protocol identifiers survive removal. Kernel names are no longer needed when
    retrying a whole removed workspace, and inputs, endpoint URLs and tokens never enter pins.
    The person can write their pins, so only a regular-file pin that names a client id of
    ``principal``'s operations moves, under a name of the front's choosing and with the principal
    it was checked against. Anything else stays behind to be erased with the home.
    """
    root = Path(root)
    refused = []
    try:
        folder = _open_pins(Path(workdir) / _DIR, base)
    except FileNotFoundError:
        return
    except (NotADirectoryError, nofollow.SymlinkRefused):
        _log.warning("A removed workspace's session records were not a folder.")
        return
    try:
        # No deadline, but at most _PER_PASS records per home, so no one fills the shared folder.
        made = False
        for _name, _pin, record in _each_pin(folder, _owned_clients(principal), False, float("inf"), refused):
            record = {key: record[key] for key in ("operation", "client", "url_digest", "agent")}
            record.update(kernels=[], principal=principal)
            if not made:
                root.mkdir(mode=0o700, exist_ok=True)
                parent = os.open(root.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
                try:
                    os.fsync(parent)
                finally:
                    os.close(parent)
                made = True
            name = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest() + ".json"
            atomic_write_json(str(root / name), record, mode=0o600, fsync=True, fsync_dir=True)
    finally:
        os.close(folder)
    if refused:
        _log.warning("%d session record(s) of a removed workspace were refused (first: %s).",
                     len(refused), type(refused[0]).__name__)
