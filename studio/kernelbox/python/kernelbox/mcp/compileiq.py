"""Owner-scoped CompileIQ campaigns, shared by KernelScope and ``kbox compileiq``.

Every GPU evaluation goes through run_cubin_batch's admission. A campaign's
files live in ``<artifact store>/compileiq/ciq_<24 hex>/``: a start, once it
is admitted, removes finished campaigns older than ``STORED_KEEP_S``, its
caller's own oldest finished ones past ``MAX_STORED_PER_CLIENT``, and past
``MAX_STORED_PER_TOKEN`` the credential's oldest finished ones among its
caller's own and its other sessions' that finished ``RECYCLE_AFTER_S`` ago
(at most ``MAX_STORED`` in all). On Modal that is the task-store volume,
so every look at it runs inside the task-store gate and every commit outside it
(kernelbox/volume_gate.py). The optional ``compileiq`` package is never imported
here (docs/COMPILEIQ.md).
"""
from __future__ import annotations

import asyncio
import base64
import contextvars
import copy
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
import time
import uuid

from rsi_core.io import atomic_open
from kernelbox import compileiq as ciq
from kernelbox.mcp import auth
from kernelbox.mcp import limits
from kernelbox.volume_gate import GATE

#: Many GPU dispatches over minutes: it queues behind interactive work.
DISPATCH_PRIORITY = "background"
#: One campaign runs per client (a credential, or a subclients token's session),
#: MAX_ACTIVE_PER_TOKEN per credential and MAX_ACTIVE per server. A start past
#: any cap queues, first come first served, within the MAX_QUEUED* caps.
MAX_ACTIVE = 4
MAX_ACTIVE_PER_TOKEN = 3
MAX_QUEUED_PER_CLIENT = 4
MAX_QUEUED_PER_TOKEN = 8
MAX_QUEUED = 16
MAX_STORED = 256
#: Campaigns kept per client and per credential, finished ones included: a start past the client's
#: cap removes its caller's own oldest finished campaigns, past the credential's the oldest finished
#: ones that may go (RECYCLE_AFTER_S), and is refused when too few can (Jobs._room).
MAX_STORED_PER_CLIENT = 16
MAX_STORED_PER_TOKEN = 32
#: A finished campaign whose record is older than this goes at the next start, whoever's it is, and
#: so does a folder with no readable record this old (s).
STORED_KEEP_S = 7 * 24 * 3600.0
#: Past the credential's cap, another session's finished campaign may go once it finished this long
#: ago (s), read from its record's last write: a credential's sessions are often short-lived agents,
#: whose ended sessions would otherwise hold the cap against every new one until STORED_KEEP_S. A
#: fetch of its result does not count, because our clients fetch it as it finishes, long before they
#: use it (kbox compileiq result --out, validate, KernelScope's Validate and Apply).
RECYCLE_AFTER_S = 24 * 3600.0
#: A longer retry hint is re-checked rather than slept through.
RATE_LIMIT_MAX_WAIT_S = 10.0
_REFUSED = "unknown or inaccessible campaign_id"
#: A campaign's id, which is its folder's name: the only names the store makes, reads or removes
_CAMPAIGN_ID = re.compile(r"ciq_[0-9a-f]{24}")


class ServerApi:
    """What a campaign reads from the server, at call time, so a server reset is honoured."""

    def __init__(self, st):
        self.st = st

    @property
    def _artifact_store_dir(self):
        return self.st.artifact_dir

    @property
    def _artifact_post_write_hook(self):
        return self.st.artifact_post_write_hook

    @property
    def _returns_root(self):
        staging = getattr(self.st, "staging_dir", None)
        return None if staging is None else Path(staging).parent

    @property
    def _staging_post_write_hook(self):
        return getattr(self.st, "staging_post_write_hook", None)

    async def prepare_run_cubin_batch(self, items, **kwargs):
        from kernelbox.mcp.tools import run
        return await run.prepare_run_cubin_batch(self.st, items, **kwargs)

    async def run_cubin_batch_tool(self, items, **kwargs):
        from kernelbox.mcp.tools import run
        return await run.run_cubin_batch_tool(self.st, items, **kwargs)

    def hold_staged(self, payloads):
        from kernelbox.mcp.tools import blobs
        return blobs.hold(self.st, payloads)

    def release_staged(self, token):
        from kernelbox.mcp.tools import blobs
        blobs.release(self.st, token)

    def _check_rate_limit(self):
        from kernelbox.mcp import limits
        limits._check_rate_limit(self.st)

    def _check_storage_rate_limit(self):
        from kernelbox.mcp import limits
        limits._check_storage_rate_limit(self.st)


def _campaign_file(directory, name):
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", name) \
            or name in (".", ".."):
        raise ValueError(f"the record names {name!r}, not a campaign artifact")
    return _read_regular(Path(directory) / name, ciq.TRIALS_MAX_BYTES)


def _read_regular(path, limit):
    """At most ``limit`` bytes of a regular file, following no link (file or
    directory); a FIFO or device is refused without blocking on it."""
    try:
        dfd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError:
        raise ValueError(f"{path.parent.name} is not a campaign directory") from None
    try:
        fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dfd)
    except OSError:
        raise ValueError(f"{path.name} is not a regular campaign file") from None
    finally:
        os.close(dfd)
    with os.fdopen(fd, "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError(f"{path.name} is not a regular campaign file")
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError(f"{path.name} is over {limit} bytes")
    return raw


class _Queued:
    """A validated campaign waiting for a slot, with the caller's ContextVars
    so it runs and is rate-limited as that caller."""

    def __init__(self, campaign_id, key, owner, client, campaign, context, charge):
        self.campaign_id = campaign_id
        self.key = key
        self.owner = owner
        self.client = client
        self.campaign = campaign
        self.context = context
        #: async: draws the start's rate-limit token (None: already drawn)
        self.charge = charge


def _who(client):
    return "session" if client else "credential"


def _credential_full(frees_at, who, open_own):
    """The refusal of a start past the credential's MAX_STORED_PER_TOKEN: the cause, then when the
    caller can start. A caller one place short with a queued or running campaign of its own gets in
    as soon as that campaign finishes, since its own finished campaigns go at any age, or at once if
    it cancels one, so that comes first. ``frees_at`` is when enough of the other sessions' finished
    campaigns are RECYCLE_AFTER_S old (None: too few of them have finished), named as a UTC minute,
    rounded up."""
    words = f"this credential already keeps its {MAX_STORED_PER_TOKEN} CompileIQ campaigns; a place frees "
    when = None
    if frees_at is not None:
        when = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(math.ceil(frees_at / 60) * 60))
    if open_own:
        words += f"as soon as one of this {who}'s own campaigns finishes"
        if when:
            words += f", at {when} at the latest"
        return words + f", or now if this {who} cancels one (kbox compileiq cancel ID, or compileiq_cancel)"
    if when:
        return words + f"at {when}"
    return words + f"{RECYCLE_AFTER_S / 3600:g} h after one of its other sessions' campaigns finishes"


class Jobs:
    def __init__(self, api):
        self.api = api
        #: campaign id -> the task driving it (the campaigns that RUN)
        self.tasks = {}
        #: campaign id -> its client key, for every running campaign
        self.keys = {}
        #: the campaigns waiting to run, first come first served
        self.queue = []
        #: Every campaign held, from its first record to its final one: an
        #: unfinished record missing here was cut off by a restart.
        self.held = set()
        #: Being cancelled; any other cancelled drive is a shutdown, which starts nothing.
        self.stopping = set()
        self.live = {}
        #: campaign id -> (GPU type, posture) its trials run on and (owner, client) who started it,
        #: for every campaign held, so a stop of a warm pool can find the campaigns on it and cancel
        #: each as its owner (mcp/pool_stop.py)
        self.pools = {}
        #: campaign id -> its hold on the staged blobs its cases name, which no eviction takes
        #: while it is queued or running, between its trials too (tools/blobs.py:hold)
        self.staged = {}
        #: campaign id -> (owner, client, when its record was last written) of every campaign this
        #: process has written or read, so a start reads each record once (_look); owner None for a
        #: folder with no readable record, aged by the folder
        self._seen = {}
        #: the campaigns an admitted start is removing, or has removed since the last look: no start
        #: counts them and no call finds them (_room, get)
        self._removed = set()
        #: the removals in flight (_remove_soon), held so none is collected before it ends
        self._removals = set()
        #: those of ``_removed`` whose folders a removal took: a look that no longer finds one ends its
        #: mark, and nothing else does, since a look begun before a removal was planned never found it
        self._gone = set()
        #: validation campaign id -> the campaign it validates, for every validation held: no start
        #: removes a parent while its validation is queued or running (_room)
        self.parents = {}

    # root() and directory() look at the store, so their callers hold the task-store gate: one
    # entry per operation, since each entry may wait out a reload.
    def root(self):
        root = self.api._artifact_store_dir
        if root is None:
            raise ValueError("CompileIQ requires the MCP artifact store; configure --artifact-store")
        path = Path(root) / "compileiq"
        if path.is_symlink():
            raise ValueError("CompileIQ store must not be a symlink")
        path.mkdir(exist_ok=True)
        return path

    def directory(self, campaign_id):
        if not isinstance(campaign_id, str) or not _CAMPAIGN_ID.fullmatch(campaign_id):
            raise ValueError(_REFUSED)
        path = self.root() / campaign_id
        if path.is_symlink():
            raise ValueError(_REFUSED)
        return path

    def publish(self, campaign_id, record):
        with GATE.inside(), atomic_open(self.directory(campaign_id) / "record.json", text=True,
                                        create_mode=0o600, fsync=False) as stream:
            json.dump(record, stream, allow_nan=False)
        self.live[campaign_id] = record
        self._seen[campaign_id] = (record.get("owner"), record.get("client"), time.time())

    def _stored(self, campaign_id):
        try:
            with GATE.inside():
                return json.loads((self.directory(campaign_id) / "record.json").read_text())
        except (OSError, ValueError):
            raise ValueError(_REFUSED) from None

    # Where a campaign's request and artifacts are kept.
    def _request_of(self, campaign_id):
        with GATE.inside():
            return json.loads((self.directory(campaign_id) / "request.json").read_text())

    def _file(self, campaign_id, name):
        with GATE.inside():
            return _campaign_file(self.directory(campaign_id), name)

    def _file_size(self, campaign_id, name):
        try:
            with GATE.inside():
                st = os.lstat(self.directory(campaign_id) / name)
        except OSError:
            raise ValueError(f"{name} is not in the campaign store") from None
        if not stat.S_ISREG(st.st_mode):   # the store holds files it wrote: no links, no FIFOs
            raise ValueError(f"{name} is not a regular campaign file")
        return st.st_size

    async def _look(self):
        """The ids of the campaigns the store holds. Whose each is, and when its record was last
        written, comes from ``_seen``: a record this process has neither written nor read is read
        once, on a worker thread, at most MAX_STORED a look. So a start's look at a store this
        process knows is one listing on the event loop, as it always was."""
        with GATE.inside():
            # only the names a start makes, so no other folder beside them is ever counted or removed
            names = [path.name for path in self.root().glob("ciq_*") if _CAMPAIGN_ID.fullmatch(path.name)]
        unseen = [campaign_id for campaign_id in names if campaign_id not in self._seen]
        if unseen:
            await asyncio.to_thread(self._read_records, unseen[:MAX_STORED])
        return names

    def _read_records(self, campaign_ids):
        """Whose each campaign is and when its record was last written, into ``_seen``, on a worker
        thread, one gate entry per record, so a reload or commit waiting for the gate waits for one
        read at most. A folder with no record (a start that failed before its first one) is aged by
        the folder itself, and a damaged record by its last write; either is no one's, so the
        STORED_KEEP_S rule removes it too. A record this process wrote meanwhile stays as written."""
        for campaign_id in campaign_ids:
            with GATE.inside():
                path = self.root() / campaign_id
                try:
                    text = (path / "record.json").read_text()
                    at = (path / "record.json").stat().st_mtime
                except (OSError, ValueError):               # none, or not text
                    text = None
                    try:
                        at = os.lstat(path).st_mtime
                    except OSError:
                        continue                    # removed meanwhile
            try:
                record = json.loads(text) if text is not None else {}
            except ValueError:
                record = {}
            if not isinstance(record, dict) or not isinstance(record.get("owner"), str):
                record = {}
            self._seen.setdefault(campaign_id, (record.get("owner"), record.get("client"), at))

    def _room(self, names, owner, client, keep=None):
        """Which campaigns one more of ``owner`` (its sub-client ``client``) needs removed -> (their
        ids, the caller's own of them, oldest first), or ValueError when it may not start. It
        removes nothing: the start removes them once it is admitted (_remove_soon), so a refused
        start never does. It counts ``names`` (_look) and the campaigns held since, less those being
        removed. Finished campaigns older than STORED_KEEP_S go, whoever's; then, while the caller
        has MAX_STORED_PER_CLIENT campaigns, its own oldest finished ones; and while its credential
        has MAX_STORED_PER_TOKEN, the oldest finished of the caller's own and of the credential's
        other sessions' that finished RECYCLE_AFTER_S ago, oldest first. Only the caller's own are
        named to it. The start is refused when too few can go (``_credential_full`` says when one
        can), when its own unfinished ones fill its share, or when the store holds MAX_STORED. A
        queued, running or held campaign is never removed, nor ``keep`` (the campaign a validation
        start reads), nor the campaign a held validation reads (``parents``). A record a restart left
        unfinished (no campaign holds it) counts as finished,
        as ``get`` reads it, and a campaign's age is its record's last write, which for a finished
        one is when it finished."""
        now = time.time()
        ended = self._gone - set(names)             # removed, and no look finds it any more
        self._removed -= ended
        self._gone -= ended
        stored = {}                                 # campaign id -> (age, owner, client)
        for campaign_id in names:
            if campaign_id not in self._removed:
                owner_of, client_of, at = self._seen.get(campaign_id, (None, None, now))
                stored[campaign_id] = (now - at, owner_of, client_of)
        for campaign_id, (_gpu, _posture, owner_of, client_of) in tuple(self.pools.items()):
            stored.setdefault(campaign_id, (0.0, owner_of, client_of))     # made since the look

        validated = set(self.parents.values())

        def removable(campaign_id):
            return (campaign_id not in self.held and campaign_id not in self.tasks and campaign_id != keep
                    and campaign_id not in validated)

        oldest = sorted(stored, key=lambda c: (-stored[c][0], c))
        stale = {c for c in oldest if removable(c) and stored[c][0] > STORED_KEEP_S}
        doomed = [c for c in oldest if c in stale]
        left = [c for c in oldest if c not in stale]
        own = [c for c in left if stored[c][1:] == (owner, client)]
        spare = [c for c in own if removable(c)]         # the caller's own finished ones, oldest first
        theirs = sum(1 for c in left if stored[c][1] == owner)
        who = _who(client)
        need = max(len(own) + 1 - MAX_STORED_PER_CLIENT, 0)
        if need > len(spare):
            kept = ("queued, running or held" + (", or read by this validation" if keep in own else "")
                    + (", or read by a validation that is queued or running"
                       if any(c in validated for c in own) else ""))
            raise ValueError(
                f"this {who} has {MAX_STORED_PER_CLIENT} CompileIQ campaigns {kept}; "
                "cancel one or wait for one to finish before starting another")
        doomed += spare[:need]
        over = theirs + 1 - MAX_STORED_PER_TOKEN - need  # past the credential's cap, after those
        if over > 0:
            finished = [c for c in left if stored[c][1] == owner and removable(c) and c not in doomed]
            may_go = [c for c in finished if stored[c][2] == client or stored[c][0] >= RECYCLE_AFTER_S]
            short = over - len(may_go)
            if short > 0:
                # A place frees once enough of the other sessions' finished ones are old enough.
                young = [c for c in finished if c not in may_go]     # oldest first
                frees_at = None
                if short <= len(young):     # each is someone's, so _seen holds its last write
                    frees_at = self._seen[young[short - 1]][2] + RECYCLE_AFTER_S
                # one of its own ending (or cancelled) lets it in only when it is one place short
                open_own = short == 1 and any(c in self.held or c in self.tasks for c in own)
                raise ValueError(_credential_full(frees_at, who, open_own))
            doomed += may_go[:over]
        if len(stored) - len(doomed) >= MAX_STORED:
            raise ValueError(
                f"the CompileIQ store holds {MAX_STORED} campaigns, the most it keeps; a finished "
                "campaign is removed at the first start 7 days after it ends, so start this later")
        gone = set(doomed)
        return doomed, [c for c in oldest if c in gone and stored[c][1:] == (owner, client)]

    def _set_aside(self, doomed):
        """From now on no start counts the ``doomed`` campaigns and no call finds them, before their
        folders go (_remove_soon); ``_removed.difference_update`` takes them back."""
        self._removed.update(doomed)
        for campaign_id in doomed:
            self.live.pop(campaign_id, None)

    def _remove_soon(self, doomed):
        """Remove the ``doomed`` campaigns' folders on a worker thread, after the start that admitted
        them has answered. A folder the store would not remove counts again, so a later start
        removes it."""
        self._set_aside(doomed)
        task = asyncio.ensure_future(self._remove(doomed))
        self._removals.add(task)
        task.add_done_callback(self._removals.discard)

    async def _remove(self, doomed):
        try:
            kept = await asyncio.to_thread(self._remove_folders, doomed)
        except Exception:               # noqa: BLE001 -- the store refused: each counts again
            kept = doomed
        self._removed.difference_update(kept)
        for campaign_id in set(doomed) - set(kept):
            self._seen.pop(campaign_id, None)
            self._gone.add(campaign_id)

    def _remove_folders(self, doomed):
        """-> those of ``doomed`` still there. One gate entry per folder, so a reload or commit
        waiting for the gate waits for one folder's removal at most."""
        kept = []
        for campaign_id in doomed:
            with GATE.inside():
                path = self.root() / campaign_id
                shutil.rmtree(path, ignore_errors=True)
                if os.path.lexists(path):
                    kept.append(campaign_id)
        return kept

    def _create(self, campaign_id, request, parent):
        """Make the new campaign's place, holding its frozen request -> the directory it compiles in."""
        with GATE.inside():
            directory = self.directory(campaign_id)
            directory.mkdir()
            (directory / "request.json").write_text(json.dumps(request))
        return directory

    def get(self, campaign_id):
        if campaign_id in self._removed:
            raise ValueError(_REFUSED)              # a start removed it to make room
        record = self.live.get(campaign_id)
        if record is None:
            record = self._stored(campaign_id)
        if not isinstance(record, dict) or not isinstance(record.get("status"), str) \
                or not isinstance(record.get("owner"), str) or not record["owner"] \
                or not isinstance(record.get("client"), (str, type(None))):
            raise ValueError(_REFUSED)
        if not auth._may_act_on(record["owner"], record.get("client")):
            raise ValueError(_REFUSED)
        if record["status"] not in ciq.TERMINAL and campaign_id not in self.held:
            # It may have finished since: the final record is written before it leaves ``held``.
            with GATE.inside():                     # the look and the rewrite, one entry
                again = self._stored(campaign_id)
                if isinstance(again, dict) and again.get("status") in ciq.TERMINAL \
                        and again.get("owner") == record["owner"] and again.get("client") == record.get("client"):
                    record = again
                else:
                    why = ("MCP coordinator restarted while the campaign was queued; it never ran. Start it again."
                           if record["status"] in ("queued", "starting") else
                           "MCP coordinator restarted; completed trials remain available. Start a new campaign to continue tuning.")
                    record = dict(record, status="interrupted", error=why)
                    self.publish(campaign_id, record)
        record = copy.deepcopy(record)
        waiting = self._waiting(campaign_id)
        if waiting is not None:
            record.update(self._place(waiting))
        return record

    def _waiting(self, campaign_id):
        return next((q for q in tuple(self.queue) if q.campaign_id == campaign_id), None)

    def _running(self, key):
        # A snapshot: ``get`` also runs in result()'s worker thread.
        return next((cid for cid, k in tuple(self.keys.items()) if k == key and cid in self.tasks), None)

    def _token_running(self, owner):
        return sum(1 for cid, k in tuple(self.keys.items())
                   if cid in self.tasks and (k == owner or k.startswith(owner + auth._SUB_SEP)))

    def _may_run(self, key, owner):
        return (len(self.tasks) < MAX_ACTIVE and self._running(key) is None
                and self._token_running(owner) < MAX_ACTIVE_PER_TOKEN)

    def open_count(self) -> int:
        """Every caller's running and queued campaigns: a count any tier may read."""
        return len(self.tasks) + len(self.queue)

    def _release(self, campaign_id):
        self.tasks.pop(campaign_id, None)
        self.keys.pop(campaign_id, None)
        self.live.pop(campaign_id, None)
        self.pools.pop(campaign_id, None)
        self.parents.pop(campaign_id, None)
        self.held.discard(campaign_id)
        staged = self.staged.pop(campaign_id, None)
        if staged is not None:
            self.api.release_staged(staged)

    def _place(self, waiting):
        who = _who(waiting.client)
        queue = tuple(self.queue)          # get() may read from a worker thread
        if waiting not in queue:
            return {}                      # it is starting
        return {"queue_position": queue.index(waiting) + 1, "queue_length": len(queue),
                "waiting_for": (f"this {who}'s running campaign (one runs per {who} at a time)"
                                if self._running(waiting.key) else
                                f"one of this credential's running campaigns (its sessions run at most "
                                f"{MAX_ACTIVE_PER_TOKEN} at once)"
                                if self._token_running(waiting.owner) >= MAX_ACTIVE_PER_TOKEN else
                                f"a server slot ({MAX_ACTIVE} campaigns run at once)")}

    def _admit(self, waiting):
        waiting.campaign.update(status="starting", started_at=time.time())
        self.keys[waiting.campaign_id] = waiting.key
        self.tasks[waiting.campaign_id] = waiting.context.run(
            asyncio.create_task, self.drive(waiting.campaign_id, waiting.campaign, waiting.charge))

    def _pump(self):
        while len(self.tasks) < MAX_ACTIVE:
            waiting = next((q for q in self.queue if self._may_run(q.key, q.owner)), None)
            if waiting is None:
                return
            self.queue.remove(waiting)
            try:
                self._admit(waiting)
            except Exception as exc:      # noqa: BLE001 -- one bad record must not stall the queue
                try:
                    waiting.campaign.update(status="failed", error=f"could not start: {exc}"[:8000])
                except Exception:          # noqa: BLE001 -- the store refuses writes: get() says interrupted
                    pass
                self._release(waiting.campaign_id)

    async def commit(self):
        hook = self.api._artifact_post_write_hook
        if hook:
            await asyncio.to_thread(hook)

    async def drive(self, campaign_id, campaign, charge=None):
        cancelled = False
        try:
            # The GPU must not run before the frozen request is durable.
            await self.commit()
            if charge is not None:
                await charge()
            # The budget starts now, not when the campaign was queued.
            await asyncio.wait_for(campaign.run(), campaign.request["budget"]["seconds"])
        except asyncio.CancelledError:
            cancelled = True
            campaign.update(status="cancelled", error="Campaign cancelled; no further candidates will run")
        except asyncio.TimeoutError:
            campaign.update(status="timed_out", error="Campaign wall-clock budget exhausted; no unvalidated winner was promoted")
        except Exception as exc:
            campaign.update(status="failed", error=str(exc)[:8000])
        finally:
            try:
                try:
                    await self.commit()
                except asyncio.CancelledError:
                    cancelled = True       # cancelled again (shutdown) during the last commit
                    raise
                except Exception as exc:
                    campaign.update(persistence_error=str(exc)[:1000])
            except Exception:              # noqa: BLE001 -- the store is gone: get() says interrupted
                pass
            finally:
                self._release(campaign_id)
                stopped = campaign_id in self.stopping
                self.stopping.discard(campaign_id)
                if not cancelled or stopped:
                    self._pump()

    async def start(self, request, gpu_type=None, posture=None, session=None, validate_campaign_id=None):
        if session is not None and not isinstance(session, bool):
            raise ValueError("session must be boolean or null")
        seed = None
        if validate_campaign_id is not None:
            source = self.get(validate_campaign_id)
            if source['status'] not in ciq.TERMINAL or not source.get('best'):
                raise ValueError('Validation requires a finished or interrupted campaign with a completed candidate')
            if not isinstance(request, dict) or set(request) - {'budget'}:
                raise ValueError('Validation reuses the frozen request; only budget overrides are accepted')
            overrides = request.get('budget', {})
            if not isinstance(overrides, dict):
                raise ValueError('budget overrides must be an object')
            request = self._request_of(validate_campaign_id)
            if ciq.digest(json.dumps(request, sort_keys=True).encode()) != source['request_sha256']:
                raise ValueError('Retained request integrity failure')
            request['budget'].update(overrides)
            request.setdefault('provenance', {})['validation_parent'] = validate_campaign_id
            request['label'] = request.get('label', 'Compiler tuning')[:180] + ' · validation'
            best = source['best']
            seed = dict(best=best, campaign_id=validate_campaign_id,
                        compiler_sha256=source['compiler']['sha256'],
                        search_metadata=source.get('search_metadata', []))
            for suffix in ('acf', 'cubin'):
                raw = self._file(validate_campaign_id, best[suffix + '_file'])
                if ciq.digest(raw) != best[suffix + '_sha256']:
                    raise ValueError('Retained candidate artifact integrity failure')
                seed[suffix] = raw
            if gpu_type is not None and gpu_type != source['gpu_type']:
                raise ValueError('Validation must use the original GPU type; start a new search to change hardware')
            gpu_type = source['gpu_type']
        # Shape first: refused the same way with or without the optional engine.
        request = ciq.validate_request(request)
        caps = ciq.capabilities()
        if not caps["available"]:
            raise ValueError(caps["reason"] + "; " + caps["hint"])
        # The request as the client sent it, kept on disk: the check below points its staged names
        # at this client's own directory in place, and a stored request must name no directory.
        frozen = copy.deepcopy(request)
        # Validated as any run, before a job exists or the limiter is charged.
        prep = await self.api.prepare_run_cubin_batch(
            [c["item"] for c in request["cases"]], numscope=None, gpu_type=gpu_type,
            posture=posture, keep_warm_s=None)
        owner = auth.agent_id_var.get()
        client = auth._client_sub_var.get()
        key = auth._client_key()
        who = _who(client)
        names = await self._look()
        if validate_campaign_id is not None:
            # Another start may have made room with the parent during the waits above, and its removal may
            # have ended and its mark too, so the folder itself is looked at now, with no wait after it:
            # from here on parents keeps it.
            with GATE.inside():
                there = (self.directory(validate_campaign_id) / "record.json").is_file()
            if validate_campaign_id in self._removed or not there:
                raise ValueError(_REFUSED)
        # No await from here to the task or the queue entry: two starts
        # cannot both take one free slot. Those already waiting go first.
        self._pump()
        run_now = self._may_run(key, owner)
        if not run_now:
            mine = sum(1 for q in self.queue if q.key == key)
            if mine >= MAX_QUEUED_PER_CLIENT:
                raise ValueError(
                    f"CompileIQ queue is full for this {who}: {mine} of its campaigns already wait "
                    f"(at most {MAX_QUEUED_PER_CLIENT} per {who}). Cancel one "
                    "(compileiq_list, compileiq_cancel) or start this when one has finished.")
            theirs = sum(1 for q in self.queue if q.owner == owner)
            if theirs >= MAX_QUEUED_PER_TOKEN:
                raise ValueError(
                    f"CompileIQ queue is full for this credential: {theirs} campaigns of its sessions "
                    f"already wait (at most {MAX_QUEUED_PER_TOKEN} per credential, all its sessions "
                    "together). Start this when one has finished.")
            if len(self.queue) >= MAX_QUEUED:
                raise ValueError(
                    f"The server's CompileIQ queue is full: {len(self.queue)} campaigns already wait for "
                    f"its {MAX_ACTIVE} campaign slots (at most {MAX_QUEUED} queued). Start this later.")
        doomed, removed = self._room(names, owner, client, keep=validate_campaign_id)
        if run_now:
            # A queued campaign draws its token when it starts (``charge``).
            self.api._check_rate_limit()
        else:
            # Metered, so a start/cancel loop cannot fill MAX_STORED for free.
            storage = getattr(self.api, "_check_storage_rate_limit", None)
            if storage:
                storage()
        campaign_id = "ciq_" + uuid.uuid4().hex[:24]
        directory = self._create(campaign_id, frozen, validate_campaign_id)
        throttled = {"waits": 0, "seconds": 0.0, "pace_s": 0.0}
        sent = [None]

        async def throttle(exc):
            # A refusal precedes any GPU work: wait it out inside the budget,
            # then pace at half the refill rate so the credential's other
            # agents still get tokens.
            wait = min(max(float(exc.retry_after), 0.1), RATE_LIMIT_MAX_WAIT_S) + 0.1
            throttled["pace_s"] = round(min(2 * max(float(exc.per_token_s), 0.0),
                                            RATE_LIMIT_MAX_WAIT_S), 3)
            throttled["waits"] += 1
            throttled["seconds"] = round(throttled["seconds"] + wait, 1)
            campaign.update(rate_limited=dict(throttled))
            await asyncio.sleep(wait)

        posture_sent = prep["posture"]

        async def dispatch(items):
            # Before a GPU result can reload the shared volume; checkpoints every trial.
            await self.commit()
            while True:
                if throttled["pace_s"] and sent[0] is not None:
                    gap = sent[0] + throttled["pace_s"] - time.monotonic()
                    if gap > 0:
                        await asyncio.sleep(gap)
                sent[0] = time.monotonic()
                try:
                    return await self.api.run_cubin_batch_tool(
                        items, gpu_type=prep["gpu_type"], posture=posture_sent,
                        session=session, priority=DISPATCH_PRIORITY)
                except limits.RateLimitExceeded as exc:
                    await throttle(exc)

        async def charge():
            # No caller is left to refuse: waited out like a dispatch's.
            while True:
                try:
                    self.api._check_rate_limit()
                    return
                except limits.RateLimitExceeded as exc:
                    await throttle(exc)

        def publish(record):
            record.update(campaign_id=campaign_id, owner=owner, client=client, gpu_type=prep["gpu_type"])
            self.publish(campaign_id, record)

        self.held.add(campaign_id)
        self.pools[campaign_id] = (prep["gpu_type"], posture_sent, owner, client)
        if validate_campaign_id is not None:
            self.parents[campaign_id] = validate_campaign_id
        try:
            # queued or running, between its trials too, it keeps what its cases name staged
            hold_staged = getattr(self.api, "hold_staged", None)
            if hold_staged is not None:
                self.staged[campaign_id] = hold_staged(prep["payloads"])
            # the stored request, so its digest is the one a validation campaign checks; each trial
            # is scoped again at dispatch, in this context
            campaign = ciq.Campaign(frozen, directory, dispatch, publish, validation_seed=seed)
            campaign.update()
            waiting = _Queued(campaign_id, key, owner, client, campaign, contextvars.copy_context(),
                              None if run_now else charge)
            if run_now:
                self._admit(waiting)
        except BaseException:
            self._release(campaign_id)
            raise
        # Admitted: only now does it make room, so a start refused above removed nothing. The plan is
        # set aside at once and its folders go once the start answers, so a queued start whose
        # request is cancelled while its record commits takes the plan back and removes nothing.
        self._set_aside(doomed)
        reply = {"ok": True, "campaign_id": campaign_id, "gpu_type": prep["gpu_type"]}
        if removed:
            reply["removed_campaigns"] = removed    # the caller's own, to make room
        if run_now:
            if doomed:
                self._remove_soon(doomed)
            return dict(reply, status="starting",
                        hint="Poll compileiq_status. compileiq_result exports the validated winner and its evidence.")
        self.queue.append(waiting)
        reply.update(status="queued", **self._place(waiting),
                     hint=(f"Queued: it starts by itself when this {who}'s running campaign ends and a "
                           "server slot is free, first come first served. compileiq_status gives its place; "
                           "compileiq_cancel removes it. compileiq_result exports the validated winner."))
        answers = False
        try:
            try:
                await self.commit()
            except asyncio.CancelledError:
                # Nobody holds the id, so it must not run, and its folder goes: a record kept there
                # would take a place of its caller's, and their next start would remove a finished
                # campaign for it.
                waiting = self._waiting(campaign_id)
                if waiting is not None:
                    self.queue.remove(waiting)
                    self._release(campaign_id)
                    self._remove_soon([campaign_id])
                raise
            except Exception as exc:      # noqa: BLE001 -- the drive commits again before any GPU work
                if self._waiting(campaign_id) is not None:
                    campaign.update(persistence_error=str(exc)[:1000])
            answers = True
        finally:
            if not answers:
                self._removed.difference_update(doomed)     # nobody is told, so nothing goes
            elif doomed:
                self._remove_soon(doomed)
        return reply

    async def cancel(self, campaign_id):
        record = self.get(campaign_id)
        waiting = self._waiting(campaign_id)
        if waiting is not None:
            self.queue.remove(waiting)
            try:
                waiting.campaign.update(status="cancelled", error="Campaign cancelled while queued; it never ran")
            finally:
                self._release(campaign_id)
            await self.commit()
            return {"ok": True, "campaign_id": campaign_id, "status": "cancelled", "cancelled": True}
        task = self.tasks.get(campaign_id)
        if task and not task.done():
            self.stopping.add(campaign_id)
            task.cancel()
            await asyncio.shield(asyncio.gather(task, return_exceptions=True))
            # Cancelled before drive() first ran: its finally never did.
            if campaign_id in self.tasks:
                try:
                    self.publish(campaign_id, dict(record, status="cancelled", updated_at=time.time(),
                        error="Campaign cancelled before execution"))
                    await self.commit()
                finally:
                    self._release(campaign_id)
                    self.stopping.discard(campaign_id)
                    self._pump()
        return {"ok": True, "campaign_id": campaign_id, "status": self.get(campaign_id)["status"],
                "cancelled": record["status"] not in ciq.TERMINAL}

    def _newest_first(self):
        def written(path):
            try:
                return path.stat().st_mtime
            except OSError:
                return 0.0          # removed since the glob (a start makes room): get() skips it
        with GATE.inside():
            return [path.parent.name for path in sorted(self.root().glob("ciq_*/record.json"),
                                                        key=written, reverse=True)]

    def listing(self, limit):
        records = []
        with GATE.inside():                    # the scan and every record it reads, one entry
            for campaign_id in self._newest_first():
                try:
                    r = self.get(campaign_id)
                except ValueError:
                    continue
                records.append({k: r.get(k) for k in ("campaign_id", "label", "status", "created_at", "gpu_type",
                                                      "outcome", "provenance", "client", "queue_position")})
                if len(records) >= limit:
                    break
        return records

    def result(self, campaign_id, include_request=False, trials=None):
        if trials is not None:
            ciq.parse_trials(trials)       # a bad selector costs no reads
        with GATE.inside():                    # its reads, one entry
            record = self.get(campaign_id)
            if include_request:
                record["request"] = self._request_of(campaign_id)
            best = record.get("best")
            record["ok"] = record["status"] == "completed"
            record["terminal"] = record["status"] in ciq.TERMINAL
            if best and (record.get("validation") or {}).get("validated"):
                acf = self._file(campaign_id, best["acf_file"])
                cubin = self._file(campaign_id, best["cubin_file"])
                if ciq.digest(acf) != best["acf_sha256"] or ciq.digest(cubin) != best["cubin_sha256"]:
                    raise ValueError("winner artifact integrity failure")
                record["winner"] = {"acf_b64": base64.b64encode(acf).decode(), "cubin_b64": base64.b64encode(cubin).decode(),
                                    "acf_sha256": ciq.digest(acf), "cubin_sha256": ciq.digest(cubin),
                                    "apply": f"ptxas -arch={record['arch']} -lineinfo {' '.join(record.get('ptxas_flags', []))} --apply-controls winner.acf kernel.ptx -o winner.cubin"}
        if trials is not None:
            record["trial_artifacts"] = self.trial_artifacts(campaign_id, record, trials)
        return record

    def _returns_root(self):
        return getattr(self.api, "_returns_root", None)

    def trial_artifacts(self, campaign_id, record, spec):
        """The selected trials' bytes, each checked against its recorded SHA-256:
        inline up to TRIALS_INLINE_MAX_BYTES, else one returns/ bundle."""
        wanted = []                  # (entry, file name, recorded sha)

        def want(name, expected, sha, what):
            # Only Campaign's own name: a record cannot point at another file.
            if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{64}", sha):
                raise ValueError(f"{what}: the record holds no SHA-256 for it")
            if name != expected:
                raise ValueError(f"{what}: the record names {name!r}, not {expected!r}")
            entry = {"sha256": sha}
            wanted.append((entry, name, sha))
            return entry

        default = record.get("default_compile") or {}
        out = {"schema": ciq.TRIALS_SCHEMA, "selector": spec,
               "default": ({"cubin": want("default.cubin", "default.cubin", default["cubin_sha256"],
                                          "default.cubin")}
                           if default.get("cubin_sha256") else None),
               "trials": []}
        for row in ciq.select_trials(record.get("trials") or [], spec):
            idx = row.get("index")
            if type(idx) is not int or not 1 <= idx <= 9999:
                raise ValueError(f"trial {idx!r}: not a trial index")
            what, stem = f"trial {idx}", f"trial-{idx:04d}"
            entry = {"index": idx, "status": row.get("status"),
                     "acf": want(row.get("acf_file"), stem + ".acf", row.get("acf_sha256"), what + " ACF"),
                     # a trial ptxas refused has an ACF and no cubin
                     "cubin": (want(row.get("cubin_file"), stem + ".cubin", row["cubin_sha256"], what + " cubin")
                               if row.get("cubin_sha256") else None)}
            if isinstance(row.get("speedup"), (int, float)):
                entry["speedup"] = row["speedup"]
            out["trials"].append(entry)
        # one entry for the sizes, the reads and the bundle; the commit after it outside
        with GATE.inside():
            bundled = self._read_trials(campaign_id, wanted, out)
        if bundled:
            hook = getattr(self.api, "_staging_post_write_hook", None)
            if hook:
                hook()
            out["fetch"] = ("fetch_blob(path=bundle.file, offset) until eof, then each artifact is "
                            "bundle[offset:offset+bytes]; returns/ files expire within minutes")
        return out

    def _read_trials(self, campaign_id, wanted, out):
        """The selected files' bytes into ``out``, inline or as one returns/ bundle -> whether it
        wrote a bundle, which the caller commits."""
        # sizes first: an oversized selection is refused before it is read
        total = 0
        for _entry, name, _sha in wanted:
            total += self._file_size(campaign_id, name)
        if total > ciq.TRIALS_MAX_BYTES:
            raise ValueError(f"the selected trials are {total} bytes, over the {ciq.TRIALS_MAX_BYTES} "
                             "a call exports: select fewer (top:K or indices like 3,7)")
        root = self._returns_root()
        inline = total <= ciq.TRIALS_INLINE_MAX_BYTES
        if not inline and root is None:
            raise ValueError(f"the selected trials are {total} bytes, over the {ciq.TRIALS_INLINE_MAX_BYTES} "
                             "one reply carries, and this server has no task store to spill them to "
                             "(fetch_blob): select fewer (top:K or indices like 3,7)")
        if not inline:
            charge = getattr(self.api, "_check_storage_rate_limit", None)
            if charge:
                charge()
        bundle, offset = bytearray(), 0
        for entry, name, sha in wanted:
            raw = self._file(campaign_id, name)
            if ciq.digest(raw) != sha:
                raise ValueError(f"{name} does not match its recorded SHA-256: trial artifact integrity failure")
            entry["bytes"] = len(raw)
            if inline:
                entry["b64"] = base64.b64encode(raw).decode()
            else:
                entry["offset"] = offset
                offset += len(raw)
                bundle += raw
        out["bytes"] = sum(entry["bytes"] for entry, _n, _s in wanted)
        out["delivery"] = "inline" if inline else "bundle"
        if inline:
            return False
        from kernelbox import returns_store
        with returns_store.owned_by(auth._client_key()):
            out["bundle"] = returns_store.write_return(memoryview(bundle), str(root))
        return True

