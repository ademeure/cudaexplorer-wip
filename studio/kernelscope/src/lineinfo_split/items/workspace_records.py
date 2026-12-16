"""Workspace records stored through the ordinary durable head publication boundary, among them the
tutorial-offered record that the tutorial, retention and kernel deletion read (``read_offered``)."""
from __future__ import annotations

import contextlib
import copy
import fcntl
import json
import os
import time
import threading
from pathlib import Path
from typing import Optional

from . import heads, ItemError
from .. import saved_endpoint
from ..nofollow import open_nofollow

TUTORIAL_OWNER = 'tutorials_offered'  # This name was already reserved for workspace metadata.
TUTORIAL_HEAD = 'tutorials'
TUTORIAL_FILE = 'tutorials_offered.json'
TUTORIAL_SCHEMA = 'tutorial-offered@1'


def mentions(document, names):
    """Whether a JSON value names a subject as a whole string."""
    if isinstance(document, str):
        return document in names
    if isinstance(document, dict):
        return any(mentions(value, names) for value in document.values())
    return isinstance(document, list) and any(mentions(value, names) for value in document)


def redact_tutorials(document, family):
    """Forget a deleted family's private history while keeping the do-not-offer names."""
    new = copy.deepcopy(document)
    for key in ('installed', 'pending', 'upgrading', 'failed'):
        if isinstance(new.get(key), list):
            new[key] = [name for name in new[key] if name not in family]
    for key in ('retry_upgrade', 'fallback', 'upgraded'):
        if isinstance(new.get(key), dict):
            for name in family:
                new[key].pop(name, None)
    closed = [name for name in sorted(family) if (document.get('upgraded') or {}).get(name)
              or (document.get('closed_upgrades') or {}).get(name)]
    if closed:
        history = new.get('closed_upgrades')
        if not isinstance(history, dict):
            history = {}
        stamp = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        for name in closed:
            history[name] = [dict(at=stamp, entries=[], deleted=True)]
        new['closed_upgrades'] = history
    for key in ('pending', 'upgrading', 'retry_upgrade', 'fallback', 'upgraded'):
        if key in new and not new[key]:
            new.pop(key)
    return new


def redact_settings(document, family):
    """Remove only the deleted family's retention overrides."""
    from ..retention import SETTING
    new = copy.deepcopy(document)
    retention = new.get(SETTING)
    if isinstance(retention, dict) and isinstance(retention.get('targets'), dict):
        gone = family.intersection(retention['targets'])
        for name in gone:
            retention['targets'].pop(name)
        if gone and not retention['targets']:
            retention.pop('targets')
        if gone and not retention:
            new.pop(SETTING)
    return new


def redact_import_events(content, family, match=None):
    """Forget deleted subjects and damaged appends without reusing the last sequence. ``match(event,
    family)`` says which events are the family's, :func:`mentions` by default."""
    match = match or mentions
    events, damaged = [], False
    for line in content.splitlines():
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except ValueError:
            event = None
        if isinstance(event, dict) and isinstance(event.get('seq'), int):
            events.append(event)
        else:
            damaged = True
    keep = [event for event in events if not match(event, family)]
    if len(keep) == len(events) and not damaged:
        return content
    sequence = max((event['seq'] for event in events), default=0)
    if events and (not keep or keep[-1]['seq'] < sequence):
        keep.append(dict(kind='cursor', seq=sequence))
    return ''.join(json.dumps(event, sort_keys=True) + '\n' for event in keep).encode('utf-8')


def redact_power_events(content, family):
    """Leave deleted kernels' artifact claims delete-only, retaining no private path or run."""
    events, changed = [], False
    for line in content.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            event = None
        if not isinstance(event, dict) or not isinstance(event.get('ev'), str):
            changed = True
            continue
        if event['ev'] == 'claim' and event.get('name') in family:
            # an older line's endpoint URL leaves as its digest (saved_endpoint.py), whatever
            # KSCOPE_KEEP_ENDPOINT_URLS says, unless it cannot be digested now, when it stays for the
            # drain to check once a key can be read
            event = {key: event[key] for key in ('ev', 'id', 'boundary', 'endpoint_id', 'endpoint', 't')
                     if key in event}
            if not saved_endpoint.undigested(event):
                saved_endpoint.scrub(event, keep=False)
            event['run_id'] = None
            changed = True
        events.append(event)
    if not changed:
        return content
    return ''.join(json.dumps(event, separators=(',', ':'), default=str) + '\n'
                   for event in events).encode('utf-8')


def _legacy(data_dir, *, watched=False):
    try:
        fd = open_nofollow(os.path.join(data_dir, TUTORIAL_FILE), os.O_RDONLY)
    except FileNotFoundError:
        return None
    with os.fdopen(fd, encoding='utf-8') as stream:      # closed whatever the watch below does
        if watched:
            # the catalog reads this file outside its snapshot, so its response watches the inode it
            # read, as every file response does, and stops or reads again once it is replaced
            from ..served_lifetimes import note_file
            note_file(stream.fileno())
        return json.load(stream)


def read_tutorials(data_dir):
    """Read the committed head, promoting a carried raw record on its first supported read."""
    if not os.path.isfile(os.path.join(data_dir, 'format.json')):
        return _legacy(data_dir)
    document = heads.read(data_dir, TUTORIAL_OWNER, TUTORIAL_HEAD)
    if document:
        return document
    document = _legacy(data_dir)
    if (os.path.isfile(os.path.join(data_dir, 'format.json'))
            and isinstance(document, dict) and document.get('schema') == TUTORIAL_SCHEMA
            and isinstance(document.get('names'), list)):
        heads.claim(data_dir, TUTORIAL_OWNER)
        with heads.update(data_dir, TUTORIAL_OWNER, TUTORIAL_HEAD) as current:
            if not current:
                current.update(document)
            document = dict(current)
    return document


def write_tutorials(data_dir, document):
    """Publish the workspace record in the native head authority."""
    heads.claim(data_dir, TUTORIAL_OWNER)
    with heads.update(data_dir, TUTORIAL_OWNER, TUTORIAL_HEAD) as current:
        current.clear()
        current.update(document)


class TutorialError(Exception):
    """A refusal: ``code`` names it, ``hint`` says what to do, ``op`` is the build step that
    refused (the bake falls back to the recording's arch on FALLBACK_OPS)."""

    def __init__(self, code: str, message: str, hint: Optional[str] = None,
                 op: Optional[str] = None):
        super().__init__(message)
        self.code = code
        self.hint = hint
        self.op = op

    def payload(self) -> dict:
        return {"ok": False, "stage": "tutorial", "code": self.code, "error": str(self),
                **({"hint": self.hint} if self.hint else {})}


def read_offered(data_dir: str) -> Optional[dict]:
    """The state's offered record, or None. An unreadable or unfamiliar one raises: it is
    never taken for "nothing offered"."""
    p = Path(data_dir, TUTORIAL_FILE)
    try:
        rec = read_tutorials(data_dir)
    except (OSError, ValueError) as e:
        raise TutorialError("bad_record", f"{p} is unreadable ({e})")
    if rec is None:
        return None
    if not (isinstance(rec, dict) and rec.get("schema") == TUTORIAL_SCHEMA
            and isinstance(rec.get("names"), list)):
        raise TutorialError("bad_record", f"{p} is not a {TUTORIAL_SCHEMA} record")
    return rec


def write_offered(data_dir: str, rec: dict) -> None:
    write_tutorials(data_dir, {**rec, "schema": TUTORIAL_SCHEMA})


def render_tutorials(data_dir):
    document = heads.read(data_dir, TUTORIAL_OWNER, TUTORIAL_HEAD)
    if not document:
        # Old carried stores retain their authored raw record until the first read promotes
        # it. A generic view purge must not erase that still-authoritative upgrade input.
        document = _legacy(data_dir, watched=True)
    if document is None:
        return None
    return (json.dumps(document, indent=1, sort_keys=True) + '\n').encode('utf-8')


_SETTINGS_HELD = threading.local()


@contextlib.contextmanager
def settings_guard(data_dir):
    """Serialize settings read-modify-write across the serve and deferred delete workers."""
    key = os.path.abspath(data_dir)
    held = getattr(_SETTINGS_HELD, "roots", None)
    if held is None:
        held = _SETTINGS_HELD.roots = set()
    if key in held:
        yield
        return
    fd = os.open(os.path.join(key, ".settings.lock"), os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        held.add(key)
        try:
            yield
        finally:
            held.remove(key)
    finally:
        os.close(fd)



def project_filename(value):
    return (isinstance(value, str) and value.endswith('.json')
            and not value.endswith('.index.json') and value not in ('.json', '..json')
            and os.path.basename(value) == value and '\\' not in value and '\0' not in value)



@contextlib.contextmanager
def project_lock(path):
    try:
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    except OSError as exc:
        raise ItemError('project_lock_unavailable', f'The project writer lock is unavailable: {exc}') from exc
    owner = os.getpid()
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            if owner == os.getpid():
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)



@contextlib.contextmanager
def locked_projects(data_dir, names):
    directory = os.path.join(data_dir, 'projects')
    os.makedirs(directory, exist_ok=True)
    with contextlib.ExitStack() as locks:
        for pid in sorted(set(names)):
            if not project_filename(pid + '.json'):
                raise ItemError('bad_project', 'A project lock needs a single project filename.')
            locks.enter_context(project_lock(os.path.join(directory, pid + '.json.lock')))
            locks.enter_context(project_lock(os.path.join(directory, pid + '.index.json.lock')))
        yield
