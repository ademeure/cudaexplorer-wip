"""A new person's starting kernels, built once and taken by every new person (docs/TUTORIAL_BUNDLES.md,
"Starting kernels for a new person").

The front builds the starting set once per key (starting_kernels.bake_inputs: the starting files, the arch, the
people's build settings, the build child's environment, nvcc, NVRTC, the SASS tools and the verifier) into a store
that belongs to no person, ``<people dir>/.starting/<arch>-<key>/``, in one nice-19 child
(``python -m lineinfo_split.serve.starting_bake bake``, :func:`main`) in a person's cgroup of its own, under a
room the front's admission holds for it in the people's memory, and keeps the store's export, one .kscopepack,
beside the bake's record (:class:`Bake`). A bake made by other Python code is made again, so a release that
changes the build changes the bake. A bake in which kernels failed is offered at once, so new people get the
others, and made again (BAKE_TRIES, BAKE_RETRY_S) into a folder of its own; a bake that failed as a whole is tried
again the same way.

A new person's serve takes it (:func:`take`): the front copies the pack into the new home and names it, with its
sha256 and the bake's record, in the serve's start config, or in a note once a bake that was still running ends.
The serve imports it with the store import's own checks (store_ops.import_checked), records the bake's passes of the
run gate for exactly the cubins the pack laid (verifications.STARTING), and finishes the store's install record once
no kernel is owed. Nothing is compiled, nothing runs on a GPU, and no op worker starts. Each person's copy is their
own files, never a link: every person's serve runs as one Unix user, so a shared inode's mode or bytes would reach
everyone.

While the front makes a key's whole set (Bake with first=True, as people.py makes it), it first bakes the start kernel
alone (:func:`first_names`) into ``first/<arch>-<key>/``, which takes seconds, and offers that as ``partial``: the
serve takes it and its page opens the start kernel, then takes the whole set from the front's next note, which leaves
out what the first take laid. A key whose whole set stands is offered whole, as before.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Optional

#: what a person's home holds of the bake between the front's copy and their serve's import: the copy its start
#: config names, and the one a later "starting" note names (people.py:_tell_level), which a note made for a serve that
#: went can never write over a new serve's copy
HOME_PACK, HOME_NOTE_PACK = ".starting.kscopepack", ".starting-note.kscopepack"
#: the copies of a partial offer (the start kernel's own bake) its start config and a note name, which neither a whole
#: set's copy nor each other's ever writes over while the serve still imports one
HOME_FIRST_PACK, HOME_FIRST_NOTE_PACK = ".starting-first.kscopepack", ".starting-first-note.kscopepack"
#: the words of the whole set's lines that the release's checks wait for, which no first bake's line may carry
_RELEASE_WORDS = re.compile(r"bake\s+failed|are\s+baked", re.IGNORECASE)
#: the folder of the bakes in which the start kernels' own bakes are, each as "<arch>-<key16>" of its whole set: one
#: level down, where no check that reads the whole sets' records takes one for a whole set
FIRST_DIR = "first"
#: how long a bake's child may take: about a minute on a quiet box, and every new person waits for it
BAKE_TIMEOUT_S = 1800
#: how long the start kernel's own bake's child may run (Bake._stand_first), which the whole set's bake waits for:
#: seconds on a quiet box. It holds back the whole set's log line, which the release's checks wait for, by at most this
#: once its room in the people's memory is let through, at each stand while no whole set stands
FIRST_TIMEOUT_S = 300
#: how many bakes of one key are made in all while kernels fail in them, and how long after one the next begins.
#: A kernel no try would build for the arch (the record's "unbuildable") is never a reason to try again.
BAKE_TRIES, BAKE_RETRY_S = 3, 120.0
#: the file in a standing bake's folder that keeps what its key covered beyond the starting files and the tools: the
#: arch, the people's settings and the build child's environment (tutorial_ops.child_env, which holds no credential,
#: less the names the key leaves out). The front writes it each time a bake stands, so that an update can make the
#: next release's bake before its switch, from the environment this front gives its bake
BAKE_INPUTS = "inputs.json"
#: how long a record without its BAKE_INPUTS beside it may be a bake made ahead whose process is about to write them
#: (_made_ahead): the child writes the record last and exits, then the process writes the inputs
AHEAD_RECORD_S = 60
#: the names whose values BAKE_INPUTS never keeps, as they may hold a credential: an agent's token an operator exported
#: before a start (KERNELSCOPE_MCP_TOKEN, which child_env's KERNELSCOPE_ prefix passes), a name with a credential's word
#: anywhere in it (rsi_core.gatecache's rule, with plurals such as KSCOPE_API_KEYS), a value that is a URL with a
#: password in it, and each name the operator's RSI_TOOL_ENV_PASS lets through, whatever it holds.
#: Names that end in _FILE, _NAME, _DIR or _PATH hold a path or a name and are kept. The file lists the names
#: it withheld, and no bake is made ahead from it, as its key needs their values
_WITHHELD = re.compile(r"TOKEN|SECRET|PASSW|CREDENTIAL|AUTH|_KEYS?$|^KEY_|APIKEY|_PASS$|_PAT$", re.I)
_KEPT = re.compile(r"_(FILE|NAME|DIR|PATH)$", re.I)
_URL_PASSWORD = re.compile(r"://[^/@\s]*:[^/@\s]*@")
#: how long after a bake failed for good a new person's start makes it once more (PersonalFront._spawn_held)
BAKE_AGAIN_S = 900.0
#: why a starting kernel was not laid when it names one this person took before (take), for the page's starting_failed
DEPENDS_WORDS = "it builds on a starting kernel this account took earlier"


def _ready(directory: str, key: str) -> Optional[dict]:
    """The record of the bake in ``directory`` if it is whole, of ``key``, and made by the Python code this process
    would run (rsi_core.identity.CodeMaps: the same module bytes), else None."""
    from rsi_core import identity
    from .. import code_identity, starting_kernels as sk
    try:
        with open(os.path.join(directory, sk.BAKE_RECORD), encoding="utf-8") as f:
            rec = json.load(f)
        with open(os.path.join(directory, sk.BAKE_PACK), "rb") as f:
            sha = hashlib.sha256(f.read()).hexdigest()
    except (OSError, ValueError):
        return None
    if not (isinstance(rec, dict) and rec.get("schema") == sk.BAKE_SCHEMA and rec.get("key") == key
            and (rec.get("pack") or {}).get("sha256") == sha and rec.get("code")):
        return None
    maps = identity.CodeMaps(os.path.join(directory, sk.BAKE_CODE), code_of=code_identity.code_of)
    return rec if maps.holds(rec["code"]) else None


def _is_try(name: str, base: str) -> bool:
    """Whether folder ``name`` of the bakes is a try of ``base`` (``<arch>-<key16>``): the first, or ``<base>-<n>``."""
    return name == base or (name.startswith(base + "-") and name[len(base) + 1:].isdigit())


def _owed(rec: dict) -> list:
    """The kernels a bake's record names as failed that another try might build."""
    return sorted(set(rec.get("failed") or {}) - set(rec.get("unbuildable") or []))


def _withheld(env: dict) -> list:
    """The names of ``env`` whose values BAKE_INPUTS never keeps (_WITHHELD), in order."""
    from rsi_core.proc import TOOL_ENV_PASS_VAR
    passed = {n for n in os.environ.get(TOOL_ENV_PASS_VAR, "").split(os.pathsep) if n}
    return sorted(k for k in env if k in passed or (_WITHHELD.search(k) and not _KEPT.search(k))
                  or _URL_PASSWORD.search(str(env[k])))


def _parts(inputs: dict, withheld) -> dict:
    """A digest of each part of a bake's key (starting_kernels.bake_inputs), and of each name of its environment but
    those withheld, so that two bakes' records tell which parts made their keys differ, and never a value
    (_say_unmatched)."""
    def digest(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()[:16]
    out = {k: digest(v) for k, v in inputs.items() if k != "env"}
    out["env"] = {k: digest(v) for k, v in (inputs.get("env") or {}).items() if k not in withheld}
    return out


def _keep_inputs(directory: str, arch: str, settings: dict, env: dict, inputs: dict, ahead: bool = False) -> bool:
    """Write BAKE_INPUTS into the folder of the bake that stands: its arch, settings and environment as the front gave
    them to its bake, the digests of its key's parts (_parts), and whether it was made ahead of an update's switch
    (Bake.make_ahead). It never fails the bake: a file it cannot write only leaves the next update without a bake made
    ahead, and that update's front then bakes at its start as before. -> whether it was written."""
    from rsi_core.io import atomic_write_json
    from .. import starting_kernels as sk
    names = sorted(k for k in env if k not in sk._KEY_ENV_LEFT_OUT)
    withheld = _withheld({k: env[k] for k in names})
    try:
        atomic_write_json(os.path.join(directory, BAKE_INPUTS),
                          {"arch": arch, "settings": settings, "withheld": withheld, "ahead": ahead,
                           "env": {k: env[k] for k in names if k not in withheld},
                           "parts": _parts(inputs, withheld)}, mode=0o600)
    except (OSError, TypeError, ValueError) as e:
        print(f"[people] the starting bake's inputs could not be kept ({type(e).__name__})", file=sys.stderr,
              flush=True)
        return False
    return True


def _say_baked(arch: str, took: float, tried: int, rec: dict, how: str = "") -> None:
    """The line the release checks wait for once the whole set's bake stands (a duration and 0 failed): how long this
    front took for it, its try, ``how`` it came, and its kernels."""
    print(f"[people] the starting kernels are baked for {arch} in {took:.0f} s (try {tried}{how}): "
          f"{sum(not n.endswith('__ref') for n in rec['kernels'])} built, {len(rec['failed'])} failed"
          + (f" ({', '.join(sorted(rec['failed']))})" if rec["failed"] else ""), file=sys.stderr, flush=True)


def _release_dir(env) -> Optional[str]:
    """The real folder of the self-host release whose environment ``env`` is: the folder of its header precompile
    (LINEINFO_SPLIT_RELEASE_PCH, as starting_kernels.release_spellings reads it), else None."""
    pch = env.get("LINEINFO_SPLIT_RELEASE_PCH") if isinstance(env, dict) else None
    return os.path.realpath(os.path.dirname(pch)) if isinstance(pch, str) and os.path.isabs(pch) else None


def _inputs(directory: str):
    """The BAKE_INPUTS of the bake in ``directory`` (_keep_inputs), or None when it does not read as one. Raises
    FileNotFoundError when there is none."""
    try:
        with open(os.path.join(directory, BAKE_INPUTS), encoding="utf-8") as f:
            rec = json.load(f)
    except FileNotFoundError:
        raise
    except (OSError, ValueError):
        return None
    return rec if isinstance(rec, dict) else None


def _ahead_for(rec) -> Optional[str]:
    """The release (_release_dir) a bake made ahead of an update's switch (Bake.make_ahead) was made for, from its
    BAKE_INPUTS ``rec``; None for any other bake."""
    return _release_dir(rec.get("env")) if isinstance(rec, dict) and rec.get("ahead") is True else None


def _made_ahead(path: str, since: float, own: Optional[str]) -> bool:
    """Whether a front whose release is ``own`` (_release_dir) leaves the folder ``path`` under the bakes when it
    removes the others: an update's bake made ahead of its switch (Bake.make_ahead) for another release that is still
    there, which is the next release's until that release goes, even after this front restarts;
    or a folder with no BAKE_INPUTS that changed since ``since``, this front's start, and holds no record, or one of
    the last minute: a bake still being made ahead, whose child writes its record just before its process writes the
    inputs, or its scratch. This front's own scratch is gone whenever it removes folders, as its one
    thread both bakes and removes, and its start kernel's bakes of other keys go."""
    from .. import starting_kernels as sk
    try:
        release = _ahead_for(_inputs(path))
    except FileNotFoundError:
        try:
            changed = os.stat(path).st_mtime
        except OSError:
            return False
        return changed >= since and (not os.path.lexists(os.path.join(path, sk.BAKE_RECORD))
                                     or time.time() - changed < AHEAD_RECORD_S)
    return release is not None and release != own and os.path.isdir(release)


def _say_unmatched(root: str, arch: str, inputs: dict, own: Optional[str]) -> None:
    """Before a front builds the bake of its key: when a bake made ahead of an update's switch (Bake.make_ahead) for this
    front's release ``own`` is there and not ready for it, say which parts of the key differ, and which names of the
    environment, never a value, or else that the code that made it differs (a folder of this very key whose code map
    does not hold), so that the next release can make one the front takes. One made for another release is the
    next release's, and none of this front's business."""
    try:
        names = sorted(os.listdir(root))
    except OSError:
        return
    for name in names:
        if not name.startswith(arch + "-"):      # neither FIRST_DIR nor a bake's scratch
            continue
        try:
            rec = _inputs(os.path.join(root, name))
        except FileNotFoundError:
            continue
        if own is None or _ahead_for(rec) != own or not isinstance(rec.get("parts"), dict):
            continue
        theirs, mine = rec["parts"], _parts(inputs, rec.get("withheld") or [])
        parts = sorted(k for k in set(mine) | set(theirs) if k != "env" and mine.get(k) != theirs.get(k))
        env_t, env_m = theirs.get("env") or {}, mine["env"]
        names_ = sorted(k for k in set(env_m) | set(env_t) if env_m.get(k) != env_t.get(k))
        said = ", ".join(parts + [f"env {k}" for k in names_[:20]] + (["..."] if len(names_) > 20 else []))
        print(f"[people] the starting kernels' bake made before the switch ({name}) is not this front's, so it builds "
              f"its own: {said or 'the code that made it'} differ", file=sys.stderr, flush=True)


def first_names(manifest=None) -> list:
    """The kernels of a key's first bake: the start kernel (the manifest's default), the kernels it is pinned to as its
    reference (and theirs), and each kernel pinned to any of those however indirectly, which the whole set's take would
    otherwise leave out as one that names a kernel the first take laid (take, DEPENDS_WORDS)."""
    from .. import starting_kernels as sk
    rows = sk.rows(manifest)
    by_name = {r.name: r for r in rows}
    row = next(r for r in rows if r.default)
    names = [row.name]
    while row is not None and row.ref and row.ref not in names:
        names.append(row.ref)
        row = by_name.get(row.ref)
    grew = True
    while grew:
        grew = False
        for r in rows:
            if r.ref in names and r.name not in names:
                names.append(r.name)
                grew = True
    return names


class Bake:
    """The front's bake of the starting set (the module's docstring): ``begin(settings, arch)`` at the front's start
    and at each change of the people's settings or arch, ``offer(home)`` for each new person."""

    def __init__(self, root: str, arch: str, cgroups=None, manifest=None, room=None, first=False):
        self.root, self.arch, self.cgroups = root, arch, cgroups      # root: <people dir>/.starting (people.py)
        self.started = time.time()          # an update's bake made ahead after this is not this front's (_made_ahead)
        self.manifest = manifest            # the release's starting_kernels.toml when None (a test names a smaller set)
        # room(cgroup): the context the bake's child runs in, holding its room in the people's memory
        # (people.py:_bake_room); None runs it at once
        self.room = room
        self.done = threading.Event()       # set while an offer can be made (a bake stands, or one failed for good)
        self.begun = False                  # whether begin() was ever called
        self._mu = threading.Lock()
        self._wanted = None                 # the (settings, arch) the next bake is for (begin)
        self._wake = threading.Event()      # begin()'s word to a bake that waits to try again
        self._thread = None
        self.dir = self.record = None       # the bake that stands, which offer() gives
        self.stood_for = None               # the (settings, arch) it was made for
        self.earlier = []                   # the records of the other ready tries of its key (take: cut off)
        self.why = None                     # why the last bake failed as a whole, in words
        self.took_s = None                  # how long the last bake took, None when one stood ready
        self.final = True                   # no other bake of the standing one's key is to be tried
        self.failed_at = None               # when a bake last failed for good (monotonic), while none stands
        # whether a key's whole set is made only after its start kernel alone (the module's docstring), and the
        # (directory, record, the whole set's key) of that first bake, which offer() gives while the whole set is made
        self.first_bake, self.first_standing = first, None

    def begin(self, settings: dict, arch: Optional[str] = None) -> None:
        """Make the bake for ``settings`` (the settings a person's serve writes, personal_backend.person_settings)
        and ``arch`` (this bake's own when None) stand, on a thread of its own: at once when one stands for its key,
        else after a build. A new person's serve waits for it meanwhile."""
        with self._mu:
            self.arch = arch or self.arch
            self._wanted, self.begun = (settings, self.arch), True
            self.first_standing = None  # the start kernel's own bake of earlier settings is never offered for these
            self.done.clear()
            self._wake.set()
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._run, daemon=True, name="people-starting-bake")
                self._thread.start()

    def wants_begin(self, arch: str) -> bool:
        """Whether a new person's start is to begin the bake (PersonalFront._spawn_held): none began, the front's
        arch is another, or the last bake failed for good BAKE_AGAIN_S ago."""
        with self._mu:
            return (not self.begun or arch != self.arch
                    or (self.done.is_set() and self.record is None and self.failed_at is not None
                        and time.monotonic() - self.failed_at >= BAKE_AGAIN_S))

    def _run(self) -> None:
        retry = None            # (settings, arch, attempt): the next bake of a key in which kernels failed
        while True:
            with self._mu:
                wanted, self._wanted = self._wanted, None
                self._wake.clear()
                if wanted is None and retry is None:
                    self._thread = None
                    self.done.set()
                    return
            if wanted is None:
                if self._wake.wait(BAKE_RETRY_S):
                    continue                        # a begin() came meanwhile: its settings go first
                settings, arch, attempt = retry
            else:
                (settings, arch), attempt = wanted, None
            retry = None
            try:
                retry = self._stand(settings, arch, attempt)
            except Exception as e:                  # noqa: BLE001 - said to each new person, never fatal
                tried = attempt or 1
                why = f"{type(e).__name__}: {e}"[:500]
                print(f"[people] the starting kernels' bake failed (try {tried} of {BAKE_TRIES}): {why}",
                      file=sys.stderr, flush=True)
                if tried < BAKE_TRIES:
                    retry = (settings, arch, tried + 1)
                with self._mu:
                    self.why, self.final = why, retry is None
                    if self.record is None and retry is None:
                        self.failed_at = time.monotonic()
                    # what stands is offered meanwhile; a failure only once it is final
                    if self._wanted is None and (self.record is not None or retry is None):
                        self.done.set()

    def _tries(self, base: str, key: str) -> list:
        """[(directory, record)] of each ready bake of ``key``: ``base`` and each later try's ``<base>-<n>``."""
        found = []
        with contextlib.suppress(FileNotFoundError):
            for name in sorted(os.listdir(self.root)):
                if _is_try(name, base):
                    rec = _ready(os.path.join(self.root, name), key)
                    if rec is not None:
                        found.append((os.path.join(self.root, name), rec))
        return found

    def _best(self, base: str, key: str):
        """(directory, record) of the ready bake of ``key`` in which the fewest kernels are owed, else None."""
        return min(self._tries(base, key), key=lambda t: len(_owed(t[1])), default=None)

    def still(self, offer: dict) -> bool:
        """Whether ``offer`` (offer()) is still what a new person takes: no begin() came since, and the same bake
        stands, or none (a failure's offer names no key): the same key and the same try's pack. The
        front's loop asks before it sends a copy it made outside its locks (people.py:_tell_level). A partial offer
        is so only while the whole set is still being made."""
        with self._mu:
            if offer.get("partial"):
                rec, stands = (self.first_standing or (None, {}))[1], not self.done.is_set()
            else:
                rec, stands = self.record or {}, self.done.is_set()
            return (stands and rec.get("key") == offer.get("key")
                    and (rec.get("pack") or {}).get("sha256") == offer.get("sha256"))

    def ahead(self) -> Optional[str]:
        """The key of the start kernel's own bake while offer() gives it (the whole set is still being made), else
        None: a serve that waits and was given no partial offer of that key is to be told (people_backends.py)."""
        first = self.first_standing     # read without the lock: the front asks under its own (people_backends.py)
        return None if self.done.is_set() or first is None else first[1].get("key")

    def _first_place(self, base: str, key: str) -> tuple:
        """(its kernels, its key, its folder) of the start kernel's own bake of the whole set of ``key`` (``base``)."""
        from .. import starting_kernels as sk
        names = first_names(self.manifest)
        return names, sk.bake_key({"whole": key, "only": names}), os.path.join(self.root, FIRST_DIR, base)

    def _first_ready(self, base: str, key: str) -> Optional[dict]:
        """The record of the start kernel's own bake of ``key`` when one is ready (_ready), else None."""
        if not self.first_bake:
            return None
        try:
            _names, first_key, directory = self._first_place(base, key)
        except (OSError, ValueError):
            return None
        return _ready(directory, first_key)

    def _drop_standing(self) -> None:
        """No bake stands, and new people wait for the next (under _mu)."""
        self.dir = self.record = self.stood_for = self.first_standing = None
        self.earlier = []
        self.done.clear()

    def _stand(self, settings: dict, arch: str, attempt: Optional[int]):
        """Make a bake of ``settings`` and ``arch`` stand: a ready one of its key, else a new build (``attempt``: the
        try of a key in which kernels failed, built beside the one that stands) -> the next try owed, or None."""
        from .. import starting_kernels as sk
        from .tutorial_ops import child_env
        with self._mu:
            # a bake made for other settings or another arch is never offered for these, not even while their key
            # cannot be worked out
            if self.stood_for != (settings, arch):
                self._drop_standing()
        env = child_env()
        own = _release_dir(env)
        inputs = sk.bake_inputs(arch, settings, env, manifest=self.manifest)
        key = sk.bake_key(inputs)
        base = f"{arch}-{key[:16]}"
        with self._mu:
            if self.record is not None and self.record.get("key") != key:
                # nor another key's bake for this one: a file the key names changed between two tries, so the new
                # key's tries begin at the first
                self._drop_standing()
                attempt = None
            if self.first_standing is not None and self.first_standing[2] != key:
                self.first_standing = None          # nor another key's start kernel
        found = None if attempt else self._best(base, key)
        if found is None and not attempt:
            _say_unmatched(self.root, arch, inputs, own)
        # while no whole set stands, its first try's or the next after one that failed as a whole
        if found is None and self.record is None and self.first_bake:
            self._stand_first(settings, arch, key, base, env)
        took = None
        if found is not None:
            directory, rec = found
            tried = int(rec.get("attempt") or 1)
            try:
                made_ahead = _ahead_for(_inputs(directory)) is not None
            except FileNotFoundError:
                made_ahead = False
            if made_ahead:
                # the release checks' line, as this front took no time for it. Not for a bake of its own
                # release a front takes again: a restart of the live front during an update would say a fresh line
                # before the new release's bake stands
                _say_baked(arch, 0.0, tried, rec, ", made before the switch")
                try:
                    first_dir = self._first_place(base, key)[2]
                except (OSError, ValueError, StopIteration):
                    first_dir = None
                if first_dir and os.path.lexists(os.path.join(first_dir, BAKE_INPUTS)):   # this front's now, as the
                    _keep_inputs(first_dir, arch, settings, env, inputs)                   # whole set is
        else:
            tried = attempt or 1
            directory = os.path.join(self.root, base if tried == 1 else f"{base}-{tried}")
            t0 = time.monotonic()
            rec = self._build(directory, key, settings, env, arch, tried)
            took = time.monotonic() - t0
            _say_baked(arch, took, tried, rec)
            with self._mu:
                standing = (self.dir, self.record) if self.record is not None else None
            # this try failed more: the bake that stands stays, unless this try was built into its folder
            if standing is not None and standing[0] != directory and len(_owed(standing[1])) < len(_owed(rec)):
                directory, rec = standing
        retry = (settings, arch, tried + 1) if _owed(rec) and tried < BAKE_TRIES else None
        # the other tries of this key stay, and their records go with each offer: a person whose import of one was
        # cut off before it recorded its passes gets them at their next start, whichever try stands
        # then
        earlier = [r for d, r in self._tries(base, key) if d != directory]
        # and the start kernel's own bake, whose import a serve may have cut off before it recorded that kernel and its
        # passes; its cubin is its own, as its folder is (take: cut_off)
        with self._mu:
            standing = self.first_standing
        first = standing[1] if standing is not None and standing[2] == key else self._first_ready(base, key)
        if first is not None:
            earlier.append(first)
        _keep_inputs(directory, arch, settings, env, inputs)
        with self._mu:
            self.dir, self.record, self.stood_for, self.earlier = directory, rec, (settings, arch), earlier
            self.why, self.took_s, self.final, self.failed_at = None, took, retry is None, None
            if self._wanted is None:
                self.done.set()
        # the bakes of other keys go, as no new person takes them and each person took a copy of their own, and so
        # does the scratch of a bake whose front was killed (this thread alone bakes, and an offer copies under _mu,
        # so none reads a folder that goes), but not an update's bake made ahead of its switch while this front ran,
        # which is the next release's (_made_ahead)
        for name in os.listdir(self.root):
            path = os.path.join(self.root, name)
            if not os.path.isdir(path) or os.path.islink(path):
                continue
            if name == FIRST_DIR:                   # the start kernels' own bakes: all but this key's
                try:
                    inners = os.listdir(path)
                except OSError:
                    inners = []                     # never a reason to fail the whole set that stands now
                for inner in inners:
                    if inner != base and os.path.isdir(os.path.join(path, inner)) \
                            and not os.path.islink(os.path.join(path, inner)) \
                            and not _made_ahead(os.path.join(path, inner), self.started, own):
                        shutil.rmtree(os.path.join(path, inner), ignore_errors=True)
            elif not _is_try(name, base) and not _made_ahead(path, self.started, own):
                shutil.rmtree(path, ignore_errors=True)
        return retry

    def _stand_first(self, settings: dict, arch: str, key: str, base: str, env: dict) -> None:
        """Before the whole set of ``key`` is made: make the start kernel's own bake stand (a ready one, else a build
        of first_names alone, seconds where the whole set takes a minute or more), which offer() then gives while the
        whole set is made. One in which a kernel failed is not offered, and a failure is only said: the whole set's
        bake goes on either way."""
        try:
            names, first_key, directory = self._first_place(base, key)
            rec, took = _ready(directory, first_key), None
            # one in which a kernel failed that another try might build is made again, never kept for the release
            if rec is None or _owed(rec):
                for folder in (self.root, os.path.dirname(directory)):     # each no person's, as .starting is
                    os.makedirs(folder, mode=0o700, exist_ok=True)
                t0 = time.monotonic()
                rec = self._build_first(directory, first_key, settings, env, arch, names)
                took = time.monotonic() - t0
        except Exception as e:                      # noqa: BLE001 - the whole set's bake goes on
            # the child's words may say anything, and "are baked" and "bake failed" are the release checks' words for
            # the whole set, in any case or spacing
            why = _RELEASE_WORDS.sub(lambda m: "bake stopped" if m.group(0).lower().startswith("bake") else "are built",
                                     f"{type(e).__name__}: {e}")
            print(f"[people] the start kernel could not be made ahead of the others, so new people wait for the whole "
                  f"set: {why}"[:500], file=sys.stderr, flush=True)
            return
        if rec["failed"] or not rec["kernels"]:
            failed = ", ".join(sorted(rec["failed"]))
            print(f"[people] the start kernel could not be made ahead of the others ({failed}), so new people wait for "
                  "the whole set", file=sys.stderr, flush=True)
            return
        # never the words the release's checks wait for (the whole set's "are baked" or "bake failed" line, _stand and
        # _run), which the first bake's lines must not contain
        print(f"[people] the start kernel {names[0]} is ready for {arch} "
              + (f"in {took:.0f} s" if took is not None else "from before") + ", ahead of the other starting kernels",
              file=sys.stderr, flush=True)
        with self._mu:
            if self._wanted is None:                # else a begin() came: its own bake goes first
                self.first_standing = (directory, rec, key)

    def make_ahead(self, settings: dict, arch: str, release_as=()) -> str:
        """Make a bake of ``settings`` and ``arch`` stand in this process's own environment, as _stand does, for an
        update before its switch (``python -m lineinfo_split.serve.starting_bake ahead``): the start kernel's own
        bake first, then the whole set, each unless one of its key is ready. It removes no other bake, since the live
        front's stands beside it, and its BAKE_INPUTS says it was made ahead. ``release_as``: the spellings that name
        the live release until the switch, which the key names as the new front's release (starting_kernels.
        release_spellings). -> the line to say. Raises what a build raises."""
        from .. import starting_kernels as sk
        from .tutorial_ops import child_env
        env = child_env()
        inputs = sk.bake_inputs(arch, settings, env, manifest=self.manifest, release_as=release_as)
        key = sk.bake_key(inputs)
        base = f"{arch}-{key[:16]}"
        found = self._best(base, key)
        if found is not None:
            return f"one of this key stands from before ({os.path.basename(found[0])})"
        # a folder of this key that holds a record the code here does not take is the live front's own (two releases
        # whose stamps name no commit can give one key): a build would remove it while that front offers it
        directory = os.path.join(self.root, base)
        _names, first_key, first_dir = self._first_place(base, key)
        held = [d for d, k in ((directory, key), (first_dir, first_key))
                if os.path.lexists(os.path.join(d, sk.BAKE_RECORD)) and _ready(d, k) is None]
        if held:
            raise RuntimeError(f"{os.path.basename(held[0])} holds a bake of this key for other code, which the live "
                               "front may be offering, so none is made ahead")
        self._drop_ahead(_release_dir(env), keep=(directory, first_dir))   # first, as a build may fail
        if self.first_bake:
            self._stand_first(settings, arch, key, base, env)
            if os.path.lexists(os.path.join(first_dir, sk.BAKE_RECORD)):
                _keep_inputs(first_dir, arch, settings, env, inputs, ahead=True)    # which the live front then spares
        t0 = time.monotonic()
        rec = self._build(directory, key, settings, env, arch, 1)
        built = sum(not n.endswith("__ref") for n in rec["kernels"])
        said = f"{built} built and {len(rec['failed'])} failed in {time.monotonic() - t0:.0f} s ({base})"
        if _owed(rec):
            # not kept: the new front would take it and skip the start kernel's own bake and the tries after, so its
            # people would miss a kernel a try of its own might build; it bakes the whole set itself.
            # One no try would build (_owed) fails the same in the front's own bake
            shutil.rmtree(directory, ignore_errors=True)
            return said + ", not kept, as a try might build the kernels that failed"
        if not _keep_inputs(directory, arch, settings, env, inputs, ahead=True):
            # unmarked, the new front would take it without the release checks' line
            shutil.rmtree(directory, ignore_errors=True)
            return said + ", not kept, as its inputs could not be written"
        return said

    def _drop_ahead(self, release: Optional[str], keep: tuple) -> None:
        """Remove the bakes made ahead for the release folder ``release`` (_ahead_for), but those in ``keep``: an update
        prepared again for the same folder gets new stamps, so a new key, and a front leaves every bake made ahead for
        a release that is still there (_made_ahead)."""
        if release is None:
            return
        first = os.path.join(self.root, FIRST_DIR)
        for folder in (self.root, first):
            try:
                names = os.listdir(folder)
            except OSError:
                continue
            for name in names:
                path = os.path.join(folder, name)
                if path in keep or path == first or not os.path.isdir(path) or os.path.islink(path):
                    continue
                try:
                    if _ahead_for(_inputs(path)) == release:
                        shutil.rmtree(path, ignore_errors=True)
                except FileNotFoundError:
                    continue

    def _build(self, directory: str, key: str, settings: dict, env: dict, arch: str, attempt: int) -> dict:
        """Bake try ``attempt`` of the whole set into ``directory`` (_bake_child)."""
        return self._bake_child(directory, key, settings, env, arch, ["--attempt", str(attempt)])

    def _build_first(self, directory: str, key: str, settings: dict, env: dict, arch: str, names: list) -> dict:
        """Bake only the kernels ``names`` into ``directory`` (_bake_child): the start kernel's own bake."""
        return self._bake_child(directory, key, settings, env, arch, [a for n in names for a in ("--only", n)],
                                timeout=FIRST_TIMEOUT_S)

    def _bake_child(self, directory: str, key: str, settings: dict, env: dict, arch: str, extra: list,
                    timeout: Optional[float] = None) -> dict:
        """Bake into ``directory`` itself, whose path every cubin's line table then names (the person sees it in
        their kernels' debug sections: the people dir, the arch and the key, never a person). Its record is
        written last, so a bake cut off is never ready (_ready) and is made again."""
        from .. import starting_kernels as sk, tied_start
        from .pipe_memo import stamp_child
        from .tutorial_ops import _child_failed_words
        os.makedirs(self.root, mode=0o700, exist_ok=True)
        if os.path.lexists(directory):
            shutil.rmtree(directory)
        scratch = tempfile.mkdtemp(prefix=".baking-", dir=self.root)     # its settings and its TMPDIR
        cgroup, built = None, False
        try:
            with open(os.path.join(scratch, "settings.json"), "w", encoding="utf-8") as f:
                json.dump(settings, f)
            command = ["-m", "lineinfo_split.serve.starting_bake", "bake", "--out", directory,
                       "--arch", arch, "--settings", os.path.join(scratch, "settings.json"), "--key", key,
                       *extra, *(["--manifest", str(self.manifest)] if self.manifest else [])]
            # in a person's cgroup of its own, so the people's memory counts it and its cap bounds it, as each
            # person's install was bounded when every person built their own, and once the front's admission
            # lets its room through. tied_start moves it there before it runs, at nice 19
            # and tied to this thread, as the install child is (tutorial_ops._child), with no preexec_fn
            cgroup = self.cgroups.prepare() if self.cgroups is not None else None
            where = (self.cgroups.path(cgroup) if cgroup else None) or ""      # tied_start's "" is no cgroup
            with (self.room(cgroup) if self.room is not None else contextlib.nullcontext()):
                r = subprocess.run(tied_start.argv(command, nice=19, cgroup=where),
                                   env=stamp_child({**env, "TMPDIR": scratch}), capture_output=True,
                                   text=True, timeout=BAKE_TIMEOUT_S if timeout is None else timeout, cwd=scratch)
            if r.returncode != 0:
                raise RuntimeError(_child_failed_words("bake", r.returncode, (r.stderr or "").strip().splitlines(),
                                                       {scratch: "<bake>"}))
            with open(os.path.join(directory, sk.BAKE_RECORD), encoding="utf-8") as f:
                rec = json.load(f)
            built = True
            return rec
        finally:
            if cgroup:
                self.cgroups.release(cgroup)
            shutil.rmtree(scratch, ignore_errors=True)
            if not built:
                shutil.rmtree(directory, ignore_errors=True)

    def offer(self, home: str, name: str = HOME_PACK) -> Optional[dict]:
        """What ``home``'s new serve takes (:func:`take`), or None while the bake runs. The pack is copied into the
        home first, under the lock, so the folder it comes from stays until the copy ends (_stand). A bake that failed
        for good offers its words alone, and the serve then finishes nothing, so its next start takes the next bake.
        ``final`` is False while another bake of the key is to be tried: the serve then finishes its install only if
        no kernel failed, so its next start takes the kernels a later bake built. While the whole set is made, the
        start kernel's own bake is offered as ``partial`` (_offer_first)."""
        from .. import starting_kernels as sk
        with self._mu:
            if not self.done.is_set():
                return self._offer_first(home, HOME_FIRST_NOTE_PACK if name == HOME_NOTE_PACK else HOME_FIRST_PACK)
            directory, rec, why, final, earlier = self.dir, self.record, self.why, self.final, self.earlier
            if rec is None:
                return {"failed": {"(all)": f"the starting kernels could not be built for this release: {why}"}}
            try:
                pack = _copy_into(os.path.join(directory, sk.BAKE_PACK), home, name)
            except OSError as e:
                return {"failed": {"(all)": f"the starting kernels could not be copied into this workspace: "
                                            f"{e.strerror or e}"}}
        return {"key": rec["key"], "pack": pack, "sha256": rec["pack"]["sha256"], "bytes": rec["pack"]["bytes"],
                "kernels": rec["kernels"], "passes": rec["passes"], "failed": rec["failed"], "final": final,
                "earlier": [{"kernels": r["kernels"], "passes": r["passes"]} for r in earlier],
                # the kernels the serve lays first from this pack, so the page opens the start kernel before the
                # other kernels are in (take's only; personal_backend._install_starting)
                "first": self._first_names() if self.first_bake else None}

    def _first_names(self) -> Optional[list]:
        """first_names of this bake's manifest, or None when it names no start kernel or cannot be read."""
        try:
            return first_names(self.manifest)
        except (OSError, ValueError, StopIteration):
            return None

    def _offer_first(self, home: str, name: str) -> Optional[dict]:
        """offer()'s answer while the whole set is made (under _mu): the start kernel's own bake, copied into the
        home as ``name`` (HOME_FIRST_PACK or HOME_FIRST_NOTE_PACK), as a partial offer, which the serve takes and then
        waits for the whole set's note; else None."""
        from .. import starting_kernels as sk
        if self.first_standing is None:
            return None
        directory, rec, _whole = self.first_standing
        try:
            pack = _copy_into(os.path.join(directory, sk.BAKE_PACK), home, name)
        except OSError:
            return None                             # the whole set's note comes as it would have
        return {"key": rec["key"], "pack": pack, "sha256": rec["pack"]["sha256"], "bytes": rec["pack"]["bytes"],
                "kernels": rec["kernels"], "passes": rec["passes"], "failed": {}, "final": True, "partial": True,
                "earlier": []}


def _copy_into(pack: str, home: str, name: str = HOME_PACK) -> str:
    """Copy ``pack`` into ``home`` as ``name`` -> its path. The home is the person's, so nothing in it is
    followed: an old entry of that name goes (a link is removed, never what it names) and a new file is made. The
    bake's pack is opened first, so a pack that cannot be read leaves nothing in the home."""
    from ..nofollow import open_nofollow
    with open(pack, "rb") as src:
        fd = os.open(home, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
        try:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(name, dir_fd=fd)
            out = open_nofollow(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC, 0o600, dir_fd=fd)
            try:
                with os.fdopen(out, "wb") as dst:
                    shutil.copyfileobj(src, dst)
            except OSError:
                with contextlib.suppress(OSError):
                    os.unlink(name, dir_fd=fd)
                raise
        finally:
            os.close(fd)
    return os.path.join(home, name)


def take(data_dir: str, workdir: str, offer: dict, flags_policy=None, only=None) -> dict:
    """In a new person's serve: import the bake ``offer`` names (Bake.offer) into this store and update its install
    record -> ``{installed, kept, failed, ms}``. The pack must be the bake's (its sha256 and size), and a kernel the
    store holds already is kept as it is. Each pass the bake's checks recorded is recorded here for exactly that
    kernel's cubin, where the store's kernel is that cubin: one this import laid, or one an earlier import of a bake
    laid before it was cut off. With no pack (a failed bake), or while a kernel failed and another bake is to be
    tried (not ``final``), the record stays unfinished, so the serve's next start takes the next bake. The reference a
    failed kernel is pinned to (a row's ``ref``) waits for that bake too, so the two always come together. So does a
    ``partial`` offer (the start kernel's own bake, Bake._offer_first), whose take the whole set's follows. With
    ``only`` (the offer's ``first``), the import lays only those kernels and their twins, and the record stays unfinished
    with the pack kept, so the take of the whole offer that follows lays the rest from the same pack."""
    from .. import items, starting_kernels as sk, verifications
    from ..items.pack import present
    from ..names import is_twin, twin_name
    from ..nofollow import read_regular
    from ..versions import read_artifact
    from .store_ops import import_checked
    if not isinstance(offer, dict):
        raise ValueError("no bake of the starting kernels was offered")
    t0 = time.monotonic()
    data_dir, workdir = os.path.abspath(data_dir), os.path.abspath(workdir)
    sk.begin(data_dir)
    rec = sk.read_record(data_dir) or {}
    # the kernels and twins this take may lay (only), else None for all the pack's
    names = None if only is None else {n for d in only for n in (d, twin_name(d))}
    failed = {n: why for n, why in (offer.get("failed") or {}).items() if names is None or n in names}
    installed, kept, laid = [], [], {}
    done = set(rec.get("done") or [])
    kernels = dict((rec.get("bake") or {}).get("kernels") or {})
    path = offer.get("pack")
    if path:
        # a regular file of the bake's size: the home is this person's, so their tools may have put anything there
        blob = read_regular(path, max_bytes=int(offer["bytes"]))
        if hashlib.sha256(blob).hexdigest() != offer.get("sha256"):
            raise ValueError("the starting kernels' pack in this home is not the release's bake")
        # {kernel: the sha256 of each cubin the pack lays for it}, read from the pack the import checks
        # {kernel: the sha256 of each cubin the pack carries for it}, read before leave_out drops any kernel, so a
        # cut-off one it drops still gets this offer's passes for exactly these
        cubins: dict = {}
        # each kernel left out only because it names one an earlier take installed, which this store may no longer
        # hold (items/pack.py:_Pack.leave_out), and the kernels the pack lays once it has
        dependent, laying = set(), set()
        # while another try is to come, the reference of a kernel that failed waits for it: taken alone now, it would
        # keep its kernel out of every later offer, as one that names a kernel an earlier take installed
        waiting = set() if offer.get("final", True) is True else {
            row.ref for name, row in sk.listed().items() if name in failed and row.ref} - done

        def note_cubins(p, _workdir):
            for kernel in p.kernels():
                cubins[kernel] = {hashlib.sha256(b).hexdigest()
                                  for rel, b in p.work.get(kernel, {}).items() if rel.endswith(".cubin")}
            for ref, item in p.items.items():
                cubins.setdefault(p.kernel_of[ref], set()).update(
                    hashlib.sha256(b).hexdigest() for rel, b in item["files"].items() if rel.endswith(".cubin"))
            # a kernel an earlier take installed is never laid again, as its person may have deleted it since, as
            # install never builds again one its record names
            asked = {n for d in done | waiting for n in (d, twin_name(d))}
            # with only, the pack's other kernels wait for the take of the whole offer (first_names leaves none of the
            # ones laid now naming one of them)
            aside = set() if names is None else set(p.kernels()) - names
            dependent.update(n for n in p.leave_out(asked | aside) - asked - aside if not is_twin(n))
            laying.update(p.kernels())
        # in batches also where the store holds only the start kernel's kernels a first take laid; any other
        # store as import_pack decides, so a cut-off import's next take goes on kernel by kernel, the second take's too,
        # whose kernels the store holds before its record names them
        ahead = {n for d in done for n in (d, twin_name(d))}
        batch = True if done and done <= set(offer.get("first") or ()) and not items.live_kernels(
            data_dir, sorted(set(offer.get("kernels") or {}) - ahead)) else None
        rep = import_checked(data_dir, workdir, blob, flags_policy=flags_policy, also=note_cubins, batch=batch)
        tries = [offer, *(offer.get("earlier") or [])]

        def cut_off(name):
            """The try of the bake whose cubin a kernel the import skipped is, when an import of that try laid it and
            was cut off before this record named it, else None."""
            if name in done or any(twin_name(d) == name for d in done):
                return None
            try:
                sha = sk.artifact_cubin(read_artifact(data_dir, name))
            except (OSError, ValueError):
                return None
            return next((t for t in tries if sha is not None and (t.get("kernels") or {}).get(name) == sha), None)
        # {kernel: the try it came from}: each the import laid now, and each such cut-off one, whose passes are
        # recorded now: any kernel a try named, as the one that stands may have failed it
        laid = {n: offer for n in laying - set(rep["skipped"])}
        named = sorted({n for t in tries for n in (t.get("kernels") or {}) if names is None or n in names} - set(laid))
        laid.update({n: t for n in named if (t := cut_off(n)) is not None})
        installed = sorted(n for n in laid if not is_twin(n))
        # a kernel left out as it names one the store took before is the person's own where the store holds its
        # name, as the import would have skipped it too
        held = {n for n in dependent - set(laid)
                if present(data_dir, workdir, n, items.live_kernels(data_dir, [n]))}
        kept = sorted({n for n in rep["skipped"] if not is_twin(n) and n not in laid} | held)
        for kernel, t in laid.items():
            for p in t.get("passes") or []:
                sha = p.get("cubin_sha256")
                # this pack's passes for exactly the cubins it carries for the kernel, laid now or by an import of it
                # that was cut off; an earlier try's cut-off kernel is that try's whole, as its artifact's cubin shows
                if p.get("kernel") == kernel and (t is not offer or sha in cubins.get(kernel, ())) and \
                        verifications.judge(data_dir, sha, kernel).state != verifications.PASSED:
                    verifications.record(data_dir, kernel, sha, verifications.PASSED,
                                         producer=f"{verifications.STARTING} {str(offer.get('key'))[:16]}")
        kernels.update({n: t["kernels"][n] for n, t in laid.items() if n in (t.get("kernels") or {})})
        failed.update({n: DEPENDS_WORDS for n in dependent})
        # a kernel this store holds or once took is no failure of its, whichever try failed it
        failed = {n: why for n, why in failed.items() if n not in done | set(installed) | set(kept)}
        # either copy of the front's (Bake.offer), and either partial one's; a partial take removes only its own, as a
        # note may have made the whole set's meanwhile
        for name in (() if only is not None else (os.path.basename(path),) if offer.get("partial") else
                     (HOME_PACK, HOME_NOTE_PACK, HOME_FIRST_PACK, HOME_FIRST_NOTE_PACK)):
            with contextlib.suppress(FileNotFoundError):
                os.unlink(os.path.join(os.path.dirname(path), name))
    ms = round((time.monotonic() - t0) * 1000)
    # the bake's key and the cubin sha256 the bake built each kernel this store took with, which the release check
    # holds this store's kernels to
    sk.write_record(data_dir, dict(rec, done=sorted(set(rec.get("done") or []) | set(installed)), kept=kept,
                                   failed=sorted(failed),
                                   finished=bool(path) and (not failed or offer.get("final", True) is True)
                                   and not offer.get("partial") and only is None,
                                   bake={"key": offer.get("key"), "kernels": kernels, "ms": ms}))
    return {"installed": installed, "kept": kept, "failed": failed, "ms": ms}


def _ahead(root: str, inputs_path: str, release_as=()) -> int:
    """The ``ahead`` command (main) -> 0 with its line on stdout, or 2 with why it made no bake on stderr. The
    `timeout` that bounds it ends it with a SIGTERM, taken as SystemExit, so that the bake's child is killed and its
    scratch and unfinished folder go (Bake._bake_child), and no scratch is left to hold up a check that waits for the
    bake to stand."""
    import signal

    def stop(signum, frame):
        raise SystemExit(f"stopped by {signal.Signals(signum).name}")
    signal.signal(signal.SIGTERM, stop)
    try:
        with open(inputs_path, encoding="utf-8") as f:
            rec = json.load(f)
        if rec.get("withheld"):
            raise ValueError(f"the live front's record withheld {len(rec['withheld'])} name(s) that may hold a "
                             "credential, and the key needs their values")
        line = Bake(root, rec["arch"], first=True).make_ahead(rec["settings"], rec["arch"], release_as)
    except (Exception, SystemExit) as e:            # noqa: BLE001 - the front bakes at its start instead
        print(f"no bake ahead: {type(e).__name__}: {e}"[:500], file=sys.stderr, flush=True)
        return 2
    print(line, flush=True)
    return 0


def main(argv=None) -> int:
    """The bake's child (Bake._build): starting_kernels.bake with the serve's kernel_delete passed in, since
    starting_kernels imports nothing of the serve (tests/test_serve_import_ratchet.py) -> 0 with the record as JSON on
    stdout, or 2 with the refusal as JSON on stderr."""
    import argparse
    import importlib
    import tomllib
    from .. import starting_kernels as sk
    from . import kernel_delete
    # this module runs as the child's __main__ (python -m), which the code map leaves out (identity.code with
    # entry=False): imported under its own name too, from the same file, it is in the map beside starting_kernels, so
    # a release that changes only either module bakes again
    importlib.import_module(__spec__.name)
    ap = argparse.ArgumentParser(prog="python -m lineinfo_split.serve.starting_bake",
                                 description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bake", help="build the set once into a store that belongs to no person and export it "
                                    "(Bake runs it)")
    b.add_argument("--out", required=True, help="a new directory")
    b.add_argument("--arch", required=True)
    b.add_argument("--settings", required=True, help="a JSON file: the settings a person's serve writes")
    b.add_argument("--key", required=True)
    b.add_argument("--manifest", default=None, help="another starting_kernels.toml (a test's smaller set)")
    b.add_argument("--attempt", type=int, default=1, help="which bake of this key this is (Bake)")
    b.add_argument("--only", action="append", default=None,
                   help="build only this kernel of the set, once per kernel (Bake's first bake: the start kernel)")
    h = sub.add_parser("ahead", help="make the bake of a live front's inputs in this process's environment, before an "
                                     "update's switch (Bake.make_ahead; studio/cloud/selfhost's bake_starting_ahead)")
    h.add_argument("--root", required=True, help="the people's .starting folder")
    h.add_argument("--inputs", required=True, help="the live front's BAKE_INPUTS, whose arch and settings it bakes for")
    h.add_argument("--release-as", action="append", default=[],
                   help="a spelling of the live release until the switch (KG_HOME/current, its real folder), once each")
    a = ap.parse_args(argv)
    if a.cmd == "ahead":
        return _ahead(a.root, a.inputs, a.release_as)
    try:
        with open(a.settings, encoding="utf-8") as f:
            out = sk.bake(a.out, a.arch, json.load(f), a.key, manifest=a.manifest, attempt=a.attempt,
                          kernel_delete=kernel_delete, only=a.only)
    except (OSError, ValueError, tomllib.TOMLDecodeError) as e:
        print(json.dumps({"ok": False, "code": "starting_manifest", "error": str(e)}), file=sys.stderr)
        return 2
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
