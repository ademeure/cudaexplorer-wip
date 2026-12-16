"""The one way a process gets the scheduler of record, whichever unit asks (KernelBox's edit verbs,
KernelScope's inline SASS): ``load`` keeps one Scheduler per (arch, mode, bundle, reference-free
switch) for the whole process, and ``bundle_problem`` is the one bundle check. Both refuse with
``Unavailable``, so every entry point says the same words. README.md "Loading" has the contract.
"""

from __future__ import annotations

import json
import os
import threading
import time

import artifact_io
import input_identity
import stall_knobs
import hardware_timing
import sass_rw
import unsafe_rows
from rsi_core import sched_presets

from . import rs_backend
from .api import ArtifactBundle, Scheduler, input_stamp, is_prediction_floor, rw_synth_path
from .posture import scope_stamps


class Unavailable(RuntimeError):
    """The scheduler of record cannot load here: the words say why and what to set."""


# One build at a time: a build reloads process-global tables (sass_rw's synth tier).
_LOCK = threading.RLock()
ENGINES: dict = {}     # key() -> _Engine
_PROBES: dict = {}      # the bundle files' stamps -> the deep check's answer


class _Engine:
    __slots__ = ("sched", "stamp", "load_s", "warm", "warm_lock")

    def __init__(self, sched, stamp, load_s):
        self.sched, self.stamp, self.load_s = sched, stamp, load_s
        self.warm, self.warm_lock = False, threading.Lock()


def _bundle(data_dir) -> ArtifactBundle:
    return ArtifactBundle(data_dir=data_dir) if data_dir else ArtifactBundle()


def _engine(mode: str) -> str:
    """The Scheduler mode a spelling runs (rsi_core.sched_presets): every name of one schedule, old
    names and "+" spellings included, shares one engine and one grant check. An unknown mode stays as
    it is, for the Scheduler to refuse in its own words."""
    try:
        return sched_presets.parse(mode).engine
    except ValueError:
        return mode


def key(arch: str, mode: str, data_dir: str | None = None) -> tuple:
    """A Scheduler reads SASS_SCHED_REFERENCE_FREE once, when built, so the switch keys it."""
    mode = _engine(mode)
    rf = os.environ.get("SASS_SCHED_REFERENCE_FREE", "").strip()
    law = ()
    if mode == hardware_timing.POSTURE:
        # hardware mode's floors come from the timing law and NVIDIA's contract: a change to
        # either is a new engine
        law = (hardware_timing.inputs_id(),)
    return (arch, mode, _bundle(data_dir).data_dir) + (
        () if rf in ("", "0") else ("reference-free=" + rf,)) + law


def _inputs(bundle: ArtifactBundle, arch: str) -> list:
    """Every file a build reads once: the bundle's, and the arch's rw_synth and pipe catalog."""
    return list(bundle.required_files(optional=True)) + [rw_synth_path(arch), bundle.pipes_for(arch)]


def bundle_inputs(bundle: ArtifactBundle, arch: str) -> list:
    """Public accessor returning every input file path hashed by ``bundle_stamp``."""
    return _inputs(bundle, arch)


def _stamp(bundle: ArtifactBundle, arch: str) -> tuple:
    """The rest a build reads once: the knobs as set, and the path and content of each file
    ``_inputs`` names, so a file rewritten in place under the same name is a new engine, unless it
    was rewritten with the same bytes. Content is the size and digest that api.input_stamp gives,
    or physical_stamp's in the two cases _file_stamp's comment names, beside the file's absolute
    path (_file_stamp), so a copy of the bundle in another folder is another engine.
    No path is written relative to a root (artifact_io.rooted_path), because the roots move with
    SASS_SCHED_DATA while the bundle stays the one the key names: SASS_SCHED_DATA unset, or set to
    that same bundle, keeps one engine."""
    return (_knobs(), tuple(_file_stamp(bundle, arch, p) for p in _inputs(bundle, arch)))


def bundle_stamp(bundle: ArtifactBundle, arch: str) -> tuple:
    """Public accessor returning the current input stamp for ``(bundle, arch)``."""
    return _stamp(bundle, arch)


def _knobs() -> tuple:
    return tuple(kv for kv in artifact_io.env_knobs(rooted=False)
                 if kv[0] not in ("SASS_SCHED_REFERENCE_FREE", "SASS_SCHED_DATA"))


def _scope_key(bundle: ArtifactBundle, arch: str) -> tuple:
    """What a share_scope block keeps one stamp for (posture.scope_stamps): the bundle dir, arch,
    knobs and input files. The files are in the key because settings that are not knobs move one
    (FLOORS_STRICT, FLOORS_CALIB, PRED_FLOORS_JOINT, SASS_RW_SYNTH_DIR, and SASS_SCHED_DATA, which
    names one of analyze_deps._default_pipes' pipe catalogs), and so can the bundle's own files:
    whether a file exists, and the ``_meta.arch`` of the bundle's pipes.json, by which pipes_for
    picks the pipe catalog. Each file is keyed by the path it names in this process as
    _file_stamp writes it, because a relative path names another file once the process changes
    directory. The mode is not, because the stamp does not read it."""
    return (bundle.data_dir, arch, _knobs(), tuple((p, _here(p)) for p in _inputs(bundle, arch)))


def _here(p):
    """``p``'s absolute path in this process, a leading "~" expanded first, or None when ``p`` is
    None (an input with no file: no rw_synth artifact, or SASS_RW_SYNTH=0) or
    relative with the working directory gone."""
    if p is None:
        return None
    try:
        return os.path.abspath(os.path.expanduser(p))
    except OSError:
        return None


def _file_stamp(bundle, arch, p):
    """``p``'s absolute path in this process, then the size and digest of input_stamp's stamp, but
    for the two cases with the working directory gone that the comment below names. Absolute,
    because a relative bundle dir names another bundle once the process changes directory, and the
    engine's Tables hold the files they read at run time by path. A leading "~" is expanded first,
    as artifact_io reads the file, so it names one file from every working dir.
    For a file other than the two prediction-floor files, input_stamp is artifact_io.rooted_stamp,
    whose size and digest are physical_stamp's, so the size and digest come from physical_stamp,
    without the two rooted paths that rooted_stamp adds and this stamp drops. An _entry check that
    finds an engine stamps each file again, outside a share_scope block always and inside one when
    the block's kept stamp does not answer it, so that saves about half of the check's time.
    """
    try:
        got = (input_stamp(bundle, arch, p) if is_prediction_floor(bundle, p)
               else artifact_io.physical_stamp(p))
        # In the try, where rooted_stamp took the absolute path: a relative path whose working
        # directory is gone is unreadable. Two cases still differ from input_stamp, both with the
        # working directory gone, where rooted_stamp cannot write its rooted paths and calls the
        # file unreadable: SASS_SCHED_DATA relative (every file but the two prediction-floor files,
        # which keep input_stamp's stamp here too), and a path spelled from "~",
        # which rooted_path does not expand. Here such a file keeps physical_stamp's size and
        # digest, which follow its bytes.
        return None if got is None else (os.path.abspath(os.path.expanduser(p)),) + tuple(got[2:])
    except Exception as e:  # noqa: BLE001 -- a file this process cannot stamp; the build refuses it
        return (str(p), "unreadable", type(e).__name__)


def _granted(mode, grant) -> None:
    """unsafe_measured (nvidia_mimicry+rows) is served to its Grant's holder only, a hit included."""
    if _engine(mode) == unsafe_rows.POSTURE:
        try:
            unsafe_rows.check_grant(grant)
        except ValueError as e:
            raise Unavailable(str(e)) from e


def _entry(arch, mode, data_dir):
    """The built engine's record when it was built under today's knobs, paths and bytes, else None.
    A check that finds no engine returns None at once, without a stamp. Outside a share_scope
    block every other check stamps the files. Inside one (posture.scope_stamps, the outermost
    block's: KernelScope's patch_cubin opens it around a whole patch, kerneltools' per-kernel
    blocks join it, and a child forked inside it reads its copy of it), an engine whose stamp is
    the block's kept stamp (_scope_key) is served without a stamp. Any other check that finds an
    engine stamps once: a stamp that equals the engine's becomes the block's, so the block finds
    an engine built or adopted under newer bytes, and the block's first stamp is kept even when
    it misses (dict.setdefault, so two threads that copied the
    block's context keep one). A stamp that matches no engine never replaces the kept one, so a
    stale engine of another mode leaves the block on its own.
    What a kept stamp misses: new bytes at a path while the block is
    open, a file rewritten in place or a link on its path moved, are seen by the next outermost
    block, by the next call outside any block, or once a check in the block finds an engine built
    under them. Until then the block's engine reads them in what it builds at first use, such as
    its conservative tables' exact twin, which is built from them, while its prediction floors
    refuse them if they are first read after the change (a read before it is kept)."""
    b = _bundle(data_dir)
    e = ENGINES.get(key(arch, mode, b.data_dir))
    if e is None:
        return None
    kept = scope_stamps()
    if kept is None:
        return e if e.stamp == _stamp(b, arch) else None
    k = _scope_key(b, arch)
    if kept.get(k) == e.stamp:
        return e
    now = _stamp(b, arch)
    if now == e.stamp:
        kept[k] = now
        return e
    kept.setdefault(k, now)
    return None


def resident(arch: str, mode: str, data_dir: str | None = None, *, grant=None):
    """The process's built Scheduler for (arch, mode), or None. Never waits for a build."""
    rs_backend.enabled()                      # an invalid SASS_SCHED_RS raises here, as everywhere
    _granted(mode, grant)
    e = _entry(arch, mode, data_dir)
    return e.sched if e is not None else None


def load(arch: str, mode: str = "conservative", data_dir: str | None = None, *, grant=None, diagnostic=None):
    """The process's Scheduler for (arch, mode) on the bundle at ``data_dir`` (None:
    ``SASS_SCHED_DATA``, default: the checkout's scheduler/), built once and shared by every caller. A call under
    other knobs or artifact paths replaces it, so a process never holds two for one key. ``grant``:
    unsafe_measured's, asked on every call, a hit included; ``diagnostic`` reaches the build only.
    It is the full Python Scheduler whatever SASS_SCHED_RS says, so every caller of the loader (KernelBox's
    edits, KernelScope's inline SASS, regflow's move gate) and every call on it, internal ones included, runs
    on Python, and the Rust bridge exports its tables from it. Raises Unavailable, and RuntimeError while
    SASS_SCHED_RS is invalid."""
    rs_backend.enabled()                      # an invalid SASS_SCHED_RS raises here, as everywhere
    _granted(mode, grant)
    mode = _engine(mode)
    e = _entry(arch, mode, data_dir)
    if e is not None:                         # lock-free: a hit never waits behind a build
        return e.sched
    b = _bundle(data_dir)
    k = key(arch, mode, b.data_dir)
    with _LOCK:
        # The files' guard (stat keys and the links on their paths) before the stamp and again
        # after the build: equal means the build read the bytes the stamp names, so an engine is
        # never kept under a stamp of other bytes, even when a file changes and changes back.
        files = _inputs(b, arch)
        before = input_identity.guard(files)
        stamp = _stamp(b, arch)
        e = ENGINES.get(k)
        if e is not None and e.stamp == stamp:
            return e.sched
        ENGINES.pop(k, None)                  # the stale engine goes before its replacement
        why = bundle_problem(b.data_dir, want_verify=mode != "exact")
        if why is not None:
            raise Unavailable(why)
        t0 = time.monotonic()
        try:
            # python=True: under SASS_SCHED_RS=1 a Scheduler is the Rust shell unless asked for Python
            sched = Scheduler(arch, mode, b, grant=grant, diagnostic=diagnostic, python=True)
        except sass_rw.ClassifierChangedError:
            raise                             # only a restart cures it, so it is not "unavailable"
        except Exception as ex:
            raise Unavailable(f"the {arch} {mode} scheduler failed to load: {ex}") from ex
        if input_identity.guard(files) != before:
            # built from files that changed during the build, perhaps a mix of two installs
            raise Unavailable(f"the {arch} {mode} scheduler's bundle files changed while it was "
                              "built; load it again once the install is done")
        ENGINES[k] = _Engine(sched, stamp, time.monotonic() - t0)
        return sched


def prewarm(arch: str, mode: str, data_dir: str | None = None):
    """load(), then its prediction floors once (Scheduler.prewarm), without holding the build lock:
    a warm of one engine never blocks a hit or another build."""
    sched = load(arch, mode, data_dir)
    e = _entry(arch, mode, data_dir)
    if e is not None and e.sched is sched:
        with e.warm_lock:
            if not e.warm:
                sched.prewarm()
                e.warm = True
    return sched


def adopt(arch: str, mode: str, sched, data_dir: str | None = None, *, load_s: float = 0.0):
    """Hold ``sched``, already built, as the process's engine for (arch, mode) on the bundle at
    ``data_dir``, stamped under today's knobs and paths as ``load`` stamps a build, so ``resident``,
    ``load`` and ``engines`` answer with it. A test's stand-in engine goes in this way."""
    b = _bundle(data_dir)
    with _LOCK:
        ENGINES[key(arch, mode, b.data_dir)] = _Engine(sched, _stamp(b, arch), load_s)


def is_warm(arch: str, mode: str, data_dir: str | None = None) -> bool:
    """Built and prewarmed (a lock-free peek)."""
    rs_backend.enabled()                      # an invalid SASS_SCHED_RS raises here, as everywhere
    e = _entry(arch, mode, data_dir)
    return e is not None and e.warm


def engines() -> dict:
    """``{"<arch>/<mode>[+reference-free=X]": {"tables", "rw_synth", "load_s"}}`` of every engine
    this process built: whether its fast-load tables and rw_synth tier were a hit or built."""
    out = {}
    for k, e in list(ENGINES.items()):
        fl = getattr(e.sched, "fastload", None) or {}
        out["%s/%s" % k[:2] + "".join("+" + str(x) for x in k[3:])] = {
            "tables": fl.get("tables", "unknown"), "rw_synth": fl.get("rw_synth", "unknown"),
            "load_s": round(e.load_s, 2)}
    return out


def bundle_problem(data_dir: str | None = None, *, deep: bool = False,
                   want_verify: bool = True) -> str | None:
    """None when a Scheduler can be built on the bundle at ``data_dir``, else why not, in the words
    every entry point reports: a bad knob (stall_knobs.check), then a file the engine reads
    (ArtifactBundle.required_files) missing. ``deep`` also opens them (a directory is not a
    bundle), memoized on their stamps."""
    try:
        stall_knobs.check()                    # no bundle fixes a bad knob
    except stall_knobs.KnobError as e:
        return str(e)
    b = _bundle(data_dir)
    d = b.data_dir
    if not os.path.isdir(d):
        return f"sass_sched artifact bundle missing at {d} (set SASS_SCHED_DATA)"
    try:
        b.validate(want_yield=True, want_verify=want_verify)
        if deep:
            return _deep_problem(b)
    except FileNotFoundError as e:
        # validate already identifies the bundle and how to supply it.
        return str(e)
    except Exception as e:
        return f"sass_sched artifact bundle at {d} does not load: {e}"
    return None


def _stat4(p):
    try:
        st = os.stat(p)
    except OSError:
        return None
    return (st.st_size, st.st_mtime_ns, st.st_ino, st.st_ctime_ns)


def _deep_problem(b: ArtifactBundle) -> str | None:
    d = b.data_dir
    need = (b.tables, b.learned_rw, b.pipes, b.yield_tables)
    # verify floors: presence only (pred_floors is ~0.8 GB); a slices-only bundle keeps them in slim/
    floors = (b.floors_full, b.floors, b.floors_strict, b.ctx_floors, b.pred_floors)
    slim = os.path.join(d, "slim")
    try:
        sliced = sorted(os.listdir(slim))
    except OSError:
        sliced = []
    k = (d,) + tuple(artifact_io.physical_stamp(p) for p in need + floors) + tuple(
        (p, _stat4(p)) for p in [os.path.join(d, "SLIM.json")] + [os.path.join(slim, n) for n in sliced])
    if k in _PROBES:
        return _PROBES[k]
    why = None
    try:
        if not b.supported_arches():
            raise ValueError(f"{b.tables} carries no architecture")
        for p in need:
            if p.endswith(".pkl"):
                artifact_io.load_pickle(p)   # the whole pickle: a header check let a truncated one through
            elif p != b.tables:
                with artifact_io.open_artifact(p, "rb") as fh:
                    json.load(fh)
    except Exception as e:
        why = f"sass_sched artifact bundle at {d} does not load: {e}"
    _PROBES[k] = why
    return why
