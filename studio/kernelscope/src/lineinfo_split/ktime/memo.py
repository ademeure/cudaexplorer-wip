"""The shard-build memo: a finished host-side ktime build kept on disk by content.

``driver.build_instrumented`` is deterministic for its inputs, so a hit skips planning,
dump/edit/apply and the identity gate (4-10 s per press). A record is used only when its key,
material and every shard cubin's sha256 match and the code that made it is the code this process
runs (``code_identity``: every module it loaded, not a list). A record is plain data, never a
pickle: a JSON manifest ``<key>.json`` (schema, key, material, code and the build as
:mod:`.plaindata` writes it) and the raw bytes it points into, ``<key>.bin`` (the shard cubins).
Its decoder makes only the classes of an exact table and calls none of their code. Whether a record
may serve a later op is :func:`carried`. A malformed or
partial record is a miss, and a failed store never fails a run. ``KSCOPE_KTIME_MEMO=0`` disables it.
A store sweeps the directory back to its bound (``rsi_core.identity.sweep``, see ``KEEP_BYTES``).

The attempt memo below still pickles (a plan holds module references), so it runs in live mode
only, keeps its records in their own dir (``.ktime_attempt``, never under ``.ktime_memo``), and the
restricted unpickler stays for it and the pristine cache.
"""
from __future__ import annotations

import contextlib
import dataclasses
import datetime as _dt
import hashlib
import importlib
import io
import json
import os
import pickle
import sys
from contextvars import ContextVar
from typing import Any, Callable, Dict, List, Optional

from rsi_core import identity, plain_pickle
from rsi_core import io as _rio

from .. import code_identity
from ..nofollow import SymlinkRefused, open_nofollow, read_bytes_nofollow, write_beneath

# @3: shards record their per-warp layout and the entry timer's word; older records miss.
# @4: plain data (a JSON manifest and a raw blob) in place of a pickle.
MEMO_SCHEMA = "kernelscope/ktime-build-memo@4"
MEMO_DIRNAME = ".ktime_memo"
# A build record is these two files; the manifest is written last, so it is the commit.
RECORD_SUFFIX = ".json"
BLOB_SUFFIX = ".bin"
# The attempt memo's pickled parts (live mode only).
PART_SUFFIX = ".pkl"

# The engine modules a record's objects come from. A record may name the own classes of these and
# of every ktime module they reach (driver.records.ktime_closure), so a class split out into a new
# module stays admitted.
_ENGINE_MODULES = ("lineinfo_split.ktime.model", "lineinfo_split.ktime.warning_codes",
                   "lineinfo_split.ktime.plan",
                   "lineinfo_split.ktime.facts", "lineinfo_split.ktime.blockers",
                   "lineinfo_split.ktime.points", "lineinfo_split.ktime.driver",
                   "lineinfo_split.ktime.hang")
# Solver modules a record may name, only once the engine's own seam imported them: the
# unpickler never imports one, so a stray copy earlier on sys.path is never picked up.
_SOLVER_MODULES = ("sass_sched.cfg", "analyze_deps")


class MemoRefused(Exception):
    """A record that must not be used (bad key, bad bytes, foreign class)."""


def own_classes(mod) -> list:
    """The classes defined in ``mod`` itself (not the ones it imported)."""
    return [obj for obj in vars(mod).values()
            if isinstance(obj, type) and obj.__module__ == mod.__name__]


_CALLABLE_SOLVER_TYPES = {
    "analyze_deps": ("RegSet", "BankReads", "Units", "FrozenMetas"),
}


def allowed_classes() -> Dict[tuple, type]:
    """``(module, qualname) -> class`` for every global a record may name, built per load
    (solver modules join only after the seam imported them)."""
    from .driver.records import ktime_closure   # the engine, imported when a record is read
    from .model import WaivedWarning
    table = plain_pickle.class_table(callable_classes=(WaivedWarning,))
    for mod in ktime_closure([importlib.import_module(name) for name in _ENGINE_MODULES]):
        for cls in own_classes(mod):
            table[(mod.__name__, cls.__qualname__)] = cls
    for name in _SOLVER_MODULES:
        mod = sys.modules.get(name)
        if mod is None:
            continue  # a record that needs it is refused
        for cls in own_classes(mod):
            table[(name, cls.__qualname__)] = cls
        for cname in _CALLABLE_SOLVER_TYPES.get(name, ()):
            cls = getattr(mod, cname, None)
            if isinstance(cls, type):
                table.callable_classes.add(cls)
    return table


class RestrictedUnpickler(plain_pickle.Unpickler):
    """``rsi_core.plain_pickle``'s unpickler over :func:`allowed_classes`."""

    def __init__(self, file):
        super().__init__(file, allowed_classes())


def carried() -> bool:
    """Whether a record kept now may serve a later op: only in live mode (``keep_nothing`` false).
    An op that keeps nothing keeps no memo: its records are whole shard cubins."""
    from rsi_core import serve_mode
    return not serve_mode.keep_nothing()


def enabled() -> bool:
    """Whether the build memo runs: :func:`carried`, unless ``KSCOPE_KTIME_MEMO`` turns it off."""
    if not carried():
        return False
    return os.environ.get("KSCOPE_KTIME_MEMO", "1").strip().lower() not in (
        "0", "false", "no", "off")


# Each memo's directory, which holds nothing else, is swept back to its bound in disk blocks at most
# once an hour (rsi_core.identity.sweep, in a process of its own), the least recently used files
# first. A hit marks its files used (identity.mark_used, once their mark is over an hour old), and
# what was put or marked within the hour stays. In a serve the build and SASS trace memos sit in the
# kernel's own .products, and the attempt memo and the pristine cache, which are read back as
# pickles, beside the kernels in <workdir>/.serve-memos/<kernel>/ (product_cache.pickle_memo_dir).
# Both count toward a person's size limit (PERSONAL_RETENTION.md section 5), so the bounds hold a
# kernel near what the count caps before 11-05 let it keep. A build record holds every shard's whole
# cubin, 40-440 KB for a small kernel
# and about 20 MB for a megakernel (73 MB at 32 shards), so the build memo is bounded by
# KEEP_RECORDS records the size of the one just stored, at most KEEP_BYTES: 8-90 MB for a small
# kernel, and 24 megakernel records, as the 200-record cap within 512 MiB kept. In a directory
# several kernels share, one small store would shrink that bound for every record there, so the
# CLI's memo (:func:`cli_memo_dir`, every kernel a person builds) is held to KEEP_BYTES itself
# (``store(max_bytes=)``). SMALL_KEEP_BYTES, the attempt and
# SASS trace memos' bound, holds about 24 SASS trace records (one cubin and its facts, 1.2 MB for a
# kernel on the build box's live serve on 11-05). A 10K-row kernel's plan (tens of MB) can pass it, and then
# stays only while used within the hour, as a retry's is: a retry reads the plan and its shards
# before it stores anything that sweeps.
KEEP_RECORDS = 200
KEEP_BYTES = 512 << 20
SMALL_KEEP_BYTES = 32 << 20
SWEEP_EVERY_S = 3600.0


def memo_dir(workdir: str) -> str:
    from rsi_core import serve_mode
    if serve_mode.owned_memos():
        return serve_mode.session_memo_dir(MEMO_DIRNAME)
    return os.path.join(workdir, MEMO_DIRNAME)


def user_cache_root() -> str:
    """The person's own KernelScope cache, ``$XDG_CACHE_HOME/kernelscope`` (``~/.cache`` when
    unset): where the CLI keeps what outlives a run's work directory (this memo, the pristine
    cache)."""
    return os.path.join(
        os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"),
        "kernelscope")


def person_cache_dir(variable: str, dirname: str) -> Optional[str]:
    """``dirname`` where a cache that outlives a run's work directory lives (the CLI's build memo,
    the pristine cache), or None when ``variable`` turns it off (``0``, ``off``, ``false``, ``no``).
    A process whose memos are a serve owner's (``serve_mode.owned_memos``) keeps it in the
    session's directory. Else ``variable`` names where the directory goes, never the directory
    itself, because a sweep takes the whole tree it is given; unset, or an on-word (``1``, ``on``,
    ``true``, ``yes``), is the person's cache (:func:`user_cache_root`)."""
    from rsi_core import serve_mode
    private = serve_mode.session_memo_dir(dirname)    # raises once the owner's scope has ended
    if serve_mode.owned_memos():
        return private
    raw = (os.environ.get(variable) or "").strip()
    word = raw.lower()
    if word in ("0", "off", "false", "no"):
        return None
    if word in ("", "1", "on", "true", "yes"):
        return os.path.join(user_cache_root(), dirname)
    # the directory the file system names (a relative path from today's directory, a .. after a
    # symlink from the link's target), so the sweep's link guard (rsi_core.identity._linked, a
    # lexical check) reads the directory the sweep then walks
    return os.path.join(os.path.realpath(os.path.expanduser(raw)), dirname)


def cli_memo_dir() -> Optional[str]:
    """The CLI's build memo: one directory every CLI run shares, since each run's work directory
    is new, where ``KSCOPE_KTIME_CLI_MEMO`` puts it (:func:`person_cache_dir`); None when the memo
    is off."""
    return person_cache_dir("KSCOPE_KTIME_CLI_MEMO", MEMO_DIRNAME) if enabled() else None


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def json_ready(value: Any) -> Any:
    """The key's arguments as JSON (a Selection as its memo echo, which is its request echo
    unless the serve marked a span served, another object with a request echo as that echo,
    bytes by their sha256, so an argument holding bytes still has a key); anything else raises
    TypeError and the caller declines to memo."""
    if callable(getattr(value, "memo_echo", None)) \
            and not isinstance(value, (str, bytes, dict, list, tuple)):
        return value.memo_echo()
    if hasattr(value, "request") and callable(value.request) \
            and not isinstance(value, (str, bytes, dict, list, tuple)):
        return value.request()
    if isinstance(value, (bytes, bytearray)):
        return {"sha256": hashlib.sha256(value).hexdigest()}
    if isinstance(value, (list, tuple)):
        return [json_ready(v) for v in value]
    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"planning argument of type {type(value).__name__} is not JSON")


# THE BUILD'S KNOBS OUTSIDE ITS REQUEST: the one list of them and how the key covers each. The
# request's own fields (spill, log_k, dual_copy, ...) ride in the key's "planning", and so does a
# second run's ring_drain_pool_slots, which a caller puts there only when it sets one,
# so a first run keeps its key. The serve's preflight.probe_known is keyed the same way, only
# while it rules probe mode out (key_material).
# tests/test_ktime_build_memo.py holds the two env lists to the code: every os.environ read of a
# KTIME_* name under SCANNED is in BUILD_ENV or NOT_BUILD_ENV, or the test fails.
SCANNED = ("ktime", "regsite")
# Environment switches that change the built bytes: each set one is in the key as it is set.
BUILD_ENV = (
    "KTIME_ENTRY_TIMER",     # off: the A/B control that prices the entry timer
    "KTIME_DIRECT_ABLATE",   # direct capture's measurement-only variants
    "KTIME_SPILL",           # The spill's process default for a request that does not say
    "KTIME_RING_DRAIN",      # The drain's process default for a request that does not say
)
# KTIME_* names read under SCANNED that leave the built bytes alone, and why.
NOT_BUILD_ENV = {
    "KTIME_PLAN_JOBS": "how many register trials plan at once; the walk reads the same answers",
    "KTIME_PLAN_SPECULATE": "whether trials plan ahead in forks; the walk reads the same answers",
    "KTIME_BUILD_JOBS": "how many shards build at once",
    "KTIME_STAGE_BUDGET_S": ("a batch's time limit, and the least the whole build gets (THE BUILD "
                             "BUDGET); a build it cuts short refuses, or carries on past a noted "
                             "timeout (store's transient), and is not kept"),
    "KTIME_SESSION_LANE": "how the run reaches the GPU, after the build",
    "KTIME_GPU_PREBOOT": "the GPU's boot beside the build",
    "KTIME_DEBUG_DIR": "where the runner writes its debug files",
    "KTIME_MERGE_COLUMNS": "how the report merges the shards' columns, after the run",
}


def _module_switches() -> dict:
    """The module flags and fixed shapes a build reads, which tests set, and the late wait the
    graceful rebuild turns off, which must not be served the other build. Keys are
    ``module.NAME``; tests/test_ktime_build_memo.py fails a module-level True/False under
    SCANNED that is not here (planner.ET_TRIAL_REUSE only changes how a plan is found, and is
    keyed anyway). Other module constants a test sets (degrade.MAX_ROUNDS, dualcopy.TAIL_ROWS,
    regsite.sites.PRIOR_WRITES) are not keyed, so a test that sets one builds in a workdir (and
    so a memo) of its own."""
    from . import direct, direct_rows, direct_size, emit_loops, epilogue, pristine, regplan
    from .driver import exitkit, planner
    return {"exitkit.FINAL_STORE_BARRIER": exitkit.FINAL_STORE_BARRIER,
            "epilogue.GATHER_FRAGMENTS": epilogue.GATHER_FRAGMENTS,
            "epilogue.FAST_EXIT_4LANE": epilogue.FAST_EXIT_4LANE,
            "epilogue.FAST_EXIT_8LANE": epilogue.FAST_EXIT_8LANE,
            "epilogue.MOV64_STG256_TAIL": epilogue.MOV64_STG256_TAIL,
            "epilogue.EXIT_UP_RESTORE": epilogue.EXIT_UP_RESTORE,
            "epilogue.EXIT_P_RESTORE": epilogue.EXIT_P_RESTORE,
            "direct.HELD_PAIRS": direct.HELD_PAIRS, "direct.WIDE_HELD": direct.WIDE_HELD,
            "direct.LOG_WIDE": direct.LOG_WIDE, "direct.LATE_WAIT": direct.late_on(),
            "direct.DEFAULT_TOTAL_LOOPS": list(direct.DEFAULT_TOTAL_LOOPS),
            "direct_rows.RECORD_ORDER": list(direct_rows.RECORD_ORDER),
            "direct_size.DISCARD_SPREAD": direct_size.DISCARD_SPREAD,
            "emit_loops.RING_TAILS_FIRST": emit_loops.RING_TAILS_FIRST,
            "regplan.R_BY_RANGE": regplan.R_BY_RANGE,
            "planner.ET_TRIAL_REUSE": planner.ET_TRIAL_REUSE,
            "pristine.STORES_PRIVATE": pristine.STORES_PRIVATE}


def plan_checks(args_spec, arch: str, gpu_state, readback_bytes) -> dict:
    """What the after-plan check (``serve.ktime_refusals.readback_at_plan``) reads beside the
    plan: the outputs it counts beside the record, the arch and GPU state their layout takes, the
    budget, the worker's inline cliff (``check._inline_cliff``), past which a record rides its
    volume and is weighed alone, and the return forms the worker offers (``check.return_forms``:
    a head or bounded return counts fewer bytes inline). The check decides the build, not only
    whether it runs: a dual copy it refuses builds the single copy instead (builder.py), so
    all of it is key. The ceiling a dispatch past the budget is held to
    (``abi.readback_ceiling_bytes``) is key where it differs from the budget, so every other key
    stays as it was.

    Not an argument's seed (``seed_bytes``) or the chip that measured its sm_side map
    (``measured_on``): the check counts returns, packs and read-backs
    (``mcp_exec.spec_inline_bytes``), never what goes in, and the serve writes both into the
    arguments after a preview (``serve.run.inputs.apply_sm_side``), so keying them would split a
    run from its preview's plan, and builds by input data and by chip."""
    from .. import abi
    from . import check as _check
    unseeded = ([{k: v for k, v in a.items() if k not in ("seed_bytes", "measured_on")}
                 if isinstance(a, dict) else a for a in args_spec]
                if isinstance(args_spec, (list, tuple)) else args_spec)
    with abi.readback_budget(readback_bytes):
        budget, ceiling = abi.readback_total_bytes(), abi.readback_ceiling_bytes()
    return {"args_spec": unseeded, "arch": arch, "gpu_state": gpu_state,
            "readback_bytes": readback_bytes, "inline_cliff": _check._inline_cliff(),
            "return_forms": _check.return_forms(),
            **({"readback_ceiling_bytes": ceiling} if ceiling != budget else {})}


def keyed_latency(planning):
    """The planning arguments with ``latency`` as the key names it. A request that names no
    latency (None) builds what one naming LATENCY_DEFAULT builds, so both key as the default and
    share one record, except where direct capture resolves the two apart (direct.direct_latency:
    direct capture keeps the exposed wait for the default, in both loops modes); there None keeps
    a key of its own. Anything but a dict holding ``latency: None`` is returned as it is."""
    if not isinstance(planning, dict) or "latency" not in planning \
            or planning["latency"] is not None:
        return planning
    from .model import LATENCY_DEFAULT
    if planning.get("capture_mode") == "direct":
        from . import direct as direct_mod
        log = planning.get("loops") == "immediate"
        if (direct_mod.direct_latency(LATENCY_DEFAULT, None, log=log)
                != direct_mod.direct_latency(LATENCY_DEFAULT, LATENCY_DEFAULT, log=log)):
            return planning
    return dict(planning, latency=LATENCY_DEFAULT)


def key_material(cubin: bytes, function: str, planning: dict,
                 checks: Optional[dict] = None) -> Optional[dict]:
    """Everything the build depends on as one JSON object; None when any part cannot be named.
    ``checks``: the after-plan check's inputs (:func:`plan_checks`), None for a build that runs
    no after-plan check (the CLI's ``--build-only``, or a run without arguments): a build the
    check did not see is not the build it would have refused or turned to the single copy."""
    if not enabled():
        return None
    # toolchain_identity answers None itself whenever it cannot name the tool chain. The record
    # names the code a build runs (code_identity), not the key: a process that cannot say which
    # code it runs keeps no memo, asked at every key since the code may change during a run.
    workflow_key = toolchain_identity()
    if not workflow_key or not code_identity.known():
        return None
    if checks is not None and checks.get("return_forms") is None:
        return None     # the worker's return forms are unknown (a failed probe): fail closed
    try:
        args, checked = keyed_latency(json_ready(planning)), json_ready(checks)
    except Exception:  # noqa: BLE001 - fail closed
        return None
    from .. import abi
    from . import preflight as preflight_mod
    from . import pristine as pristine_mod
    material = {
        "schema": MEMO_SCHEMA,
        "cubin_sha256": _sha(cubin),
        "function": str(function),
        "planning": args,
        "checks": checked,
        # A build that waived a pristine pair is not the build that refused it.
        "pristine_armed": pristine_mod.armed_for(cubin),
        "workflow_identity": workflow_key,
        # The knobs outside the request (BUILD_ENV, _module_switches).
        "env": {"readback_total_bytes": abi.readback_total_bytes(),
                # a clock buffer's room is its share of the ceiling, which plan_checks keys
                # where it is given; a build with no checks (the CLI's --build-only) keys it here
                **({"readback_ceiling_bytes": abi.readback_ceiling_bytes()}
                   if checks is None and abi.readback_ceiling_bytes() != abi.readback_total_bytes()
                   else {}),
                **{n: os.environ[n] for n in BUILD_ENV if n in os.environ},
                **_module_switches(),
                # The toolkit whose nvdisasm decodes the rows.
                "CUDA_BIN": os.environ.get("CUDA_BIN"),
                "NVDISASM": os.environ.get("NVDISASM")},
        # And the decoder itself: a binary replaced in place is another decoder.
        "decoder": toolchain_decoder(),
    }
    if preflight_mod.is_probe_ruled_out():
        # a kept build holds a scheduler refusal's words (plan_summary.schedule.refusal),
        # which leave out the probe advice while preflight.probe_known rules probe mode out. That
        # is keyed only then, so every other key stays as it was. Its other value, a source that
        # keeps __sass__ blocks, leaves those words as they are, so it is not keyed. The probe
        # capability shapes them too and is not keyed.
        material["probe_ruled_out"] = True
    return material


# The open ktime run's tool chain as it started (run_toolchain): [its key, its decoder, whether a
# store saw it move] (toolchain_moved). None outside a run, where every memo key reads both afresh.
_RUN_TOOLCHAIN: "ContextVar[Optional[list]]" = ContextVar("ktime_run_toolchain", default=None)


def _toolchain_identity_now() -> Optional[str]:
    try:
        from kerneltools import workflow_pool
    except ImportError:                       # no KernelBox: no key, so no cache (fail closed)
        return None
    return workflow_pool.identity_key() or None


def toolchain_identity() -> Optional[str]:
    """The tool chain's content key (``workflow_pool.identity_key``), or None: the open run's
    (run_toolchain), else read now. The pristine cache keys on it too."""
    held = _RUN_TOOLCHAIN.get()
    return held[0] if held is not None else _toolchain_identity_now()


def toolchain_decoder() -> Optional[str]:
    """The decoder every memo key names (decoder_identity): the open run's, else read now."""
    held = _RUN_TOOLCHAIN.get()
    return held[1] if held is not None else decoder_identity()


def toolchain_moved() -> bool:
    """Whether the open run's tool chain has moved since it started. Each memo store that passes its
    other refusals (a cut plan, a noted transient failure, an unjudged audit) asks, and keeps
    nothing once it moved: the run's work ran on the live tool chain, so a record under the run's
    key would serve that work to a later run on the run's own tool chain (after a rollback). Once
    seen, a move holds for the rest of the run, even if the tool chain moves back, because work
    already done on the other one may be in what a later store keeps. A move seen only in a forked
    child stays there, and one that comes and goes between two stores that ask is not seen (as
    between a key and its store before run_toolchain). An ask that fails counts as a move, so a
    store never raises from it. Outside a run, False: each key there is read afresh. While
    identity_key's own 60 s memo holds, asking costs only its stat walk."""
    held = _RUN_TOOLCHAIN.get()
    if held is None or held[0] is None:
        return False
    if not held[2]:
        try:
            moved = _toolchain_identity_now() != held[0] or decoder_identity() != held[1]
        except Exception:  # noqa: BLE001 - e.g. nvdisasm half rewritten: keep nothing, never raise
            moved = True
        if moved:
            held[2] = True                 # never unset: every ask after a seen move answers True
    return held[2]


@contextlib.contextmanager
def run_toolchain():
    """One ktime run (cli_capture.cmd_ktime, serve/ktime_ops._op_ktime_deferred): the tool chain
    is taken here, once, and every key of the build and attempt memos and of each pristine cache
    part keys on that value, so those keys never mix two tool chains and identity_key's stat walk
    runs once per run for them, not four times per plan. Each store of those memos that passes its
    other refusals asks again (toolchain_moved) and keeps nothing once it moved. Other caches
    (rsi_core's nvdisasm decode store, kerneltools' per-batch scan, serve/ktime_marks' function
    facts) still read their own. The next run takes its own; outside a run each key reads it
    afresh, and a run opened inside a run keeps the outer one's. A thread the run starts in a copy
    of its context, or a forked child, sees it too. With no key nothing is keyed, so the decoder is
    not asked; a read that fails here is no key, never a failed run."""
    if _RUN_TOOLCHAIN.get() is not None:
        yield
        return
    try:
        key = _toolchain_identity_now()
        decoder = decoder_identity() if key else None
    except Exception:  # noqa: BLE001 - a read that fails names no tool chain, so nothing is keyed
        key = decoder = None
    token = _RUN_TOOLCHAIN.set([key, decoder, False])
    try:
        yield
    finally:
        _RUN_TOOLCHAIN.reset(token)


def decoder_identity() -> Optional[str]:
    """The identity tag of the nvdisasm rows come from (rsi_core.nvdisasm: its bytes and banner,
    re-hashed when its stat moves, ctime included, so an in-place rewrite is another
    decoder), or None when none resolves (its later appearance is a new key)."""
    from rsi_core import nvdisasm as nvd
    try:
        return nvd.identity().tag
    except nvd.Unavailable:
        return None


def key_of(material: dict) -> str:
    return _sha(json.dumps(material, sort_keys=True, separators=(",", ":")).encode())


@dataclasses.dataclass
class Loaded:
    key: str
    build: Any
    built_at: str
    path: str


def _shard_list(build) -> List[Any]:
    shards = list(getattr(build, "shards", None) or [])
    dur = getattr(build, "duration_shard", None)
    if dur is not None:
        shards.append(dur)
    return shards


def _unlink(path: str) -> None:
    try:
        os.unlink(path)
    except OSError:
        pass


def _record_paths(memo_root: str, key: str) -> tuple:
    return (os.path.join(memo_root, key + RECORD_SUFFIX),
            os.path.join(memo_root, key + BLOB_SUFFIX))


def _drop_record(memo_root: str, key: str) -> None:
    for path in _record_paths(memo_root, key):
        _unlink(path)  # a link, not its target


def write_record(memo_root: str, key: str, head: dict, value: Any, classes) -> int:
    """Keep ``value`` under ``key`` as plain data: ``head`` (schema, key, material, ...) and the
    value's tree in ``<key>.json``, every bytes value it holds in ``<key>.bin``. The blob goes
    first and the manifest last, so a reader finds a whole record or none -> the record's bytes.
    Raises TypeError when the value is not plain data (the caller keeps no record)."""
    from . import plaindata
    tree, blob = plaindata.encode(value, classes)
    doc = dict(head, blob_bytes=len(blob), value=tree)
    text = json.dumps(doc, separators=(",", ":"), allow_nan=False).encode()
    if len(text) > MANIFEST_MAX_BYTES or len(blob) > ATTEMPT_RECORD_MAX_BYTES:
        raise TypeError("the record is past the size a reader accepts")
    os.makedirs(memo_root, exist_ok=True)
    # each file whole by one rename (rsi_core.io refuses a link planted at its temp name); a
    # derived cache, so 0644 and no fsync
    _rio.atomic_write_bytes(os.path.join(memo_root, key + BLOB_SUFFIX), blob, mode=0o644,
                            fsync=False)
    _rio.atomic_write_bytes(os.path.join(memo_root, key + RECORD_SUFFIX), text, mode=0o644,
                            fsync=False)
    return len(text) + len(blob)


def read_record(memo_root: str, key: str, schema: str, material: dict, classes,
                what: str = "ktime memo") -> Optional[dict]:
    """The record :func:`write_record` kept under ``key``, as ``{**head, "value": ...}``, or None.
    No record is a miss; a record that is partial, malformed, of another schema, key or material,
    or reached through a link is a miss too, and is removed."""
    from . import plaindata
    path, blob_path = _record_paths(memo_root, key)
    try:
        text = _read_record(path, MANIFEST_MAX_BYTES)
    except (SymlinkRefused, MemoRefused) as exc:
        return refused(memo_root, key, path, exc, what)
    except OSError:
        return None  # no record (or one this read could not open): a miss that keeps it
    try:
        try:
            blob = _read_record(blob_path)
        except FileNotFoundError as exc:
            raise MemoRefused("the manifest's blob is missing") from exc
        except (SymlinkRefused, MemoRefused):
            raise
        except OSError:
            return None
        doc = plaindata.decode(text, classes, blob)
        if not isinstance(doc, dict) or doc.get("schema") != schema:
            raise MemoRefused("not a memo record of this schema")
        if doc.get("key") != key or doc.get("material") != material:
            raise MemoRefused("key or material mismatch")
        if doc.get("blob_bytes") != len(blob):
            raise MemoRefused("the blob is not the one the manifest names")
    except Exception as exc:  # noqa: BLE001 - another op's record is untrusted: any error is a miss
        return refused(memo_root, key, path, exc, what)
    identity.mark_used(path)
    identity.mark_used(blob_path)
    return doc


def refused(memo_root: str, key: str, path: str, exc: BaseException, what: str) -> None:
    """Remove the record under ``key`` that failed ``exc``'s check -> None (a miss)."""
    if os.environ.get("KSCOPE_KTIME_MEMO_DEBUG"):
        print(f"[{what}] refused {path}: {exc}", file=sys.stderr)
    _drop_record(memo_root, key)
    return None


def load(memo_root: str, material: Optional[dict], workdir: str) -> Optional[Loaded]:
    """The memoized build for ``material`` with its shard cubins written under ``workdir``, or
    None. Every refusal is a miss, and a record failing a check is removed."""
    if material is None:
        return None
    key = key_of(material)
    # The facts name solver classes: import them through the engine's seam first, so the table
    # holds the checkout's copies (a record that needs one the seam cannot import is refused).
    from . import plan as _plan
    try:
        _plan.stall_modules("cfg", "analyze_deps")
    except Exception:  # noqa: BLE001 - no solver checkout
        pass
    try:
        classes = allowed_classes()
    except Exception:  # noqa: BLE001 - an engine that does not import has no memo
        return None
    rec = read_record(memo_root, key, MEMO_SCHEMA, material, classes)
    if rec is None:
        return None
    if not code_identity.holds(memo_root, rec.get("code")):
        return None  # other code made it: a miss, and the record stays for that code
    path = _record_paths(memo_root, key)[0]
    try:
        build, shards = _checked_build(rec)
    except Exception as exc:  # noqa: BLE001 - another op's record is untrusted: any error is a miss
        return refused(memo_root, key, path, exc, "ktime memo")
    # The cubins go where a plain build puts them (builder.py: shard{k}/applied.cubin, the
    # duration variant's k too), so a hit reads the same layout. A build the single-copy fallback
    # or a late-wait rebuild made keeps its cubins one folder down; nothing reads that path.
    measured = []
    duration = None
    for sh in shards:
        sdir = os.path.join(workdir, f"shard{sh.shard}")
        os.makedirs(sdir, exist_ok=True)
        out = os.path.join(sdir, "applied.cubin")
        fd = open_nofollow(out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
        with os.fdopen(fd, "wb") as f:
            f.write(sh.cubin)
        placed = dataclasses.replace(sh, cubin_path=out)
        if sh.duration:
            duration = placed
        else:
            measured.append(placed)
    build = dataclasses.replace(build, shards=measured, duration_shard=duration)
    fd = open_nofollow(os.path.join(workdir, "MEMO_HIT"),
                       os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
    with os.fdopen(fd, "w") as f:
        f.write(key + "\n")
    return Loaded(key=key, build=build, built_at=str(rec.get("built_at") or ""), path=path)


def _row_ledger_ok(entry) -> bool:
    """A shard's row ledger as ``gates.row_ledger`` makes it (``{"led", "notes"}``), or None."""
    if entry is None:
        return True
    if not isinstance(entry, dict) or not isinstance(entry.get("notes"), list):
        return False
    led = entry.get("led")
    return led is None or (isinstance(led, dict) and isinstance(led.get("new_pcs"), list)
                           and isinstance(led.get("pc_map"), (dict, type(None))))


def _checked_build(rec: dict) -> tuple:
    """``(build, shards)`` of a decoded record, or MemoRefused: the build and its shards are the
    driver's own classes, each shard names a plain index, its cubin's sha256 matches the manifest
    and its row ledger has the gate's shape, so placing the cubins and reading the build afterwards
    meet only the shapes a fresh build has."""
    from .driver import KtimeBuild, ShardArtifact
    value = rec.get("value")
    if not isinstance(value, dict) or type(value.get("build")) is not KtimeBuild:
        raise MemoRefused("the record holds no ktime build")
    build = value["build"]
    if type(build.shards) is not list or not (
            build.duration_shard is None or type(build.duration_shard) is ShardArtifact):
        raise MemoRefused("the build's shards are not a list of shard builds")
    shards = _shard_list(build)
    want = rec.get("shards")
    if not isinstance(want, list) or len(want) != len(shards):
        raise MemoRefused("shard count mismatch")
    for i, (sh, w) in enumerate(zip(shards, want)):
        if type(sh) is not ShardArtifact or type(sh.shard) is not int or sh.shard < 0 \
                or type(sh.duration) is not bool or sh.duration != (sh is build.duration_shard):
            raise MemoRefused(f"shard entry {i} is not a shard build")
        if not isinstance(w, dict) or w.get("shard") != sh.shard \
                or w.get("duration") != sh.duration \
                or type(sh.cubin) is not bytes or _sha(sh.cubin) != w.get("sha256"):
            raise MemoRefused(f"shard {sh.shard}: cubin bytes do not match the record")
        if not _row_ledger_ok(sh.row_ledger):
            raise MemoRefused(f"shard {sh.shard}: its row ledger does not have the gate's shape")
    if len({sh.shard for sh in shards}) != len(shards):
        # each goes to shard{k}/applied.cubin: a repeated index would overwrite another's file
        raise MemoRefused("two shards name one index")
    return build, shards


@contextlib.contextmanager
def building(material: Optional[dict]):
    """The block the build ``material`` keys runs in -> the list :func:`store` takes as
    ``transient``: what ``operation_budget.noting_transient`` notes in it. The key reads the
    worker's return forms (``check.return_forms``) before the build and the after-plan check reads
    them again during it, so a worker or boundary that changed in between (a move, a reinstall, an
    answer a concurrent forget discarded) counts with other forms: a read in the
    block that is offered other forms than the key's is noted too (``mcp_exec.expecting_forms``),
    so the build is not kept even when the worker offers the key's forms again by the store.
    Storing reads no capability itself."""
    from .. import mcp_exec, operation_budget
    checks = (material or {}).get("checks")
    with operation_budget.noting_transient() as noted, \
            mcp_exec.expecting_forms(checks.get("return_forms") if checks else None):
        yield noted


def store(memo_root: str, material: Optional[dict], build, max_bytes: Optional[int] = None, *,
          transient: list) -> Optional[str]:
    """Keep ``build`` under its key -> the key, or None. Not a build whose plan a deadline or the
    budget cut short (:func:`plan_cut_short`), nor one made past a failure that says nothing about
    the kernel (``transient``: what :func:`building` noted while it was built; a crashed or
    killed tool or worker, a tool that timed out, an audit that could not run), which
    it carried on past by building the single copy, the late wait off, a modelled duration
    control or another plan. The key names no deadline and no worker's health, so a later request
    with more time or a healthy worker would be served the cut plan or that build. ``transient``
    has no default, so no caller keeps a build without having noted around it, and a build whose
    after-plan check was offered other return forms than its key names is noted there too. Nor
    once the run's tool chain moved (toolchain_moved). ``max_bytes`` fixes the directory's bound
    (a directory several kernels share); by default it is KEEP_RECORDS records the size of this
    one, at most KEEP_BYTES. Advisory: failures are swallowed. Nor a forced build (:func:`forced`)."""
    if (material is None or plan_cut_short(build) or transient is None or transient
            or toolchain_moved() or forced(build)):
        return None
    key = key_of(material)
    try:
        code = code_identity.record(memo_root)
        if code is None:
            return None
        shards = [{"shard": sh.shard, "duration": bool(getattr(sh, "duration", False)),
                   "sha256": _sha(sh.cubin)} for sh in _shard_list(build)]
        head = {"schema": MEMO_SCHEMA, "key": key, "material": material, "code": code,
                "built_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
                "shards": shards}
        size = write_record(memo_root, key, head, {"build": build}, allowed_classes())
        bound = min(KEEP_BYTES, KEEP_RECORDS * size) if max_bytes is None else max_bytes
        identity.sweep(memo_root, max_bytes=bound, every_s=SWEEP_EVERY_S)
        return key
    except Exception as exc:  # noqa: BLE001 - a cache
        if os.environ.get("KSCOPE_KTIME_MEMO_DEBUG"):
            print(f"[ktime memo] not stored: {type(exc).__name__}: {exc}", file=sys.stderr)
        return None


def forced(build) -> bool:
    """Whether ``build`` ships a pair the scheduler of record could not prove (schedule
    "force"). Such a build is never kept, so no later request, forced or not, is served it."""
    ps = (getattr(build, "plan_summary", None) or {}).get("schedule") or {}
    return bool(ps.get("forced_pairs"))


def search_cut_short(search: Optional[dict]) -> bool:
    """Whether a plan's candidate search (``budget["search"]``) was cut by the deadline or shaped
    by the budget left: not the plan a longer request would make."""
    search = search or {}
    return search.get("complete", True) is not True or bool(search.get("budget_shaped"))


def plan_cut_short(build) -> bool:
    """Whether the plan ``build`` was made from was cut short (:func:`search_cut_short`)."""
    work = (getattr(build, "plan_summary", None) or {}).get("work") or {}
    return search_cut_short(work.get("candidate_search"))


# The attempt memo: a stopped attempt's finished parts. A 10K-row kernel spent 442 s planning
# and minutes per shard, and a retry after the deadline redid it all. Inside an attempt scope
# (:func:`attempt`, opened by the serve) the plan and each shard build are kept as they
# finish and reused by a retry:
#
# * the plan, keyed by the build memo's material plus the points a refused round left
#   untimed and the waits it left without their held producer stamp; kept only when its
#   candidate search completed and no budget shaped it.
# * a shard build, keyed by the same material plus the shard index, duration flag, and the
#   bytes and flags of every file its steps read; it holds the applied cubin, apply-project's
#   output and the dump manifest and row ledger the later steps read.
#
# Same rules as the build memo, but its records are pickles read by the restricted unpickler, so
# it is off in every op that keeps nothing. Records live in their own ``.ktime_attempt/``, never
# inside the build memo, so whatever keeps ``.ktime_memo`` from op to op keeps no pickle with it:
# outside a serve beside the build memo, and in a serve beside the kernels rather than in the
# kernel's own directory, which the kernel's tools may write (:func:`attempt_dir`). A plan record's
# regflow / sass_sched modules are resolved by name from what the seam imported, never imported here.

PLAN_SCHEMA = "kernelscope/ktime-plan-memo@1"
SHARD_SCHEMA = "kernelscope/ktime-shard-memo@1"
ATTEMPT_DIRNAME = ".ktime_attempt"
_ATTEMPT: "ContextVar[Optional[dict]]" = ContextVar("ktime_attempt_memo",
                                                    default=None)
# Module prefixes a plan record may point at (resolved from sys.modules only).
_PLAN_MODULE_PREFIXES = ("regflow.", "sass_sched.")


def attempt_dir(memo_root: str) -> str:
    """The attempt memo's dir: in a serve, the one ``product_cache.pickle_memo_dir`` names, outside
    the kernel's own directory; elsewhere the sibling of the build memo at ``memo_root``. Raises as
    pickle_memo_dir does."""
    from ..product_cache import pickle_memo_dir
    return pickle_memo_dir(ATTEMPT_DIRNAME) or os.path.join(
        os.path.dirname(os.path.abspath(memo_root)), ATTEMPT_DIRNAME)


@contextlib.contextmanager
def attempt(memo_root: str, material: Optional[dict], function: str):
    """Within: the plan and each shard build of ``material`` are reused from and kept in the
    attempt memo (None material: a no-op). -> the scope's record, reported however the build
    ends: ``reused`` and ``kept``, each {"plan": bool, "shards": [k, ...]}."""
    parts: Dict[str, Any] = {"reused": {"plan": False, "shards": []},
                             "kept": {"plan": False, "shards": []},
                             # the record files kept or reused (forget_attempt drops them)
                             "_records": []}
    from rsi_core import serve_mode
    # Its parts are pickles (a plan holds module references), and nothing pickled may cross the
    # ops of a session that keeps nothing, so it runs in live mode only.
    if material is None or serve_mode.keep_nothing():
        yield parts
        return
    from ..product_cache import MemoDirRefused
    try:
        root = attempt_dir(memo_root)
    except MemoDirRefused as exc:
        # the serve's memo directory cannot be made: this attempt keeps and reuses nothing, as an op that
        # keeps nothing does, rather than fail the ktime
        if os.environ.get("KSCOPE_KTIME_MEMO_DEBUG"):
            print(f"[ktime memo] attempt memo off: {exc}", file=sys.stderr)
        root = None
    if root is None:
        yield parts
        return
    token = _ATTEMPT.set({"root": root,
                          "material": material, "function": str(function),
                          "parts": parts, "files": {}})
    try:
        yield parts
    finally:
        _ATTEMPT.reset(token)


def _plan_seam() -> None:
    """Import the solver modules a plan names through the engine's seams."""
    from . import plan as _plan
    try:
        _plan.stall_modules("cfg", "analyze_deps")
    except Exception:  # noqa: BLE001 - refused below
        pass
    try:
        from ..inline_sass import regflow_edge as _rfe
        _rfe.stall_mods()
    except Exception:  # noqa: BLE001 - refused below
        pass


def _plan_modules() -> List[Any]:
    return [m for name, m in list(sys.modules.items())
            if m is not None and (name in _SOLVER_MODULES
                                  or name.startswith(_PLAN_MODULE_PREFIXES))]


class _PartPickler(pickle.Pickler):
    """Writes a module object (a liveness object holds two) as its name."""

    def persistent_id(self, obj):  # noqa: D401 - pickle API
        if isinstance(obj, type(sys)):
            return ("module", obj.__name__)
        return None


class _ModuleRef:
    """A module a plan record names, by name only while it loads (a record reaching the live
    module could rewrite its globals before its checks ran); bound after they pass."""

    def __init__(self, name: str):
        self.name = name


class _PartUnpickler(RestrictedUnpickler):
    """:class:`RestrictedUnpickler` plus every ktime module's classes, SimpleNamespace, and the
    seam-imported regflow / sass_sched classes (their modules by name only)."""

    def __init__(self, file):
        super().__init__(file)
        import types as _types
        self.table[("types", "SimpleNamespace")] = _types.SimpleNamespace
        self.refs = 0
        from .. import ktime as _pkg
        import pkgutil
        for m in pkgutil.iter_modules(_pkg.__path__):
            mod = sys.modules.get(f"{_pkg.__name__}.{m.name}")
            if mod is not None:
                for cls in own_classes(mod):
                    self.table[(mod.__name__, cls.__qualname__)] = cls
        self._modules = {}
        for mod in _plan_modules():
            self._modules[mod.__name__] = mod
            for cls in own_classes(mod):
                self.table[(mod.__name__, cls.__qualname__)] = cls

    def persistent_load(self, pid):  # noqa: D401 - pickle API
        if (isinstance(pid, tuple) and len(pid) == 2 and pid[0] == "module"
                and pid[1] in self._modules):
            self.refs += 1
            return _ModuleRef(pid[1])
        raise pickle.UnpicklingError(f"memo record names module {pid!r}, "
                                     "which the memo does not admit")


def _bind_modules(rec: dict, refs: int) -> None:
    """Bind live modules to a checked plan record's _ModuleRefs; they may sit only on its
    liveness object, and a reference anywhere else refuses the record."""
    lv = (getattr(rec.get("plan"), "budget", None) or {}).get("lv") \
        if isinstance(rec, dict) else None
    bound = 0
    for name, value in list(vars(lv).items()) if hasattr(lv, "__dict__") else []:
        if isinstance(value, _ModuleRef):
            mod = sys.modules.get(value.name)
            if mod is None or not (value.name in _SOLVER_MODULES
                                   or value.name.startswith(_PLAN_MODULE_PREFIXES)):
                raise MemoRefused(f"module {value.name} is not loaded")
            setattr(lv, name, mod)
            bound += 1
    if bound != refs:
        raise MemoRefused(f"{refs - bound} module reference(s) outside the "
                          "liveness object")


def _part_path(root: str, material: dict) -> str:
    return os.path.join(root, key_of(material) + PART_SUFFIX)


# The biggest attempt record read (a 10K-row kernel's plan is tens of MB), and the biggest build
# record blob (a 32-shard megakernel's cubins are about 73 MB).
ATTEMPT_RECORD_MAX_BYTES = 1 << 30
# The biggest build record manifest read: its JSON becomes objects, so it is held well below the
# blob's cap (a 3,688-row build's is 1 MB).
MANIFEST_MAX_BYTES = 128 << 20


def _read_record(path: str, cap: int = ATTEMPT_RECORD_MAX_BYTES) -> bytes:
    """A record's bytes: never through a symlink, never a FIFO or device, never past ``cap``;
    anything else raises MemoRefused."""
    import stat as _stat
    fd = open_nofollow(path, os.O_RDONLY | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as f:
        st = os.fstat(f.fileno())
        if not _stat.S_ISREG(st.st_mode):
            raise MemoRefused("not a regular file")
        if st.st_size > cap:
            raise MemoRefused(f"{st.st_size} bytes, over the record cap")
        # read(n) allocates n bytes up front, so ask for the size the file has (one byte more
        # tells a file that grew since), never the cap
        data = f.read(st.st_size + 1)
        if len(data) > min(cap, st.st_size):
            raise MemoRefused("the file grew past the record cap while read")
        return data


def _load_part(root: str, material: dict, schema: str) -> Optional[dict]:
    """The record kept for ``material``, or None (a refusal is a miss and removes it)."""
    path = _part_path(root, material)
    try:
        raw = _read_record(path)
    except (SymlinkRefused, MemoRefused) as exc:
        if os.environ.get("KSCOPE_KTIME_MEMO_DEBUG"):
            print(f"[ktime memo] refused {path}: {exc}", file=sys.stderr)
        _unlink(path)
        return None
    except OSError:
        return None
    try:
        _plan_seam()
        up = _PartUnpickler(io.BytesIO(raw))
        rec = up.load()
        if not isinstance(rec, dict) or rec.get("schema") != schema:
            raise MemoRefused("not an attempt memo record")
        if rec.get("key") != key_of(material) or rec.get("material") != material:
            raise MemoRefused("key or material mismatch")
        if not code_identity.holds(root, rec.get("code")):
            return None  # other code made it: a miss, and the record stays for that code
        for name, (sha, data) in (rec.get("blobs") or {}).items():
            if not isinstance(data, bytes) or _sha(data) != sha:
                raise MemoRefused(f"{name}: bytes do not match the record")
            if name != "applied.cubin" and _dump_rel(name) is None:
                raise MemoRefused(f"{name!r} is not a dump workspace path")
        _bind_modules(rec, up.refs)
    except (MemoRefused, pickle.UnpicklingError, AttributeError, EOFError,
            TypeError, ValueError, ImportError, IndexError, RuntimeError,
            KeyError) as exc:
        if os.environ.get("KSCOPE_KTIME_MEMO_DEBUG"):
            print(f"[ktime memo] refused {path}: {exc}", file=sys.stderr)
        _unlink(path)
        return None
    identity.mark_used(path)
    scope = _ATTEMPT.get()
    if scope is not None:
        scope["parts"]["_records"].append(path)
    return rec


def _store_part(root: str, material: dict, schema: str, value: dict,
                blobs: Optional[Dict[str, bytes]] = None) -> Optional[str]:
    """Keep ``value`` and ``blobs`` (each with its sha256) for ``material`` -> key or None (also
    once the run's tool chain moved: toolchain_moved)."""
    if toolchain_moved():
        return None
    key = key_of(material)
    try:
        code = code_identity.record(root)
        if code is None:
            return None
        rec = dict(value, schema=schema, key=key, material=material, code=code,
                   built_at=_dt.datetime.now(_dt.timezone.utc).isoformat(
                       timespec="seconds"),
                   blobs={n: (_sha(b), b) for n, b in (blobs or {}).items()})
        bio = io.BytesIO()
        _PartPickler(bio, protocol=pickle.HIGHEST_PROTOCOL).dump(rec)
        os.makedirs(root, exist_ok=True)
        _rio.atomic_write_bytes(os.path.join(root, key + PART_SUFFIX), bio.getvalue(),
                                mode=0o644, fsync=False)
        scope = _ATTEMPT.get()
        if scope is not None:
            scope["parts"]["_records"].append(os.path.join(root, key + PART_SUFFIX))
        identity.sweep(root, max_bytes=SMALL_KEEP_BYTES, every_s=SWEEP_EVERY_S)
        return key
    except Exception as exc:  # noqa: BLE001 - a cache
        if os.environ.get("KSCOPE_KTIME_MEMO_DEBUG"):
            print(f"[ktime memo] part not stored: {type(exc).__name__}: {exc}",
                  file=sys.stderr)
        return None


def forget_attempt(parts) -> int:
    """Drop the attempt records ``parts`` kept or reused -> how many. Called once the whole
    build is in the build memo, where a retry hits."""
    gone = 0
    for path in set((parts or {}).get("_records") or ()):
        if os.path.lexists(path):
            _unlink(path)
            gone += not os.path.lexists(path)
    return gone


def attempt_active() -> bool:
    """Is an attempt scope open (so each shard build is kept as it ends)?"""
    return _ATTEMPT.get() is not None


def attempt_plan(not_timed, make: Callable[[], Any], *,
                 cubin: Optional[bytes] = None, stamp_dropped=None):
    """The plan ``make()`` would return, from an earlier attempt of the same request, else
    ``make()``'s, kept when its search completed. ``cubin`` is in the key (a dual build plans
    more than one), and so are the points a refused round left untimed (``not_timed``) and the
    waits it left without their held producer stamp (``stamp_dropped``): a plan that
    still held a dropped stamp would refuse the same way again."""
    scope = _ATTEMPT.get()
    if scope is None:
        return make()
    from . import direct
    try:
        material = {"schema": PLAN_SCHEMA, "build": scope["material"],
                    "cubin_sha256": None if cubin is None else _sha(cubin),
                    # The plan places each late wait; the graceful rebuild turns it off.
                    "direct_late_wait": direct.late_on(),
                    "not_timed": json_ready(dict(not_timed or {}))}
        if stamp_dropped:
            # only when a round dropped one, so every other plan keeps the key it had
            material["stamp_dropped"] = json_ready(dict(stamp_dropped))
    except TypeError:
        return make()
    rec = _load_part(scope["root"], material, PLAN_SCHEMA)
    if rec is not None and rec.get("plan") is not None:
        scope["parts"]["reused"]["plan"] = True
        return rec["plan"]
    from .. import operation_budget as _budget
    with _budget.noting_transient() as noted:
        plan = make()
    # A search the deadline cut or the budget shaped is not what a longer retry would make, nor
    # one made past a failure that says nothing about the kernel (a replan after a tool failed).
    if not noted and not search_cut_short((getattr(plan, "budget", None) or {}).get("search")) \
            and _store_part(
            scope["root"], material, PLAN_SCHEMA, {"plan": plan}) is not None:
        scope["parts"]["kept"]["plan"] = True
    return plan


def _shard_material(scope: dict, job: dict) -> Optional[dict]:
    """Everything one shard build depends on, or None (no memo for it)."""
    sdir = str(job.get("sdir") or "")
    if not sdir:
        return None
    files = scope["files"]
    steps = []
    for what, args in job.get("steps") or ():
        words = []
        for a in args:
            a = str(a)
            inside = a == sdir or a.startswith(sdir + os.sep)
            if os.path.isfile(a):
                if a not in files:
                    files[a] = _sha(read_bytes_nofollow(a))
                words.append({"file_sha256": files[a],
                              "in_shard": a[len(sdir):] if inside else None})
            elif inside:
                words.append("<shard>" + a[len(sdir):])
            elif os.path.isabs(a):
                return None  # an input this key cannot name
            else:
                words.append(a)
        steps.append([str(what), words])
    return {"schema": SHARD_SCHEMA, "build": scope["material"],
            "shard": job.get("shard"), "duration": bool(job.get("duration")),
            "steps": steps}


def _dump_rel(name: str) -> Optional[str]:
    """``dump/<rel>`` -> ``<rel>`` when it stays inside the dump workspace, else None."""
    if not isinstance(name, str) or not name.startswith("dump/"):
        return None
    rel = name[len("dump/"):]
    parts = rel.split("/")
    if (not rel or os.path.isabs(rel) or "\\" in rel
            or any(p in ("", ".", "..") for p in parts)):
        return None
    return rel


def _dump_files(dump_dir: str, function: str) -> Optional[Dict[str, bytes]]:
    """The dump files later steps read (manifest and row ledger) by relative path; None when
    they cannot be named exactly."""
    try:
        manifest = read_bytes_nofollow(os.path.join(dump_dir, "manifest.json"))
        doc = json.loads(manifest)
        rels = [os.path.join(c["dir"], k["bin"][:-len(".bin")] + ".sass.jsonl")
                for c in doc.get("cubins", [])
                for k in c.get("kernels", []) if k.get("name") == function]
        out = {"manifest.json": manifest}
        for rel in rels:
            rel = rel.replace(os.sep, "/")
            if _dump_rel("dump/" + rel) is None:
                return None
            out[rel] = read_bytes_nofollow(os.path.join(dump_dir, rel))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
    return out if len(out) == 2 else None


def reuse_shard(job: dict) -> bool:
    """Put an earlier attempt's build of ``job`` where its own would be and its apply output on
    ``job`` -> True; False to build it."""
    scope = _ATTEMPT.get()
    if scope is None:
        return False
    try:
        material = _shard_material(scope, job)
    except (OSError, SymlinkRefused):
        return False
    job["_memo_material"] = material
    if material is None:
        return False
    rec = _load_part(scope["root"], material, SHARD_SCHEMA)
    if rec is None:
        return False
    blobs = rec.get("blobs") or {}
    try:
        _write_inside(job["sdir"], job["out_path"], blobs["applied.cubin"][1])
        for name, (_sha256, data) in blobs.items():
            rel = _dump_rel(name)
            if rel is not None:  # checked at load: never outside
                # from the shard dir, so dump/ itself is walked without following a link too
                _write_inside(job["sdir"], os.path.join(job["dump_dir"], *rel.split("/")), data)
    except (OSError, KeyError, SymlinkRefused, MemoRefused):
        return False
    job["apply_out"] = str(rec.get("apply_out") or "")
    job["memo_hit"] = key_of(material)
    scope["parts"]["reused"]["shards"].append(job.get("shard"))
    return True


def keep_shard(job: dict) -> Optional[str]:
    """Keep ``job``'s finished build for a later attempt -> key or None, as each shard returns."""
    scope = _ATTEMPT.get()
    material = job.get("_memo_material")
    if scope is None or material is None or job.get("memo_hit"):
        return None
    from .driver import gates
    if gates.audit_unjudged(job.get("apply_out") or "", scope["function"]):
        return None         # its gate notes and refuses it; a retry asks a worker again
    files = _dump_files(job["dump_dir"], scope["function"])
    if files is None:
        return None
    try:
        blobs = {"applied.cubin": read_bytes_nofollow(job["out_path"]),
                 **{"dump/" + rel: data for rel, data in files.items()}}
    except (OSError, SymlinkRefused):
        return None
    key = _store_part(scope["root"], material, SHARD_SCHEMA,
                      {"apply_out": str(job.get("apply_out") or "")}, blobs)
    if key is not None:
        scope["parts"]["kept"]["shards"].append(job.get("shard"))
    return key


def _write_inside(top: str, path: str, data: bytes) -> None:
    """:func:`write_beneath` of ``path``, refused unless it names a file below ``top``."""
    rel = os.path.relpath(path, top)
    if rel == os.curdir or rel.split(os.sep)[0] == os.pardir or os.path.isabs(rel):
        raise MemoRefused(f"{path} is not below {top}")
    write_beneath(top, rel.split(os.sep), data)
