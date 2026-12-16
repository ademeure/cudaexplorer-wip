"""The pristine-function cache: what planning reads off the cubin alone.

Every plan of one kernel starts by decoding its facts (``plan.pristine_facts``) and running
the verifier's census of ptxas's own schedule (``pristine.census``): ~28 s of a ~45 s plan on
an 8.4k-row kernel, none of it request-dependent. Both are kept on disk under a content key.
The build memo's rules apply: the key covers every input (cubin sha256, function, arch, part,
the solver's R/W tables, tool chain, env knobs) or there is no cache; a record is used only when
key and material match, else removed, and while the code that made it is the code this process
runs (``code_identity``: every module it loaded, the solver's included); facts are read with the memo's
restricted unpickler, the census is JSON; only complete answers are kept (never a refusal);
a failed store never fails a plan.

The cache keeps its records in a ``ktime-pristine`` directory of its own: in a serve, beside the
kernels in ``<workdir>/.serve-memos/<kernel>/`` (``product_cache.pickle_memo_dir``), outside the
kernel's own directory, which the kernel's tools may write; elsewhere under
``KSCOPE_KTIME_PRISTINE_CACHE`` when that names one (``0`` turns the cache off), else under
``$XDG_CACHE_HOME/kernelscope``. A store sweeps that directory back to ``KEEP_BYTES`` at most once
an hour (``rsi_core.identity.sweep``), the least recently used records first, and a hit marks its
record used (``identity.mark_used``).
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import pickle
import sys
from typing import Any, Callable, Optional

from rsi_core import identity
from rsi_core import io as _rio

from .. import code_identity
from ..nofollow import SymlinkRefused, read_bytes_nofollow

CACHE_SCHEMA = "kernelscope/ktime-pristine-cache@1"
CACHE_ENV = "KSCOPE_KTIME_PRISTINE_CACHE"
DIRNAME = "ktime-pristine"
PARTS = ("facts", "census", "analysis")
# The directory's bound in disk blocks. In a serve it sits in <workdir>/.serve-memos/<kernel>/, which
# counts toward a person's size limit (ktime/memo.py says why that holds the memos small). On 11-05
# the build box's ~/.cache copy held functions of 0.2-5 MB in their three parts (the largest an analysis of
# 4.2 MB and facts of 1 MB), so this holds about six functions the size of the largest, or a few
# dozen small ones, beside the code maps (``code_identity``).
KEEP_BYTES = 32 << 20
SWEEP_EVERY_S = 3600.0
# Solver modules an analysis record may name (regflow's program and liveness).
_ANALYSIS_SOLVER_MODULES = ("regflow.program", "regflow.liveness",
                            "sass_sched.cfg")
# Engine modules whose own classes an analysis record may name.
_ANALYSIS_ENGINE_MODULES = ("lineinfo_split.ktime.regplan",
                            "lineinfo_split.ktime.liveness",
                            "lineinfo_split.ktime.maxnreg")

# A test's stand-in for ``_identity()`` (``"value"``); empty in a run.
_IDENTITY: dict = {}


def cache_dir() -> Optional[str]:
    """The cache's own directory, or None when the cache is off. An override names where that
    directory goes, never the directory itself, because a sweep takes the whole tree it is given. In
    a serve it is the one ``product_cache.pickle_memo_dir`` names, outside the kernel's own directory,
    and the cache is off for an operation in which that directory cannot be made, so a plan never
    fails for it."""
    from . import memo as _memo
    from ..product_cache import MemoDirRefused, pickle_memo_dir
    try:
        beside = pickle_memo_dir(DIRNAME)
    except MemoDirRefused as exc:
        _debug(f"off: {exc}")
        return None
    return beside or _memo.person_cache_dir(CACHE_ENV, DIRNAME)


def _solver_inputs(arch: Optional[str]) -> dict:
    """What the solver reads beyond the tool chain's covered files and its own code (which the
    record's code names), by content: the R/W tables as this process holds them, and regflow's
    module-level controls."""
    from ..inline_sass import regflow_edge as _rfe
    m = _rfe.stall_mods()
    # The R/W tiers as this process will hold them (a table rewritten after loading is not what
    # it reads): a live table keyed on sass_rw's attestation, a file on its bytes, both as
    # (abspath, size, sha256). A live table without attestation: no key.
    tiers = None
    sass_rw = m.get("sass_rw")
    if arch and sass_rw is not None:
        env_l = os.environ.get(_rfe.LEARNED_ENV)
        want_l = (_rfe.DEFAULT_LEARNED if env_l is None
                  else None if env_l in ("", "0") else env_l)
        if want_l is not None and not os.path.exists(want_l):
            want_l = None
        if want_l is None:
            learned = None
        elif _rfe.TIERS.get("learned") == want_l:
            learned = sass_rw.learned_source()
            if learned is None:
                raise ValueError("the live learned R/W table is not attested")
        else:
            learned = _file_sig(want_l)
        env_s = os.environ.get(sass_rw.SYNTH_ENV)
        want_s = (None if env_s == "0" else env_s if env_s
                  else sass_rw.synth_path_for_arch(arch))
        live = sass_rw.synth_source()
        if want_s is None or not os.path.exists(want_s):
            synth = None
        elif (not env_s and live is not None
              and live[0] == os.path.abspath(want_s)):
            synth = live  # kept live by load_rw_tiers
        else:
            synth = _file_sig(want_s)
        tiers = {"learned": None if learned is None else list(learned),
                 "synth": None if synth is None else list(synth)}
    return {"rw_tiers": tiers,
            "legacy_exact_poison": bool(getattr(m.get("program"),
                                                "LEGACY_EXACT_POISON", False))}


def _file_sig(path: str) -> tuple:
    """``(abspath, size, sha256)`` of a file: sass_rw's attestation form."""
    return (os.path.abspath(path), os.stat(path).st_size, identity.digest(path))


def plan_scope():
    """Share one toolchain snapshot across a direct planner call's cache keys.

    CLI and serve runs already hold it. Stores still check for changes.
    """
    if "value" in _IDENTITY or cache_dir() is None:
        return contextlib.nullcontext()
    from . import memo
    return memo.run_toolchain()


def _identity(arch: Optional[str] = None) -> Optional[dict]:
    """The tool chain and solver part of every key: the tool chain as the ktime run took it
    (memo.run_toolchain; outside a run, read at every call), the solver read at every call; None
    when it cannot be named or this process cannot say which code it runs.
    ``_IDENTITY["value"]`` stands in for it in tests."""
    if "value" in _IDENTITY:
        return _IDENTITY["value"]
    from . import memo as _memo
    workflow = _memo.toolchain_identity()
    if not workflow or not code_identity.known():
        return None
    try:
        solver = _solver_inputs(arch)
    except Exception:  # noqa: BLE001 - fail closed
        return None
    return {"workflow_identity": workflow, "solver": solver,
            "nvdisasm": _memo.toolchain_decoder()}


def material(cubin: bytes, function: Optional[str], arch: Optional[str],
             part: str, extra: Optional[dict] = None) -> Optional[dict]:
    """Everything ``part`` of ``function`` depends on as one JSON object; None when the cache is
    off or a part cannot be named. ``extra``: more the part reads (the census's facts digest)."""
    if part not in PARTS or cache_dir() is None:
        return None
    ident = _identity(arch)
    if ident is None:
        return None
    return {
        "schema": CACHE_SCHEMA,
        "part": part,
        "cubin_sha256": hashlib.sha256(cubin).hexdigest(),
        "function": None if function is None else str(function),
        "arch": None if arch is None else str(arch),
        "workflow_identity": ident["workflow_identity"],
        "solver": ident.get("solver"),
        "nvdisasm": ident.get("nvdisasm"),
        "env": _env(),
        "extra": dict(extra or {}),
    }


def _env() -> dict:
    """Env knobs that reach the solver or the decode."""
    names = ("SASS_RW_SYNTH", "SASS_RW_SYNTH_DIR", "SASS_RW_LEARNED",
             "SASS_RW_SYNTH_STRICT_SCHEMA",
             "SASS_ISA_ROOT",
             "SASS_ISA_SCHEMA", "SASS_ISA_TOOLS", "SASS_SCHED_DATA",
             "NVDISASM", "CORPUS_INDEX", "CUDA_BIN")
    return {n: os.environ.get(n) for n in names}


def key_of(mat: dict) -> str:
    return hashlib.sha256(json.dumps(mat, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def _path(mat: dict) -> Optional[str]:
    root = cache_dir()
    if root is None:
        return None
    suffix = ".json" if mat["part"] == "census" else ".pkl"
    return os.path.join(root, f"{mat['part']}-{key_of(mat)}{suffix}")


def _unlink(path: str) -> None:
    try:
        os.unlink(path)
    except OSError:
        pass


def _debug(msg: str) -> None:
    if os.environ.get("KSCOPE_KTIME_MEMO_DEBUG"):
        print(f"[ktime pristine cache] {msg}", file=sys.stderr)


def load(mat: Optional[dict]) -> Any:
    """The value kept for ``mat``, or None; a record failing a check is removed."""
    if mat is None:
        return None
    path = _path(mat)
    if path is None:
        return None
    try:
        raw = read_bytes_nofollow(path)
    except SymlinkRefused:
        _unlink(path)
        return None
    except OSError:
        return None
    try:
        if mat["part"] == "census":
            rec = json.loads(raw.decode())
        else:
            rec = _unpickler(mat["part"], raw).load()
        if not isinstance(rec, dict) or rec.get("schema") != CACHE_SCHEMA:
            raise ValueError("not a pristine cache record")
        if rec.get("key") != key_of(mat) or rec.get("material") != mat:
            raise ValueError("key or material mismatch")
        if not code_identity.holds(os.path.dirname(path), rec.get("code")):
            raise ValueError("other code made it")
        value = rec.get("value")
        if mat["part"] == "census" and not isinstance(value, dict):
            raise ValueError("census record holds no census")
        if mat["part"] == "facts":
            from .plan import FunctionFacts
            if not isinstance(value, FunctionFacts):
                raise ValueError("facts record holds no FunctionFacts")
        if mat["part"] == "analysis":
            from .liveness import FunctionLiveness
            if not isinstance(value, dict) or "liveness" not in value:
                raise ValueError("analysis record holds no analysis")
            value = FunctionLiveness.from_state(value)
    except Exception as exc:  # noqa: BLE001 - every refusal is a miss
        # Kept, not removed: the refusal may be this process's own (a solver import), and the
        # next store replaces it or a sweep drops it.
        _debug(f"refused {path}: {type(exc).__name__}: {exc}")
        return None
    identity.mark_used(path)
    return value


def _unpickler(part: str, raw: bytes):
    """The memo's restricted unpickler; an analysis record may also name regflow's
    Program/Inst/RegAttr/Liveness and the planner's budget classes, all already imported."""
    from . import memo as _memo
    from . import plan as _plan
    try:
        _plan.stall_modules("cfg", "analyze_deps")
    except Exception:  # noqa: BLE001 - refused at load
        pass
    up = _memo.RestrictedUnpickler(io.BytesIO(raw))
    if part == "analysis":
        import importlib
        from ..inline_sass import regflow_edge as _rfe
        try:
            _rfe.stall_mods()
        except Exception:  # noqa: BLE001 - refused at load
            pass
        for name in _ANALYSIS_SOLVER_MODULES:
            mod = sys.modules.get(name)
            if mod is not None:
                for cls in _memo.own_classes(mod):
                    up.table[(name, cls.__qualname__)] = cls
        for name in _ANALYSIS_ENGINE_MODULES:
            mod = importlib.import_module(name)
            for cls in _memo.own_classes(mod):
                up.table[(name, cls.__qualname__)] = cls
    return up


def store(mat: Optional[dict], value: Any) -> bool:
    """Keep ``value`` under ``mat``'s key, unless the run's tool chain moved
    (memo.toolchain_moved). Advisory: failures are swallowed."""
    from . import memo as _memo
    if mat is None or _memo.toolchain_moved():
        return False
    path = _path(mat)
    if path is None:
        return False
    root = os.path.dirname(path)
    try:
        os.makedirs(root, exist_ok=True)
        code = code_identity.record(root)
        if code is None:
            return False
        rec = {"schema": CACHE_SCHEMA, "key": key_of(mat), "material": mat, "code": code,
               "value": value}
        if mat["part"] == "census":
            blob = json.dumps(rec, sort_keys=True).encode()
        else:
            blob = pickle.dumps(rec, protocol=pickle.HIGHEST_PROTOCOL)
        os.makedirs(root, exist_ok=True)
        _rio.atomic_write_bytes(path, blob, mode=0o644, fsync=False)     # a derived cache
        identity.sweep(root, max_bytes=KEEP_BYTES, every_s=SWEEP_EVERY_S)
        return True
    except Exception as exc:  # noqa: BLE001 - a cache
        _debug(f"not stored: {type(exc).__name__}: {exc}")
        return False


def cached(cubin: bytes, function: Optional[str], arch: Optional[str],
           part: str, compute: Callable[[], Any],
           complete: Callable[[Any], bool] = lambda _v: True,
           extra: Optional[dict] = None,
           snapshot: Callable[[Any], Any] = lambda v: v) -> Any:
    """``compute()``'s answer for ``part``, read back when kept; a miss keeps it when
    ``complete(answer)`` (a refusal raises out and is never kept). Written before the caller
    sees it, so the record is the answer as computed."""
    mat = material(cubin, function, arch, part, extra)
    got = load(mat)
    if got is not None:
        return got
    value = compute()
    if mat is not None and complete(value):
        store(mat, snapshot(value))
    return value


SCHEMA_FACT_SCHEMA = "kernelscope/ktime-schema-fact@1"


def schema_fact(name: str, schema_sha256: str, rule: str, compute: Callable[[], Any],
                kind: type = object) -> Any:
    """``compute()``'s JSON answer about one schema's bytes, kept under ``<cache dir>/schema-facts``
    by those bytes' sha256 and ``rule`` (a digest of the deriving code), so a fresh process need
    not decode the 12-30 MB schema for it. A kept value not of ``kind`` is a miss; None is never
    kept; the cache off computes."""
    root = cache_dir()
    if root is None:
        return compute()
    mat = {"schema": SCHEMA_FACT_SCHEMA, "fact": name, "schema_sha256": schema_sha256,
           "rule": rule}
    path = os.path.join(root, "schema-facts", f"{name}-{key_of(mat)}.json")
    try:
        rec = json.loads(read_bytes_nofollow(path).decode())
        if (isinstance(rec, dict) and rec.get("material") == mat and "value" in rec
                and isinstance(rec["value"], kind)):
            identity.mark_used(path)
            return rec["value"]
    except SymlinkRefused:
        _unlink(path)
    except (OSError, ValueError):
        pass
    value = compute()
    if value is not None:
        try:
            _rio.atomic_write_json(path, {"material": mat, "value": value}, sort_keys=True,
                                   mode=0o644, fsync=False, mkdir=True)
            identity.sweep(root, max_bytes=KEEP_BYTES, every_s=SWEEP_EVERY_S)
        except Exception as exc:  # noqa: BLE001 - a cache
            _debug(f"schema fact not stored: {type(exc).__name__}: {exc}")
    return value


def _canon(x):
    """``x`` as plain JSON in a fixed order (sets sorted), for a hash-order-free digest."""
    if isinstance(x, dict):
        return [[_canon(k), _canon(v)] for k, v in
                sorted(x.items(), key=lambda kv: repr(_canon(kv[0])))]
    if isinstance(x, (set, frozenset)):
        return sorted((_canon(v) for v in x), key=repr)
    if isinstance(x, (list, tuple)):
        return [_canon(v) for v in x]
    if x is None or isinstance(x, (str, int, float, bool)):
        return x
    raise TypeError(f"no digest of {type(x).__name__}")


def inputs_digest(inputs: dict) -> str:
    """sha256 of a part's plain-data inputs (anything else raises TypeError: no record)."""
    return hashlib.sha256(json.dumps(_canon(inputs), separators=(",", ":"))
                          .encode()).hexdigest()


def census_digest(facts) -> str:
    """sha256 of what ``pristine.census`` reads of ``facts``; the census record keys on it too."""
    brx = sorted((int(k), [int(t) for t in v])
                 for k, v in (getattr(facts, "brx_targets", None) or {}).items())
    doc = [getattr(facts, "function", None), getattr(facts, "arch", None),
           list(facts.texts), [int(h) for h in facts.his],
           [int(a) for a in facts.addrs], list(facts.lines), brx]
    return hashlib.sha256(json.dumps(doc, separators=(",", ":")).encode()
                          ).hexdigest()
