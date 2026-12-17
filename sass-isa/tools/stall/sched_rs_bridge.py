"""The ctypes bridge to the pure-Rust scheduler in sass-isa/sched_rs (libsass_sched_rs.so).

`sass_sched.rs_backend` routes calls here while SASS_SCHED_RS is on, tests/test_sched_rs_bridge.py exercises
the bridge contract, `export_bundle()` writes standalone JSON/PFBIN002 bundles, and `<fastload>/sched_rs`
caches verified table exports across processes. SASS_SCHED_RS itself is read by sass_sched.rs_backend,
never by this bridge.

- This module never builds the library, and it loads one library per process. library() loads the one
  a consumer gets by default: the file SASS_SCHED_RS_NATIVE_LIB names, else the one `make
  sched-rs-native` writes in sass-isa/sched_rs/target/release. use_library() loads one its caller names:
  the "cargo sched_rs" leg (testing/tier.py) passes the one it has just built from this tree, and a
  parity run the one its own `cargo build --release -p sass-sched-ffi` wrote. Either way the
  library's ABI must be this module's, and its build stamp (the SHA-256 build.rs embeds) must be
  workspace_stamp(), the same digest of the sources in sass-isa/sched_rs; a library that fails either, or
  is missing, is refused with the command that builds it, and nothing falls back to Python.
- verify() and schedule() run on the timing tables of the preset asked for, exported from the
  Python scheduler that preset runs (sass_sched.loader.load), with the fixed-latency WAW law's own
  forms from stall_laws. Without the scheduler's bundle they raise loader.Unavailable, as sass_sched
  does, and never fall back to law-only floors. A context is refused unless Rust
  loaded every exported table with all its entries and every other exported field as sent, because
  Rust reads a table it has no name for as an empty one and any other field as null.
- A preset is a sass_sched spelling (rsi_core.sched_presets). One the Rust scheduler lacks (any "+"
  option, or a name it does not know) is refused by name, and its settings are the Rust library's
  own for that preset (sass_rs_policy_json), never a copy kept here.
- schedule() returns the words only when its report says Accepted with exactly the rows given, which
  it checks itself rather than trusting the return code alone; otherwise its "words" are
  None. On an arch whose edits are suspended (rsi_core.edit_suspension) it raises
  SuspendedEditError instead of returning words whose control fields differ from the ones given, as
  sass_sched does where it packs words.
- A context stays alive through its last caller, including across cache replacement.
"""

from __future__ import annotations

import ctypes
import errno
import hashlib
import json
import os
import shutil
import stat
import struct
import sys
import tempfile
import threading
import weakref
from numbers import Integral
from pathlib import Path
from typing import Any, Optional, Sequence

from rsi_core import arches, edit_suspension, identity, io as core_io, sched_presets

ISA = Path(__file__).resolve().parents[2]
LAW = ISA / "timing" / "law.json"
IDENTICAL = ISA / "timing" / "identical.json"
SILICON_RULES = ISA / "tools" / "stall" / "silicon_rules.json"
CONTRACT_POSITIONS = ISA / "timing" / "contract_positions.json"
ABI_VERSION = 5
#: the cargo workspace the library is built from, whose sources its build stamp must match
WORKSPACE = ISA / "sched_rs"
#: what every refusal to load a library tells its reader to do: a process keeps the first library it
#: dlopens, so a rebuilt one needs a new process
FIX = "build it with `make sched-rs-native`, then start a new process"
#: and what a stamp refusal adds: a rebuilt library matches the workspace's build stamp automatically once
#: directory rerun triggers are registered; if a manual rebuild leaves an old library on disk, clean and rebuild
STALE_FIX = ("if the stamp still differs after that, run `cargo clean --release -p sass-sched-ffi` in "
             "sass-isa/sched_rs and then `make sched-rs-native`")

_LOCK = threading.RLock()
_LIB: Optional[ctypes.CDLL] = None
_LIB_PATH: Optional[Path] = None
_CTX_LOCK = threading.RLock()


def fork_locks() -> tuple:
    """Return all locks held by bridge state that must be acquired across `os.fork()`."""
    return (_LOCK, _CTX_LOCK)
#: (arch, engine or None, ...) -> (the Python scheduler its tables came from, or None, the shared pointer)
CONTEXTS: dict = {}
#: Parallel cache/schema key for contexts in CONTEXTS (validates reuse without duplicate allocations).
_CONTEXT_KEYS: dict = {}
#: 4: each entry records the code that exported it (artifact_io.code_identity), and a hit needs that code here.
_BUNDLE_CACHE_VERSION = 4


def clear_contexts() -> None:
    """Release the cache's references. A running call still owns its context."""
    with _CTX_LOCK:
        CONTEXTS.clear()
        _CONTEXT_KEYS.clear()


def workspace_stamp(root: Path = WORKSPACE) -> str:
    """The build stamp a library built from the workspace at ``root`` embeds, computed from its sources by
    build.rs's own rule (crates/sass-sched-ffi/build.rs, collect_workspace_inputs): the SHA-256 of the top
    Cargo.toml and Cargo.lock, each crate's Cargo.toml, build.rs and semantics.json, and every .rs file under
    each crate's src/, taken in the sorted order of their paths relative to ``root``, each fed in as that path,
    a NUL, its bytes and a NUL. About 0.7 MB today, read once per process by use_library()."""
    files = [root / "Cargo.toml", root / "Cargo.lock"]
    crates = root / "crates"
    for crate in (crates.iterdir() if crates.is_dir() else ()):
        if not crate.is_dir():
            continue
        files += [crate / "Cargo.toml", crate / "build.rs", crate / "semantics.json"]
        # os.walk with followlinks, not rglob: build.rs's collect_rs_recursive descends into any path that is_dir(),
        # a link to a directory included, and the two must hash the same files
        for d, _dirs, names in os.walk(crate / "src", followlinks=True):
            files += [Path(d) / n for n in names if Path(n).suffix == ".rs"]
    h = hashlib.sha256()
    for rel, p in sorted((p.relative_to(root).as_posix(), p) for p in files if p.is_file()):
        h.update(rel.encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()


def library_path() -> Path:
    """The file library() loads: the one SASS_SCHED_RS_NATIVE_LIB names (blank is unset), else the one
    `make sched-rs-native` writes in WORKSPACE/target/release, whether or not a file is there yet. It loads
    nothing and never reads the switch, so kerneltools' verdict identity can hash the file by content
    (sass_sched.native_libs)."""
    ext = "dylib" if sys.platform == "darwin" else "so"
    named = (os.environ.get("SASS_SCHED_RS_NATIVE_LIB") or "").strip()
    return Path(named) if named else WORKSPACE / "target" / "release" / f"libsass_sched_rs.{ext}"


def library() -> ctypes.CDLL:
    """The library a consumer gets by default, the file at library_path(), loaded and checked by
    use_library(). It never reads the switch, SASS_SCHED_RS: scripts/native_libs.py checks every library
    whatever its switch says."""
    use_library(library_path())
    return _library()


def ensure_library() -> ctypes.CDLL:
    """Return the already-loaded sched_rs library, or load the default via `library()`."""
    with _LOCK:
        if _LIB is not None:
            return _LIB
    return library()


def use_library(path: str | os.PathLike) -> None:
    """Load the libsass_sched_rs.so at ``path`` for this process and check its ABI and build stamp. The same
    file again is a no-op; another one is refused, because the contexts made so far belong to the first."""
    global _LIB, _LIB_PATH
    path = Path(path).resolve()
    with _LOCK:
        if _LIB is not None:
            if path != _LIB_PATH:
                raise RuntimeError(f"this process already uses the sched_rs library {_LIB_PATH}, not {path}")
            return
        if not path.is_file():
            raise FileNotFoundError(f"there is no sched_rs library at {path}: {FIX}")
        lib = ctypes.CDLL(str(path))
        lib.sass_rs_abi_version.restype, lib.sass_rs_abi_version.argtypes = ctypes.c_uint32, []
        abi = lib.sass_rs_abi_version()
        if abi != ABI_VERSION:                 # before the other symbols, which an older ABI may lack
            raise RuntimeError(f"{path} has ABI {abi}, and this bridge speaks {ABI_VERSION}: {FIX}")
        # here, not at first use, so every caller is checked: library(), the leg's bridge_checks.py and a parity run
        lib.sass_rs_build_stamp.restype, lib.sass_rs_build_stamp.argtypes = ctypes.c_char_p, []
        built, sources = lib.sass_rs_build_stamp().decode(), workspace_stamp()
        if built != sources:
            raise RuntimeError(f"{path} was built from other sources than those in {WORKSPACE} (its stamp "
                               f"{built[:12]}, theirs {sources[:12]}): {FIX}; {STALE_FIX}")
        out = [ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t)]
        words = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
        signatures = {
            "sass_rs_free_bytes": (None, [ctypes.c_void_p, ctypes.c_size_t]),
            "sass_rs_ctx_new_v2": (ctypes.c_void_p, [ctypes.c_char_p] * 7 + out),
            "sass_rs_ctx_new_with_bundle_bytes": (
                ctypes.c_void_p,
                [ctypes.c_char_p] * 5 + [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_char_p] + out,
            ),
            "sass_rs_ctx_free": (None, [ctypes.c_void_p]),
            "sass_rs_ctx_tables_json": (ctypes.c_int, [ctypes.c_void_p] + out),
            "sass_rs_policy_json": (ctypes.c_int, [ctypes.c_char_p] + out),
            "sass_rs_optimize": (ctypes.c_int, words + [ctypes.c_char_p] + out),
            "sass_rs_decode_words": (ctypes.c_int, words + [ctypes.c_int] + out),
            # ctx, words, n, elf, elf_len, policy, reference words, n_ref, origin, json out
            "sass_rs_verify_words_v2": (ctypes.c_int, words + [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p]
                                        + words[1:] + [ctypes.c_char_p] + out),
            # ctx, words, n, elf, elf_len, policy, pins, reference words, n_ref, origin, json out
            "sass_rs_verify_words_v3": (ctypes.c_int, words + [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p,
                                                              ctypes.c_char_p] + words[1:] + [ctypes.c_char_p] + out),
            # ctx, words, n, elf, elf_len, policy, pins, reference words, n_ref, origin, words out, json out
            "sass_rs_schedule_words_v2": (ctypes.c_int, words + [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p,
                                          ctypes.c_char_p] + words[1:] + [ctypes.c_char_p,
                                          ctypes.POINTER(ctypes.c_uint64)] + out),
        }
        for name, (restype, argtypes) in signatures.items():
            fn = getattr(lib, name)
            fn.restype, fn.argtypes = restype, argtypes
        _LIB, _LIB_PATH = lib, path


def _library() -> ctypes.CDLL:
    if _LIB is None:
        raise RuntimeError("no sched_rs library is loaded: call library() for the one `make sched-rs-native` "
                           "builds, or use_library() with another")
    return _LIB


def _call(fn, *args) -> tuple[int, bytes]:
    """Call a sass_rs_* function whose last two arguments return an allocated buffer: (rc, its bytes)."""
    ptr, length = ctypes.c_void_p(), ctypes.c_size_t()
    rc = fn(*args, ctypes.byref(ptr), ctypes.byref(length))
    if not ptr.value:
        return rc, b""
    try:
        return rc, ctypes.string_at(ptr.value, length.value)
    finally:
        _library().sass_rs_free_bytes(ptr, length.value)


def checked_words(words: Sequence[int], *, high: bool = False) -> list[int]:
    """Snapshot complete instructions or their upper halves without rounding a caller's input."""
    width = 64 if high else 128
    limit = 1 << width
    out = []
    for i, w in enumerate(words):
        if type(w) is not int and isinstance(w, Integral) and not isinstance(w, bool):
            w = int(w)
        if type(w) is not int or not 0 <= w < limit:
            if type(w) is int:
                why = "it is negative" if w < 0 else f"it needs {w.bit_length()} bits"
            else:
                why = f"its type is {type(w).__name__}"
            raise ValueError(f"word {i} is not a {width}-bit instruction word (u{width}) because {why}")
        out.append(w)
    return out


def _words(words: Sequence[int]):
    """128-bit words as 2 * n little-endian u64 halves, and n. A value outside 0..2**128 - 1 is refused,
    because its extra bits would be dropped and another word checked in its place. The sequence is copied
    first, so the count Rust reads is the count of this buffer even if a caller's list grows meanwhile."""
    words = checked_words(words)
    halves = (ctypes.c_uint64 * (2 * len(words)))()
    for i, w in enumerate(words):
        halves[2 * i], halves[2 * i + 1] = w & (2**64 - 1), w >> 64
    return halves, len(words)


def _python_only_knob(sched: Any = None) -> Optional[str]:
    """The Python scheduler knob in effect that the Rust library has no twin for, or None. Rust was ported from
    Python at its default knobs, and under some of the others its floors fall below Python's: CONS_ULTRA turns off
    the WAW law and the census guard rows and takes the larger estimate under the ceiling caps, and a knob that
    makes the base tables' answer stand (floor_queries.base_answers: SASS_SCHED_NO_CLASS_EQUIV=1 or a V3LAWS
    subset) keeps a base floor that Rust's class-lowered tables go under. Rust also always clamps to the safe pair
    ceilings, while a ceiling of "off" (SASS_SCHED_CEILING, or a call policy's CEILING, or a loaded scheduler's
    posture["CEILING"]) leaves Python's floor unclamped and above Rust's, and "likely" lowers Python's floors
    below Rust's, so Rust would answer a different question. So the bridge refuses under any research knob
    (stall_knobs.RESEARCH_SET, CONS_ULTRA among them), wherever base_answers holds, and under ceiling "off" or
    "likely", each by name. The modules are imported first, so their knobs are read even
    before Python's scheduler has loaded them. The ceiling is read as Python reads it, from the call policy in effect,
    the loaded scheduler's posture, or the module; CONS_ULTRA and SASS_SCHED_NO_CLASS_EQUIV are also read from the
    environment, which the bridge's tests set after import."""
    import analyze_deps
    import floor_queries
    import predict_stall
    import stall_knobs

    posture = getattr(sched, "posture", None) or {}
    ceiling = posture.get("CEILING", predict_stall._call_state().CEILING)
    if ceiling in ("off", "likely"):
        return f"SASS_SCHED_CEILING={ceiling}"
    if os.environ.get("CONS_ULTRA") or stall_knobs.ULTRA:
        return "CONS_ULTRA"
    if stall_knobs.RESEARCH_SET:
        return stall_knobs.RESEARCH_SET[0]
    if not predict_stall.SAFEFIX:
        return "SAFEFIX=0"
    if os.environ.get("SASS_SCHED_NO_CLASS_EQUIV") == "1" or not stall_knobs.CLASS_EQUIV:
        return "SASS_SCHED_NO_CLASS_EQUIV"
    if floor_queries.base_answers():
        return "V3LAWS"
    if stall_knobs.FP64LAWS != stall_knobs.FP64_ALL:
        return "FP64LAWS"
    if stall_knobs.V3PLACE != stall_knobs.V3PLACE_ALL:
        return "V3PLACE"
    if not predict_stall.FIX_FSEL:    # read at import, so the module's value, not the environment's
        return "FIX_FSEL=0"
    state = predict_stall._call_state()
    for name, rust_value in _RUST_POLICY.items():
        # a posture's value wins over a caller's call_policy in Python's _Posture, and Rust runs its preset's posture;
        # with no call_policy open the state is the module, so a write after import counts as a caller's
        if name not in posture and getattr(state, name) != rust_value:
            return f"call_policy {name}={getattr(state, name)!r}"
    if not analyze_deps._REFINE_ENABLED:    # read at import too, as SASS_SCHED_REFINE=0
        return "SASS_SCHED_REFINE=0"
    return _contract_rule_knob() or _python_only_env_knob()


# The call-policy flags (predict_stall._CALL_FLAGS) that change Python's stalls, each at the one value Rust runs
# unless its preset's posture sets the flag: predict_stall's default with no research knob set (those refuse above,
# through RESEARCH_SET). FAST lowers conservative mode's throughput stalls (Scheduler._fast_lower). CEILING is read
# above, PIPE_EXTRAP the bridge passes to Rust, and the rest only record a call.
_RUST_POLICY = {"LIFT_OFF": False, "EXACT_BASE": False, "NOCAP": False, "FAST": False,
                "NO_FP64_THROTTLE": False, "LAW_CLAMP": True, "LAW_BASE": False}


def _contract_rule_knob() -> Optional[str]:
    """The contract guard's pressed or clean rule when it is on, read as Python reads it (timing/contract.py, its
    default and its environment knob both), or None; Rust reads only the every-window minima. A contract that is
    not shipped applies no rule. A value Python refuses is refused here by the same name."""
    from contract_guard import ContractUnavailable
    from verify_schedule import timing_module

    try:
        contract = timing_module("contract")
    except ContractUnavailable:
        return None
    for name, rule in (("SASS_SCHED_CONTRACT_PRESSED", contract.pressed_rule),
                       ("SASS_SCHED_CONTRACT_CLEAN", contract.clean_rule)):
        try:
            if rule():
                return f"{name} (on)"
        except ValueError:
            return f"{name}={os.environ.get(name)!r}"
    return None


# Environment knobs that change Python's answer, each with a test of its raw value (None when unset) that holds
# where Python reads it as its default, spelled as Python parses it. Rust reads no environment, so the bridge refuses
# each of them by name rather than drop it silently.
_PYTHON_ONLY_ENV = (
    # Verify and repair walk loops with inner forward branches (stall_loops.loop_inner_enabled).
    ("LOOP_INNER", lambda v: v != "1"),
    # The unproven WAR elisions in S4 and the barrier generator (silicon_rules).
    ("SASS_WAR_ELISION_CANDIDATES", lambda v: v in (None, "", "0")),
    # The dependency refinement's bank-move edges, as Scheduler.__init__ reads it; analyze_deps's import-time read
    # is checked above.
    ("SASS_SCHED_REFINE", lambda v: v != "0"),
    # Python's barrier planner (api.py, barriers.py, barrier_rules): Rust plans its own barriers. A set but empty
    # SASS_BARGEN_MERGE is the pre-merge allocator, not the default.
    ("BARRIERS_V1", lambda v: v != "1"),
    ("BARRIERS_OPT", lambda v: not (v or "").strip()),
    ("SASS_BARGEN_CFLOW", lambda v: v != "v1"),
    ("SASS_BARGEN_MERGE", lambda v: v is None or v.strip() == "siteset"),
    ("SASS_BARGEN_POLICY", lambda v: not (v or "").strip()),
)


def _python_only_env_knob() -> Optional[str]:
    """The first of `_PYTHON_ONLY_ENV` set away from its default, as `NAME=value`, or None."""
    for name, is_default in _PYTHON_ONLY_ENV:
        value = os.environ.get(name)
        if not is_default(value):
            return f"{name}={value}"
    return None


def check_knobs(sched: Any = None) -> None:
    """Refuse invalid environment knobs (`KNOB_ERRORS`) or Python-only knobs incompatible with `sched_rs`."""
    import stall_knobs
    if stall_knobs.KNOB_ERRORS:
        stall_knobs.check()
    knob = _python_only_knob(sched)
    if knob is not None:
        from sass_sched import loader, rs_backend
        raise loader.Unavailable(f"{knob} is a Python scheduler knob the Rust scheduler has no twin for: "
                                 + rs_backend.PYTHON_ROUTE)


def _pipe_extrap_enabled(sched: Any = None, override: Optional[bool] = None) -> bool:
    if _python_only_knob(sched) is not None:
        return False
    if override is not None:
        return bool(override)
    posture = getattr(sched, "posture", None) or {}
    if posture.get("PIPE_EXTRAP") is not None:
        return bool(posture["PIPE_EXTRAP"])
    ps = sys.modules.get("predict_stall")
    if ps is not None:
        if ps._CALL_POLICY.get() is not None:
            return bool(ps._call_state().PIPE_EXTRAP)
        if not bool(ps.PIPE_EXTRAP):
            return False
    return os.environ.get("SASS_SCHED_NO_PIPE_EXTRAPOLATION") != "1"


def _apply_pipe_extrap_env(
    policy_bytes: bytes, *, sched: Any = None, force_false: bool = False, override: Optional[bool] = None
) -> bytes:
    import sass_rw

    disable_extrap = force_false or not _pipe_extrap_enabled(sched, override=override)
    allow_guess = bool(sass_rw.guess_allowed())
    if not disable_extrap and not allow_guess:
        return policy_bytes
    obj = json.loads(policy_bytes)
    if disable_extrap:
        obj["pipe_extrapolation"] = False
    if allow_guess:
        obj["allow_guessed_rw"] = True
    return json.dumps(obj).encode()


def _preset_raw(spelling: str) -> tuple[str, bytes]:
    """(the Python scheduler mode whose tables it runs on, the raw Rust library policy JSON) for a preset."""
    low = spelling.strip().lower()
    if low in ("nvidia_compact", "nvidia_mimicry_compact", "mimicry_tight"):
        rc, out = _call(_library().sass_rs_policy_json, b"nvidia_compact")
        if rc != 0:
            raise ValueError(f"the Rust scheduler has no {spelling!r} preset: {out.decode(errors='replace')}")
        return "nvidia_mimicry", out
    sched = sched_presets.parse(spelling)
    if sched.options:
        raise ValueError(f"the Rust scheduler has no {sched.spelling!r} schedule: it composes no options")
    rc, out = _call(_library().sass_rs_policy_json, sched.preset.name.encode())
    if rc != 0:
        raise ValueError(f"the Rust scheduler has no {sched.preset.name!r} preset: {out.decode(errors='replace')}")
    return sched.engine, out


def check_preset(spelling: str) -> str:
    """Validate that `spelling` maps to a preset supported by `sched_rs` and return its engine name."""
    engine, _ = _preset_raw(spelling)
    return engine


def _preset(spelling: str) -> tuple[str, bytes]:
    """(the Python scheduler mode whose tables it runs on, the Rust library's policy JSON) for a preset."""
    engine, out = _preset_raw(spelling)
    return engine, _apply_pipe_extrap_env(out)


def _serialize_ctx_floors_coarse(ctx_floors: Any, arch: str, *, conservative: bool = False) -> dict[str, int]:
    """Serialize Layer-1 conservative fallback `ctx_floors` into Rust's per-root `u16` map."""
    if not conservative or not ctx_floors:
        return {}
    out: dict[str, int] = {}
    by_root: dict[str, list[tuple[int, int]]] = {}
    for k, v in ctx_floors.items():
        if not isinstance(k, tuple) or not k or k[0] != arch:
            continue
        if len(k) == 2 and isinstance(v, int) and 0 < v < 65536:
            out[str(k[1])] = int(v)
        elif len(k) >= 2 and isinstance(v, tuple) and len(v) >= 2 and isinstance(v[0], int) and 0 < v[0] < 65536:
            by_root.setdefault(str(k[1]), []).append((int(v[0]), int(v[1])))
    for root, entries in by_root.items():
        if root in out:
            continue
        sup = sorted(q for q, n in entries if n >= 20)
        vals = sup if sup else sorted(q for q, _ in entries)
        if vals:
            idx = min(len(vals) - 1, (len(vals) * 9) // 10)
            out[root] = max(1, min(15, vals[idx]))
    return out


def _serialize_mimicry_map(raw: Any) -> dict[str, int]:
    """Serialize a small Python mimicry pacing dict into Rust's `AHashMap<String, u8>`."""
    out: dict[str, int] = {}
    for k, v in (raw or {}).items():
        if isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 15:
            out[str(k)] = int(v)
    return out


_META_TABLE_KEYS = frozenset({
    "arch",
    "base",
    "pipe_pooled",
    "war_role_falls_def",
    "bundle_mode",
    "ctx_floors_coarse",
    "waw_law_own_forms",
    "full_raw_sampled",
    "strict_raw_sampled",
    "mimicry_fixed_stall",
    "mimicry_min_after",
    "mimicry_min_after_root",
    "mimicry_self_interval",
    "mimicry_issue_pair",
    "mimicry_pipe_interval",
    "pred_floors_path",
    "pred_floors_knobs",
    "pred_floors_sha256",
    "rw_rule_roots",
    "rw_rule_forms",
    "rw_synth_opcodes",
})


def _has_any_table_entry(layer: Optional[dict]) -> bool:
    while layer is not None:
        if any(v for k, v in layer.items() if k not in _META_TABLE_KEYS):
            return True
        layer = layer.get("base")
    return False


def _pred_floors_knobs() -> dict[str, Any]:
    """Current Layer-1 quantile-lift knobs matching `predict_stall.py::_quantile_lift`."""
    try:
        import stall_knobs
        return {
            "floor_minsup": int(stall_knobs.FLOOR_MINSUP),
            "lift_margin": int(stall_knobs.LIFT_MARGIN),
            "skip_dom_eps": str(stall_knobs.LIFT_POLICY) != "stock",
            "lift_dom_milli": int(round(float(stall_knobs.LIFT_DOM) * 1000)),
            "winq": bool(stall_knobs.WINQ),
        }
    except Exception:
        return {
            "floor_minsup": 5,
            "lift_margin": 0,
            "skip_dom_eps": True,
            "lift_dom_milli": 900,
            "winq": True,
        }


_PF_PRED13_0 = struct.Struct("<IIIIIHBBBI")
_PF_PRED13_1 = struct.Struct("<IIIIIHBBBIBBI")
_PF_CELL13_0 = struct.Struct("<IIIIIHBBI")
_PF_CELL13_1 = struct.Struct("<IIIIIHBBIBBI")
_PF_PRED11_0 = struct.Struct("<IIIIIBBBBI")
_PF_PRED11_1 = struct.Struct("<IIIIIBBBBIBBI")
_PF_CELL11_0 = struct.Struct("<IIIIIBBBI")
_PF_CELL11_1 = struct.Struct("<IIIIIBBBIBBI")
_PF_MID_0 = struct.Struct("<IIIBBBI")
_PF_MID_1 = struct.Struct("<IIIBBBIBBI")
_PF_COARSE_0 = struct.Struct("<IIBBBI")
_PF_COARSE_1 = struct.Struct("<IIBBBIBBI")


def _trio(v: int) -> int:
    return 1 if v == 0 else (2 if v == 1 else 0)


def _encode_flags13(k: tuple) -> int:
    f = (
        (1 if k[2] else 0)
        | (2 if k[3] else 0)
        | (4 if k[4] else 0)
        | (8 if k[5] else 0)
        | (16 if k[8] else 0)
        | ((1 if k[12] == 0 else (2 if k[12] == 1 else 0)) << 5)
    )
    yv = k[11]
    return (
        f
        | ((1 if yv[0] == 0 else (2 if yv[0] == 1 else 0)) << 7)
        | ((1 if yv[1] == 0 else (2 if yv[1] == 1 else 0)) << 9)
        | ((1 if yv[2] == 0 else (2 if yv[2] == 1 else 0)) << 11)
        | ((1 if yv[3] == 0 else (2 if yv[3] == 1 else 0)) << 13)
    )


def _encode_flags5(k: tuple) -> int:
    return (
        (1 if k[2] else 0)
        | (2 if k[3] else 0)
        | (4 if k[4] else 0)
        | (8 if k[5] else 0)
        | (16 if len(k) > 8 and k[8] else 0)
    )


def _write_pred_floors_bin(
    pf: dict[str, Any],
    arch: str,
    header_arch: Optional[str] = None,
    *,
    dest_dir: Optional[Path] = None,
    filename: str = "pred_floors.pfbin",
) -> tuple[Path, str]:
    """Serialize conservative `pred_floors` for ``arch`` into a `PFBIN002` file with header SHA-256."""
    if header_arch is not None:
        src_canon = arches.canonical_arch(arch, alias=True)
        hdr_canon = arches.canonical_arch(header_arch, alias=True)
        if not src_canon or not hdr_canon or src_canon != hdr_canon:
            raise ValueError(
                f"pred_floors table arch {arch!r} does not match header arch {header_arch!r}"
            )
    predq = [(k, p, v) for (k, p), v in (pf.get("predq") or {}).items()
             if isinstance(k, tuple) and len(k) >= 13 and k[0] == arch]
    cellq = [(k, v) for k, v in (pf.get("cellq") or {}).items()
             if isinstance(k, tuple) and len(k) >= 13 and k[0] == arch]
    pred11q = [(k, p, v) for (k, p), v in (pf.get("pred11q") or {}).items()
               if isinstance(k, tuple) and len(k) >= 11 and k[0] == arch]
    cell11q = [(k, v) for k, v in (pf.get("cell11q") or {}).items()
               if isinstance(k, tuple) and len(k) >= 11 and k[0] == arch]
    midq = [(k, v) for k, v in (pf.get("midq") or {}).items()
            if isinstance(k, tuple) and len(k) >= 9 and k[0] == arch]
    coarseq = [(k, v) for k, v in (pf.get("coarseq") or {}).items()
               if isinstance(k, tuple) and len(k) >= 7 and k[0] == arch]
    winmidq = [(k, v) for k, v in (pf.get("winmidq") or {}).items()
               if isinstance(k, tuple) and len(k) >= 9 and k[0] == arch]
    wincoarseq = [(k, v) for k, v in (pf.get("wincoarseq") or {}).items()
                  if isinstance(k, tuple) and len(k) >= 7 and k[0] == arch]

    str_to_id: dict[str, int] = {"BEG": 0, "END": 1}
    strings: list[str] = ["BEG", "END"]
    setdefault = str_to_id.setdefault

    def intern(s: str) -> int:
        sid = str_to_id.get(s)
        if sid is None:
            sid = len(strings)
            str_to_id[s] = sid
            strings.append(s)
        return sid

    for k, _, _ in predq:
        intern(k[1]); intern(k[6]); intern(k[7]); intern(k[9]); intern(k[10])
    for k, _ in cellq:
        intern(k[1]); intern(k[6]); intern(k[7]); intern(k[9]); intern(k[10])
    for k, _, _ in pred11q:
        intern(k[1]); intern(k[6]); intern(k[7]); intern(k[9]); intern(k[10])
    for k, _ in cell11q:
        intern(k[1]); intern(k[6]); intern(k[7]); intern(k[9]); intern(k[10])
    for k, _ in midq:
        intern(k[1]); intern(k[6]); intern(k[7])
    for k, _ in coarseq:
        intern(k[1]); intern(k[6])
    for k, _ in winmidq:
        intern(k[1]); intern(k[6]); intern(k[7])
    for k, _ in wincoarseq:
        intern(k[1]); intern(k[6])
    del setdefault

    p13_0, p13_1 = _PF_PRED13_0.pack, _PF_PRED13_1.pack
    c13_0, c13_1 = _PF_CELL13_0.pack, _PF_CELL13_1.pack
    p11_0, p11_1 = _PF_PRED11_0.pack, _PF_PRED11_1.pack
    c11_0, c11_1 = _PF_CELL11_0.pack, _PF_CELL11_1.pack
    m0, m1 = _PF_MID_0.pack, _PF_MID_1.pack
    g0, g1 = _PF_COARSE_0.pack, _PF_COARSE_1.pack
    enc13, enc5 = _encode_flags13, _encode_flags5
    sid_map = str_to_id
    u32_pack = struct.Struct("<I").pack
    u16_pack = struct.Struct("<H").pack

    hdr_arch_bytes = (header_arch or arch).encode("utf-8")
    hdr_prefix = b"PFBIN002" + u16_pack(len(hdr_arch_bytes)) + hdr_arch_bytes
    h = hashlib.sha256(hdr_prefix)

    if dest_dir is not None:
        out_file = Path(dest_dir) / filename
        name = str(out_file)
        stream = open(out_file, "wb", buffering=1 << 20)
    else:
        fd, name = tempfile.mkstemp(prefix=f"sched_rs_{arch}_pf_", suffix=".pfbin")
        stream = os.fdopen(fd, "wb", buffering=1 << 20)
    with stream as f:
        f.write(hdr_prefix)
        digest_pos = f.tell()
        f.write(b"\0" * 32)

        def write_chunk(chunk: bytes) -> None:
            h.update(chunk)
            f.write(chunk)

        write_chunk(u32_pack(len(strings)))
        write_chunk(b"".join(u16_pack(len(raw)) + raw for raw in (s.encode("utf-8") for s in strings)))

        write_chunk(u32_pack(len(predq)))
        write_chunk(b"".join(
            p13_1(sid_map[k[1]], sid_map[k[6]], sid_map[k[7]], sid_map[k[9]], sid_map[k[10]], enc13(k), pred & 0xFF, 1, v[0] & 0xFF, v[1], v[2] & 0xFF, v[3] & 0xFF, v[4])
            if len(v) >= 5 else
            p13_0(sid_map[k[1]], sid_map[k[6]], sid_map[k[7]], sid_map[k[9]], sid_map[k[10]], enc13(k), pred & 0xFF, 0, v[0] & 0xFF, v[1])
            for k, pred, v in predq
        ))

        write_chunk(u32_pack(len(cellq)))
        write_chunk(b"".join(
            c13_1(sid_map[k[1]], sid_map[k[6]], sid_map[k[7]], sid_map[k[9]], sid_map[k[10]], enc13(k), 1, v[0] & 0xFF, v[1], v[2] & 0xFF, v[3] & 0xFF, v[4])
            if len(v) >= 5 else
            c13_0(sid_map[k[1]], sid_map[k[6]], sid_map[k[7]], sid_map[k[9]], sid_map[k[10]], enc13(k), 0, v[0] & 0xFF, v[1])
            for k, v in cellq
        ))

        write_chunk(u32_pack(len(pred11q)))
        write_chunk(b"".join(
            p11_1(sid_map[k[1]], sid_map[k[6]], sid_map[k[7]], sid_map[k[9]], sid_map[k[10]], enc5(k), pred & 0xFF, 1, v[0] & 0xFF, v[1], v[2] & 0xFF, v[3] & 0xFF, v[4])
            if len(v) >= 5 else
            p11_0(sid_map[k[1]], sid_map[k[6]], sid_map[k[7]], sid_map[k[9]], sid_map[k[10]], enc5(k), pred & 0xFF, 0, v[0] & 0xFF, v[1])
            for k, pred, v in pred11q
        ))

        write_chunk(u32_pack(len(cell11q)))
        write_chunk(b"".join(
            c11_1(sid_map[k[1]], sid_map[k[6]], sid_map[k[7]], sid_map[k[9]], sid_map[k[10]], enc5(k), 1, v[0] & 0xFF, v[1], v[2] & 0xFF, v[3] & 0xFF, v[4])
            if len(v) >= 5 else
            c11_0(sid_map[k[1]], sid_map[k[6]], sid_map[k[7]], sid_map[k[9]], sid_map[k[10]], enc5(k), 0, v[0] & 0xFF, v[1])
            for k, v in cell11q
        ))

        for grp in (midq,):
            write_chunk(u32_pack(len(grp)))
            write_chunk(b"".join(
                m1(sid_map[k[1]], sid_map[k[6]], sid_map[k[7]], enc5(k), 1, v[0] & 0xFF, v[1], v[2] & 0xFF, v[3] & 0xFF, v[4])
                if len(v) >= 5 else
                m0(sid_map[k[1]], sid_map[k[6]], sid_map[k[7]], enc5(k), 0, v[0] & 0xFF, v[1])
                for k, v in grp
            ))

        write_chunk(u32_pack(len(coarseq)))
        write_chunk(b"".join(
            g1(sid_map[k[1]], sid_map[k[6]], enc5(k) & 0x0F, 1, v[0] & 0xFF, v[1], v[2] & 0xFF, v[3] & 0xFF, v[4])
            if len(v) >= 5 else
            g0(sid_map[k[1]], sid_map[k[6]], enc5(k) & 0x0F, 0, v[0] & 0xFF, v[1])
            for k, v in coarseq
        ))

        write_chunk(u32_pack(len(winmidq)))
        write_chunk(b"".join(
            m1(sid_map[k[1]], sid_map[k[6]], sid_map[k[7]], enc5(k), 1, v[0] & 0xFF, v[1], v[2] & 0xFF, v[3] & 0xFF, v[4])
            if len(v) >= 5 else
            m0(sid_map[k[1]], sid_map[k[6]], sid_map[k[7]], enc5(k), 0, v[0] & 0xFF, v[1])
            for k, v in winmidq
        ))

        write_chunk(u32_pack(len(wincoarseq)))
        write_chunk(b"".join(
            g1(sid_map[k[1]], sid_map[k[6]], enc5(k) & 0x0F, 1, v[0] & 0xFF, v[1], v[2] & 0xFF, v[3] & 0xFF, v[4])
            if len(v) >= 5 else
            g0(sid_map[k[1]], sid_map[k[6]], enc5(k) & 0x0F, 0, v[0] & 0xFF, v[1])
            for k, v in wincoarseq
        ))

        digest = h.digest()
        f.seek(digest_pos)
        f.write(digest)
    return Path(name), digest.hex()


def _table_arch(tbl: Any, req_arch: str, schema_arch: str, *, what: str) -> str:
    """Validate that a scheduler table's ``.arch`` matches ``schema_arch`` (or an allowed alias of it)."""
    from sass_sched import loader
    raw = getattr(tbl, "arch", None)
    if raw is None:
        return req_arch
    if not isinstance(raw, str) or arches.canonical_arch(raw, alias=True) != schema_arch:
        raise loader.Unavailable(
            f"the {what} arch {raw!r} is not {schema_arch!r} or an allowed alias of it (requested {req_arch!r})"
        )
    return raw


def rust_tables(sched, arch: str, engine: str) -> dict:
    """A Python scheduler's pair-floor tables for ``arch``, in the Rust bundle's JSON form, with the WAW law's
    own forms on every layer, `ctx_floors_coarse`, `bundle_mode`, mimicry seeding tables, and the roots sass_rw
    has an analytic read-write rule for (`rw_rule_roots`). Tables that hold
    no entry for ``arch`` are refused, because Rust would read them as no mined floors at all.

    floor_queries.war_read_roles gives a reader its role only while the top layer's definition is current, and
    only for a reader some top-layer key names (_war_role_keys: five strings with a register bank, whatever the
    row's numbers), so a lower layer's falls go out only for those readers. Rust gives every reader its role,
    and would otherwise lower a WAR floor through a lower layer's fall that Python never applies."""
    from sass_sched import loader
    req_arch = arches.canonical_arch(arch, alias=False, error=ValueError)
    schema_arch = arches.canonical_arch(req_arch, alias=True, error=ValueError)
    floors = getattr(sched._tbl, "pair_floors", None)
    # Only the exact engine schedules with no pair-floor chain of its own; any other engine
    # without one keeps main's refusal rather than borrowing a verify chain cached on the scheduler.
    if floors is None and engine == "exact" and hasattr(sched, "_verify_chain"):
        try:
            floors = sched._verify_chain()
        except (FileNotFoundError, OSError, RuntimeError, AttributeError) as e:
            raise loader.Unavailable(
                f"the {req_arch} {engine} scheduler has no verify floor chain for the Rust scheduler: {e}"
            ) from None
    if floors is None or not hasattr(floors, "full"):
        raise loader.Unavailable(f"the {req_arch} {engine} scheduler has no pair-floor tables to give the Rust one")
    tbl_arch = _table_arch(sched._tbl, req_arch, schema_arch, what=f"{req_arch} {engine} scheduler's _tbl")
    raw_counts = (getattr(floors, "full_n", None) or {}).get("raw")
    if raw_counts is None:
        raw_counts = (((getattr(getattr(sched, "_tbl", None), "floors_full", None) or {}).get("_meta") or {}).get("n") or {}).get("raw")
    # the numbers under the table's own spelling, which Python's floor chain reads, and NVIDIA's support under the
    # canonical arch, which hardware_timing.HardwareTiming.nvidia reads
    tables = pair_floors_json(floors, tbl_arch, full_raw_counts=raw_counts, sampled_arch=schema_arch)
    if not _has_any_table_entry(tables):
        raise loader.Unavailable(f"the {req_arch} {engine} scheduler's pair-floor tables hold no entry for {tbl_arch}")
    tables["ctx_floors_coarse"] = _serialize_ctx_floors_coarse(
        getattr(sched._tbl, "ctx_floors", None), tbl_arch,
        conservative=bool(getattr(sched._tbl, "conservative", False)),
    )
    tables["bundle_mode"] = getattr(sched, "mode", None)
    tbl_joint = getattr(sched, "_tbl_joint", None) or sched._tbl
    if tbl_joint is not sched._tbl:
        _table_arch(tbl_joint, req_arch, schema_arch, what=f"{req_arch} {engine} scheduler's _tbl_joint")
    tables["mimicry_fixed_stall"] = _serialize_mimicry_map(getattr(tbl_joint, "fixed_stall", None))
    tables["mimicry_min_after"] = _serialize_mimicry_map(getattr(tbl_joint, "min_after", None))
    tables["mimicry_min_after_root"] = _serialize_mimicry_map(getattr(tbl_joint, "min_after_root", None))
    tables["mimicry_self_interval"] = _serialize_mimicry_map(getattr(tbl_joint, "self_interval", None))
    tables["mimicry_issue_pair"] = _serialize_mimicry_map(getattr(tbl_joint, "issue_pair", None))
    tables["mimicry_pipe_interval"] = _serialize_mimicry_map(getattr(tbl_joint, "pipe_interval", None))
    tables["rw_synth_opcodes"] = _rw_synth_opcodes(req_arch)
    own_forms = _waw_law_own_forms(schema_arch)
    named = {k[1] for k in (getattr(floors, "war_role_falls", None) or {})
             if isinstance(k, tuple) and len(k) == 5 and k[0] == tbl_arch and all(type(x) is str for x in k)
             and k[3] in ("P", "UP", "R", "UR")} if tables["war_role_falls_def"] else set()
    layer = tables
    while layer is not None:               # Python's law reads one table for every chain
        layer["arch"] = schema_arch
        layer["waw_law_own_forms"] = own_forms
        if layer is not tables:
            layer["war_role_falls"] = {k: v for k, v in layer["war_role_falls"].items() if k.split("|", 1)[0] in named}
        layer = layer["base"]
    # sass_rw calls a register read-write set a guess, and refuses it, only when no attested form, corpus row or
    # analytic rule backs it. Rust's annotations tell it the first two, and these roots the third.
    import sass_rw
    tables["rw_rule_roots"] = sorted(sass_rw.RULES)
    tables["rw_rule_forms"] = _rw_rule_forms(sched)
    return tables


def _rw_rule_forms(sched) -> Optional[list[str]]:
    """The sorted `opc|shape|ntoks|posset` forms of the roots with an analytic read-write rule (sass_rw.RULES) that
    sass_rw.classify's synth or learned tier answers before the rule runs, from the tiers ``sched`` loaded, or None
    when it holds none. A rule root's form its rule does not cover is a guess, and refused, unless one of these
    answers it. For a rule root, a spec answers a form when it names exactly the form's register tokens, each
    with a nonzero width, and the synth tier's spec for the form, where it has one, decides alone. Roots whose rule
    runs before the tiers (sass_rw._SYNTH_OVERLAY) are left out, because their rule decides."""
    import sass_rw
    resources = getattr(sched, "_resources", None)
    state = getattr(resources[0], "_state", None) if resources else None
    if state is None:
        return None

    def rule_root(key):  # (root, mods) of a key whose root has a rule the tiers can answer for, else None
        root, *mods = key.split("|", 1)[0].split(".")
        return (root, mods) if root in sass_rw.RULES and root not in sass_rw._SYNTH_OVERLAY else None

    def posset_served(spec):  # the posset a rule root's spec answers, or None when a named token has no width
        named = {(e["op"], e["sub"]) for e in spec}
        if named != {(e["op"], e["sub"]) for e in spec if e["w_w"] or e["w_r"]}:
            return None
        return ",".join(f"{op}.{sub}" for op, sub in sorted(named))

    forms = set()
    synth_answers = {}                     # key -> the possets the synth tier holds a spec for
    for key in state.SYNTH:
        rm = rule_root(key)
        if rm is None or sass_rw._synth_skipped(*rm):
            continue
        synth_answers[key] = set(state.SYNTH[key])
        forms.update(f"{key}|{posset}" for posset, spec in state.SYNTH[key].items() if posset_served(spec) == posset)
    for key, spec in state.LEARNED.items():
        rm = rule_root(key)
        if rm is None or rm[0] in sass_rw.LEARNED_SKIP:
            continue
        posset = posset_served(spec)
        if posset is not None and posset not in synth_answers.get(key, ()):
            forms.add(f"{key}|{posset}")
    return sorted(forms)


def _waw_law_own_forms(arch: str) -> Optional[list[str]]:
    """The spellings between which the fixed-latency WAW law may lower on ``arch``, sorted, or None where
    it holds for every spelling. They come from stall_laws.WAW_LAW_OWN_FORMS when it is set, and else from
    the timing law's OWN_EXACT_FORMS, as stall_laws._waw_law_latency reads them. Rust reads a missing or
    null field as "every spelling", so a table that cannot be read is an error here, never None."""
    import stall_laws
    table = stall_laws.WAW_LAW_OWN_FORMS
    if table is None:
        table = getattr(stall_laws._timing_resolve(), "OWN_EXACT_FORMS", None)
    if not isinstance(table, dict):
        raise RuntimeError("the fixed-latency WAW law has no own-forms table to give the Rust scheduler "
                           f"(stall_laws.WAW_LAW_OWN_FORMS, else the timing law's OWN_EXACT_FORMS): {table!r}")
    own = table.get(arch)
    return None if own is None else sorted(own)


_RW_SYNTH_OPCODES: dict = {}


def _rw_synth_opcodes(arch: str) -> Optional[dict[str, list[str]]]:
    """Per variant key, the sorted `opc|shape|ntoks|posset` forms the read-write oracle probed for that variant and
    sass_rw's synth tier answers, from the rw_synth artifact sass_sched loads for ``arch`` (rw_synth_path), or None
    when it loads none. The tier answers a form only for its exact key and the positions of its register tokens
    (sass_rw.classify's `posset`), so Rust attests these forms of a synth-only variant whose probed forms all share
    one shape. A root whose rule runs before that tier (sass_rw._synth_skipped and _SYNTH_OVERLAY) is left
    out, because its rule, not the oracle, decides whether the form is a guess."""
    from sass_sched.api import rw_synth_path
    import input_identity
    path = rw_synth_path(arch)
    if path is None:
        return None
    return input_identity.cached(_RW_SYNTH_OPCODES, path, lambda data: _probed_opcodes(str(path), data))


def _probed_opcodes(path: str, data: bytes) -> dict[str, list[str]]:
    """_rw_synth_opcodes of one artifact's bytes: for each `vk_keys` entry's full `opc|shape|ntoks` keys in
    `key_list`, one `key|posset` form per posset of the key's `specs` entry that sass_rw.classify
    serves. A key `specs` does not hold answers nothing."""
    import gzip
    import re
    import sass_rw
    text = (gzip.decompress(data) if path.endswith(".gz") else data).decode()
    decoder = json.JSONDecoder()

    def member(name: str) -> Any:
        # Only the artifact's top-level object has a member of this name, and a JSON string escapes every quote, so
        # the first `"name":` in the text is that member. Reading it alone skips `specs`, ten times the memory.
        found = re.search(r'"%s"\s*:\s*' % name, text)
        return decoder.raw_decode(text, found.end())[0] if found else None

    key_list = member("key_list") or []
    vk_keys = {}
    for vk, indices in (member("vk_keys") or {}).items():
        keys = set()
        for i in indices:
            key = key_list[i]
            opcode = key.split("|", 1)[0]
            root, *mods = opcode.split(".")
            if not sass_rw._synth_skipped(root, mods) and root not in sass_rw._SYNTH_OVERLAY:
                keys.add(key)
        vk_keys[vk] = keys
    forms = _served_forms(text, decoder, set().union(*vk_keys.values()))
    out = {}
    for vk, keys in vk_keys.items():
        served = sorted(f for key in keys for f in forms.get(key, ()))
        if served:
            out[vk] = served
    return out


def _served_forms(text: str, decoder: json.JSONDecoder, keys: set[str]) -> dict[str, list[str]]:
    """For each of ``keys`` the rw_synth artifact ``text`` holds in `specs`, its `key|posset` forms whose spec
    sass_rw.classify serves for every token: the spec names exactly the posset's tokens (a root with a rule else
    takes the rule, any other root's stray name is a guess), and each with a nonzero read or write width (a
    zero-width entry leaves its token uncovered, which is a guess). `specs` is read one key at a time, so the table,
    ten times the memory of the rest, is never held whole."""
    import re
    import sass_rw
    found = re.search(r'"specs"\s*:\s*\{', text)
    if not found or not keys:
        return {}
    space = re.compile(r"\s*")
    out = {}
    at = found.end()
    while True:
        at = space.match(text, at).end()
        if text[at] == "}":
            return out
        key, at = decoder.raw_decode(text, at)
        at = space.match(text, at).end() + 1        # the colon
        value, at = decoder.raw_decode(text, space.match(text, at).end())
        at = space.match(text, at).end()
        if text[at] == ",":
            at += 1
        if key not in keys:
            continue
        for posset, spec in sass_rw._synth_keys({key: value})[key].items():
            toks = {tuple(int(x) for x in p.split(".")) for p in posset.split(",") if p}
            named = {(e["op"], e["sub"]) for e in spec}
            covered = {(e["op"], e["sub"]) for e in spec if e["w_w"] or e["w_r"]}
            if named == toks == covered:
                out.setdefault(key, []).append(f"{key}|{posset}")


def _missing(sent: dict, loaded: Optional[dict]) -> list[str]:
    """The fields that differ between what the bridge sent and what Rust loaded: a table (a dict or a list)
    whose entry count differs, or any other field that is not equal. Rust reads a table it has no name for
    as an empty one and any other field as null, so a name the two sides spell differently shows up here."""
    if loaded is None:
        return ["all of them"]
    out = []
    for k in sorted(set(sent) | set(loaded)):
        if k in ("arch", "base"):
            continue
        mine, got = sent.get(k), loaded.get(k)
        if isinstance(got, (dict, list)):
            if (mine is not None and not isinstance(mine, (dict, list))) or len(mine or ()) != len(got):
                out.append(k)
        elif mine != got:
            out.append(k)
    if (sent.get("base") is None) != (loaded.get("base") is None):
        out.append("base")
    elif sent.get("base") is not None:
        out += [f"base.{k}" for k in _missing(sent["base"], loaded["base"])]
    return out


def _canon_value(val: Any) -> Any:
    if isinstance(val, dict):
        return {k: _canon_value(val[k]) for k in sorted(val)}
    if isinstance(val, list):
        if all(isinstance(x, str) for x in val):
            return sorted(val)
        return [_canon_value(x) for x in val]
    return val


def _field_digest(val: Any) -> str:
    payload = json.dumps(_canon_value(val), separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _cache_signature(sent: dict) -> dict[str, Any]:
    """Canonical digest + length summary of ``sent`` for verifying cached loads against `sass_rs_ctx_tables_json`."""
    out: dict[str, Any] = {}
    for k, v in sent.items():
        if k in ("arch", "base"):
            continue
        out[k] = ["sha256", len(v), _field_digest(v)] if isinstance(v, (dict, list)) else ["val", v]
    out["base"] = _cache_signature(sent["base"]) if sent.get("base") is not None else None
    return out


def _missing_from_signature(sig: Optional[dict[str, Any]], loaded: Optional[dict]) -> list[str]:
    """Compare cached ``_cache_signature`` (length + canonical SHA-256) against `sass_rs_ctx_tables_json`."""
    if loaded is None or not isinstance(sig, dict):
        return ["all of them"]
    out = []
    for k in sorted(set(sig) | set(loaded)):
        if k in ("arch", "base"):
            continue
        mine = sig.get(k)
        got = loaded.get(k)
        if isinstance(got, (dict, list)):
            if isinstance(mine, (list, tuple)) and len(mine) == 3 and mine[0] == "sha256":
                if mine[1] != len(got) or mine[2] != _field_digest(got):
                    out.append(k)
            elif mine is None or list(mine) == ["val", None]:
                if len(got) != 0:
                    out.append(k)
            else:
                out.append(k)
        elif mine is None:
            if got is not None:
                out.append(k)
        elif not (isinstance(mine, (list, tuple)) and len(mine) == 2 and mine[0] == "val" and mine[1] == got):
            out.append(k)
    if (sig.get("base") is None) != (loaded.get("base") is None):
        out.append("base")
    elif sig.get("base") is not None:
        out += [f"base.{k}" for k in _missing_from_signature(sig["base"], loaded["base"])]
    return out


_TABLE_CODE_RELPATHS = (
    "sched_rs_bridge.py",
    "sass_sched/api.py",
    "sass_sched/loader.py",
    "sass_sched/rs_backend.py",
    "sass_sched/partial.py",
    "sass_sched/results.py",
    "predict_stall.py",
    "floor_queries.py",
    "stall_laws.py",
    "stall_knobs.py",
    "sass_rw.py",
    "sass_rw_roles.py",
    "analyze_deps.py",
    "artifact_io.py",
    "hardware_timing.py",
    "unsafe_rows.py",
)


_REQUIRED_SCHEMA_FILES = ("schema.json", "rw_annotations.json", "pipes.json")


def _schema_files_present(schema_arch: str) -> bool:
    root = ISA / "schemas" / schema_arch
    return all((root / name).is_file() for name in _REQUIRED_SCHEMA_FILES)


def _require_schema_files(schema_arch: str) -> None:
    root = ISA / "schemas" / schema_arch
    for name in _REQUIRED_SCHEMA_FILES:
        p = root / name
        if not p.is_file():
            raise FileNotFoundError(f"the Rust scheduler's schema file {p} is missing")


def _schema_files(schema_arch: str) -> list[Path]:
    root = ISA / "schemas" / schema_arch
    found = {p for p in root.rglob("*") if p.is_file()} if root.is_dir() else set()
    found.update(root / name for name in _REQUIRED_SCHEMA_FILES)
    return sorted(found)


def _schema_guard_paths(schema_arch: str) -> list[Path]:
    return [ISA / "schemas" / schema_arch, *_schema_files(schema_arch)]


def _schema_stamp(schema_arch: str) -> list[tuple[str, Optional[str]]]:
    root = ISA / "schemas" / schema_arch
    return [
        (p.relative_to(root).as_posix(), identity.digest(p) if p.is_file() else None)
        for p in _schema_files(schema_arch)
    ]


def _table_code_files() -> list[Path]:
    base = Path(__file__).resolve().parent
    return [base / rel for rel in _TABLE_CODE_RELPATHS if (base / rel).is_file()]


def _table_code_stamp() -> list[tuple[str, str]]:
    base = Path(__file__).resolve().parent
    return [(p.relative_to(base).as_posix(), identity.digest(p)) for p in _table_code_files()]


def _open_confined_dir(d: Path) -> int:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(d, flags)
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.ENOTDIR):
            raise OSError(f"cache directory {d} must be a non-symlink directory") from exc
        raise
    try:
        if not stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError(f"cache directory {d} must be a non-symlink directory")
    except Exception:
        os.close(fd)
        raise
    return fd


def _open_confined_file(dir_fd: int, name: str) -> int:
    if not isinstance(name, str) or name in ("", ".", "..") or Path(name).parts != (name,):
        raise ValueError(f"cached bundle filename {name!r} must be a bare filename")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(name, flags, dir_fd=dir_fd)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise OSError(f"cache entry {name} must be a regular non-symlink file") from exc
        raise
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError(f"cache entry {name} must be a regular non-symlink file")
    except Exception:
        os.close(fd)
        raise
    return fd


def _read_confined_bytes(dir_fd: int, name: str) -> bytes:
    with os.fdopen(_open_confined_file(dir_fd, name), "rb") as f:
        return f.read()


def _pfbin_content_sha256_fd(fd: int) -> str:
    """Compute SHA-256 of PFBIN002 content (header prefix + payload, skipping the 32-byte embedded digest)."""
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        raise OSError("cache sidecar must be a regular non-symlink file")
    with os.fdopen(fd, "rb", buffering=1 << 20) as f:
        prefix = f.read(10)
        if len(prefix) != 10 or prefix[:8] != b"PFBIN002":
            raise ValueError("bad PFBIN002 header in cached sidecar")
        arch_len, = struct.unpack("<H", prefix[8:10])
        if arch_len == 0 or arch_len > 64:
            raise ValueError(f"invalid PFBIN002 arch length {arch_len}")
        arch_bytes = f.read(arch_len)
        if len(arch_bytes) != arch_len:
            raise ValueError("truncated PFBIN002 arch header")
        header_digest = f.read(32)
        if len(header_digest) != 32:
            raise ValueError("truncated PFBIN002 embedded digest")
        h = hashlib.sha256(prefix + arch_bytes)
        while chunk := f.read(1 << 20):
            h.update(chunk)
    digest = h.digest()
    if digest != header_digest:
        raise ValueError("PFBIN002 embedded digest mismatch")
    return digest.hex()


def _pfbin_content_sha256(path: Path, root_dir: Optional[Path] = None) -> str:
    """Open PFBIN002 sidecar with `O_NOFOLLOW` and return verified content SHA-256 hex digest."""
    if root_dir is not None:
        dir_fd = _open_confined_dir(root_dir)
        try:
            fd = _open_confined_file(dir_fd, path.name)
        finally:
            os.close(dir_fd)
    else:
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(path, flags)
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise OSError(f"cache entry {path} must be a regular non-symlink file") from exc
            raise
    return _pfbin_content_sha256_fd(fd)


def _assert_confined_dir(d: Path) -> None:
    if d.is_symlink() or (d.exists() and not d.is_dir()):
        raise OSError(f"cache directory {d} must be a non-symlink directory")


def _validate_bundle_sidecars(doc: dict[str, Any], root_dir: Path | int) -> None:
    owns_fd = not isinstance(root_dir, int)
    dir_fd = _open_confined_dir(root_dir) if owns_fd else root_dir
    try:
        layer: Any = doc
        while isinstance(layer, dict):
            pf_path = layer.get("pred_floors_path")
            pf_sha = layer.get("pred_floors_sha256")
            if pf_path is None:
                if pf_sha is not None:
                    raise ValueError("cached bundle layer carries pred_floors_sha256 without pred_floors_path")
            else:
                if not isinstance(pf_path, str):
                    raise ValueError("cached bundle pred_floors_path must be a string")
                fd = _open_confined_file(dir_fd, pf_path)
                got_sha = _pfbin_content_sha256_fd(fd)
                if pf_sha is not None and got_sha != pf_sha:
                    raise ValueError(f"cached sidecar {pf_path} digest mismatch")
            layer = layer.get("base")
    finally:
        if owns_fd:
            os.close(dir_fd)


def _unpatched_export_hooks(loader_mod: Any) -> bool:
    """True only when neither `loader.load` nor `pair_floors_json` has been monkeypatched by a test."""
    load_fn = getattr(loader_mod, "load", None)
    return (
        getattr(load_fn, "__module__", None) == "sass_sched.loader"
        and getattr(load_fn, "__name__", None) == "load"
        and pair_floors_json is _REAL_PAIR_FLOORS_JSON
    )


def _require_static_timing_files() -> None:
    for p in (LAW, SILICON_RULES, CONTRACT_POSITIONS):
        if not p.is_file():
            raise FileNotFoundError(f"the Rust scheduler's timing file {p} is missing")


def _static_timing_digests() -> tuple[Any, ...]:
    """Digests for all static timing rule files read by `sass-timing-db` (`identical.json` optional)."""
    return (
        identity.digest(LAW),
        identity.digest(IDENTICAL) if IDENTICAL.is_file() else None,
        identity.digest(SILICON_RULES),
        identity.digest(CONTRACT_POSITIONS),
    )


def _guarded_files(eff_bundle: Any, req_arch: str, schema_arch: str) -> list[str]:
    """Every input/slice/static/schema/code path watched for native context invalidation."""
    from sass_sched import api as sched_api, loader
    import floor_shards

    out: list[str] = []
    has_pf_attrs = hasattr(eff_bundle, "pred_floors") and hasattr(eff_bundle, "pred_floors_joint")
    for a in dict.fromkeys((req_arch, schema_arch)):
        for p in loader.bundle_inputs(eff_bundle, a):
            if p is None:
                continue
            p_s = os.path.abspath(os.path.expanduser(os.fspath(p)))
            if has_pf_attrs and sched_api.is_prediction_floor(eff_bundle, p):
                out.extend(floor_shards.slice_guard_paths(p_s, a))
            else:
                out.append(p_s)
                zst = f"{p_s}.zst"
                if os.path.lexists(zst):
                    out.append(zst)
    for p in (LAW.parent, LAW, IDENTICAL, SILICON_RULES, CONTRACT_POSITIONS, *_schema_guard_paths(schema_arch), *_table_code_files()):
        out.append(str(p))
    return list(dict.fromkeys(out))


def _rooted(value: Any) -> Any:
    """``value`` with each absolute path in it written by artifact_io.rooted_path, through tuples and lists, so a
    key that names the bundle by path is the same under every root that reaches it: a self-host bake writes under
    KG_HOME/releases/<id>/sched and the serve reads through KG_HOME/current/sched (Python's fast-load keys do the
    same, artifact_io.env_knobs)."""
    import artifact_io

    if isinstance(value, str):
        return artifact_io.rooted_path(value) if os.path.isabs(value) else value
    if isinstance(value, (tuple, list)):
        return [_rooted(v) for v in value]
    return value


def _disk_cache_spec(
    req_arch: str,
    schema_arch: str,
    engine: str,
    want_pf: bool,
    *,
    data_dir: Optional[str] = None,
    bundle: Optional[Any] = None,
) -> Optional[tuple[Optional[Path], str, list[str], Any]]:
    """Return ``(cache_dir_or_None, key_hex, guarded_files, guard_before)`` or None."""
    from sass_sched import api as sched_api, loader
    import artifact_io
    import input_identity
    import sass_rw
    import stall_laws

    eff_bundle = bundle if bundle is not None else (sched_api.ArtifactBundle(data_dir=data_dir) if data_dir else sched_api.ArtifactBundle())
    if loader.bundle_problem(eff_bundle.data_dir, want_verify=(engine != "exact")) is not None:
        return None
    _require_static_timing_files()
    cache_dir = (
        Path(artifact_io.fastload_dir(eff_bundle.data_dir)) / "sched_rs"
        if artifact_io.fastload_enabled()
        else None
    )
    guarded = _guarded_files(eff_bundle, req_arch, schema_arch)
    guard_before = input_identity.guard(guarded)
    try:
        file_stamp = tuple(loader.bundle_stamp(eff_bundle, a) for a in dict.fromkeys((req_arch, schema_arch)))
        static_digests = list(_static_timing_digests())
        schema_stamp = _schema_stamp(schema_arch)
        code_stamp = _table_code_stamp()
    except OSError:
        return None
    own_forms = _waw_law_own_forms(schema_arch)
    payload = {
        "v": _BUNDLE_CACHE_VERSION,
        "abi": ABI_VERSION,
        "req_arch": req_arch,
        "schema_arch": schema_arch,
        "engine": engine,
        "want_pf": want_pf,
        "overrides": bool(getattr(eff_bundle, "overrides", True)),
        "loader_key": _rooted(loader.key(req_arch, engine, eff_bundle.data_dir)),
        "loader_stamp": _rooted(file_stamp),
        "static_digests": static_digests,
        "schema_stamp": schema_stamp,
        "code_stamp": code_stamp,
        "pf_knobs": _pred_floors_knobs() if want_pf else None,
        "own_forms": own_forms,
        "rule_roots": sorted(sass_rw.RULES),
        "waw_law_ver": getattr(stall_laws, "LAW_VERSION", None),
        "sched_mode": None,
    }
    key = hashlib.sha256(json.dumps(payload, sort_keys=True, default=repr).encode()).hexdigest()[:32]
    return cache_dir, key, guarded, guard_before


def _copy_file_atomic(src: Path, dest: Path) -> None:
    with open(src, "rb") as src_f, core_io.atomic_open(dest, mkdir=True, fsync=False) as dst_f:
        shutil.copyfileobj(src_f, dst_f)


def _cached_entry(cache_dir: Path, cache_key: str) -> tuple[dict, bytes, dict]:
    """``(meta, the tables' JSON bytes, the tables parsed)`` of the fast-load entry ``cache_key`` in
    ``cache_dir``, as a load takes it. It raises unless the entry is whole and serves this process:
    its meta names this key and the JSON's hash, its sidecar files are in place, and the code that
    exported it is the code this process would export with."""
    import artifact_io

    dir_fd = _open_confined_dir(cache_dir)
    try:
        meta_bytes = _read_confined_bytes(dir_fd, f"{cache_key}.meta.json")
        json_bytes = _read_confined_bytes(dir_fd, f"{cache_key}.json")
        meta = json.loads(meta_bytes.decode("utf-8"))
        if (
            not isinstance(meta, dict)
            or meta.get("v") != _BUNDLE_CACHE_VERSION
            or meta.get("cache_key") != cache_key
            or hashlib.sha256(json_bytes).hexdigest() != meta.get("json_sha256")
        ):
            raise RuntimeError("cached metadata mismatch")
        # The key names only some of the modules an export runs, so the entry also records all the
        # code that exported it, and serves only while that code is the code this process would
        # export with (as Python's own fast-load does).
        if not artifact_io.fastload_code_maps(str(cache_dir)).holds(meta.get("code")):
            raise RuntimeError("cached tables were exported by other code")
        parsed_doc = json.loads(json_bytes)
        _validate_bundle_sidecars(parsed_doc, dir_fd)
    finally:
        os.close(dir_fd)
    return meta, json_bytes, parsed_doc


def _create_rust_ctx(
    lib: ctypes.CDLL,
    schema_arch: str,
    tables_path: Optional[Path],
    *,
    bundle_bytes: Optional[bytes] = None,
    bundle_dir: Optional[Path] = None,
) -> int:
    err, err_len = ctypes.c_void_p(), ctypes.c_size_t()
    base_paths = [ISA / "schemas" / schema_arch, LAW, SILICON_RULES, CONTRACT_POSITIONS]
    base_args = [str(p).encode() if p else b"" for p in base_paths]
    new_bytes_fn = getattr(lib, "sass_rs_ctx_new_with_bundle_bytes", None)
    if bundle_bytes is not None and new_bytes_fn is not None:
        raw_buf = ctypes.create_string_buffer(bundle_bytes, len(bundle_bytes)) if bundle_bytes else None
        raw_ptr = ctypes.cast(raw_buf, ctypes.c_void_p) if raw_buf is not None else None
        dir_b = str(bundle_dir).encode() if bundle_dir is not None else b""
        ctx = new_bytes_fn(
            schema_arch.encode(),
            *base_args,
            raw_ptr,
            len(bundle_bytes),
            dir_b,
            b"",
            ctypes.byref(err),
            ctypes.byref(err_len),
        )
    else:
        ctx = lib.sass_rs_ctx_new_v2(
            schema_arch.encode(),
            *base_args,
            str(tables_path).encode() if tables_path else b"",
            b"",
            ctypes.byref(err),
            ctypes.byref(err_len),
        )
    if not ctx:
        msg = ctypes.string_at(err.value, err_len.value).decode(errors="replace") if err.value else ""
        if err.value:
            lib.sass_rs_free_bytes(err, err_len.value)
        raise RuntimeError(f"the Rust scheduler's {schema_arch} context did not load: {msg}")
    return ctx


def _owned_context(lib: ctypes.CDLL, *args, **kwargs) -> ctypes.c_void_p:
    """Give the cache and each call the same owning pointer, including during validation.

    A native call can release the GIL while another thread replaces the cache
    entry. Rewrapping the address on a hit would lose the caller's reference.
    """
    address = _create_rust_ctx(lib, *args, **kwargs)
    ctx = ctypes.c_void_p(address)
    # Keep the deallocator bound to the library that allocated this context.
    # Leave live contexts to the OS when the interpreter shuts down.
    weakref.finalize(ctx, lib.sass_rs_ctx_free, address).atexit = False
    return ctx


def _ctx_key_for(
    req_arch: str,
    engine: str,
    want_pf: bool,
    *,
    data_dir: Optional[str] = None,
    bundle: Optional[Any] = None,
) -> tuple:
    tag = f"{engine}:pf" if want_pf else engine
    if data_dir is None and bundle is None:
        return (req_arch, tag)
    eff_dir = os.path.abspath(os.path.expanduser(bundle.data_dir if bundle is not None else data_dir))
    if bundle is not None and not getattr(bundle, "overrides", True):
        return (req_arch, tag, eff_dir, False)
    return (req_arch, tag, eff_dir)


def _context_and_sched(
    arch: str,
    engine: Optional[str],
    *,
    want_pred_floors: bool = False,
    data_dir: Optional[str] = None,
    bundle: Optional[Any] = None,
) -> tuple[ctypes.c_void_p, Any]:
    """The context and backing Python scheduler for (arch, engine); engine None is decode-only."""
    req_arch = arches.canonical_arch(arch, alias=False, error=ValueError)
    schema_arch = arches.canonical_arch(req_arch, alias=True, error=ValueError)
    want_pf = bool(want_pred_floors and engine == "conservative")
    lib = _library()

    if engine is None:
        from sass_sched import loader
        import input_identity

        ctx_key: tuple = (schema_arch, None)
        guarded_dec = [
            str(p)
            for p in (LAW.parent, LAW, IDENTICAL, SILICON_RULES, CONTRACT_POSITIONS, *_schema_guard_paths(schema_arch))
        ]
        with _CTX_LOCK:
            try:
                _require_static_timing_files()
                _require_schema_files(schema_arch)
            except FileNotFoundError:
                CONTEXTS.pop(ctx_key, None)
                _CONTEXT_KEYS.pop(ctx_key, None)
                raise
            guard_before = input_identity.guard(guarded_dec)
            cur_schema = (_schema_stamp(schema_arch), _static_timing_digests())
            held = CONTEXTS.get(ctx_key)
            if (
                held is not None
                and held[0] is None
                and _CONTEXT_KEYS.get(ctx_key) == cur_schema
                and input_identity.guard(guarded_dec) == guard_before
            ):
                return held[1], None
            ctx = _owned_context(lib, schema_arch, None)
            if input_identity.guard(guarded_dec) != guard_before or not _schema_files_present(schema_arch):
                CONTEXTS.pop(ctx_key, None)
                _CONTEXT_KEYS.pop(ctx_key, None)
                raise loader.Unavailable(
                    f"the Rust scheduler's {schema_arch} schema or timing files changed while the context "
                    f"was built; retry once the update is complete"
                )
            CONTEXTS[ctx_key] = (None, ctx)
            _CONTEXT_KEYS[ctx_key] = cur_schema
            return ctx, None

    from sass_sched import api as sched_api, loader
    import artifact_io
    import input_identity

    ctx_key = _ctx_key_for(req_arch, engine, want_pf, data_dir=data_dir, bundle=bundle)
    try:
        _require_static_timing_files()
        _require_schema_files(schema_arch)
    except FileNotFoundError:
        with _CTX_LOCK:
            CONTEXTS.pop(ctx_key, None)
            _CONTEXT_KEYS.pop(ctx_key, None)
        raise
    eff_bundle = bundle if bundle is not None else (sched_api.ArtifactBundle(data_dir=data_dir) if data_dir else sched_api.ArtifactBundle())
    eff_overrides = bool(getattr(eff_bundle, "overrides", True))

    cache_spec = None
    if _unpatched_export_hooks(loader) and _python_only_knob() is None:
        # Skip disk cache if an in-process Scheduler was explicitly adopted. Only under SASS_SCHED_RS=0: under the
        # switch the loader's resident engine is the product's own Python one, keyed on the same stamps as the cache.
        # The Scheduler this bridge itself loaded to export a disk-cached context is resident too, so a context held
        # under a disk-cache key (a str) from the resident engine is not an adopted one, and the reuse check
        # below serves it instead of exporting it a second time.
        has_adopted = False
        from sass_sched import rs_backend
        if not rs_backend.enabled():
            try:
                resident = loader.resident(req_arch, engine, eff_bundle.data_dir)
            except Exception:
                resident = None
            held = CONTEXTS.get(ctx_key)
            exported_here = (held is not None and held[0] is resident
                             and isinstance(_CONTEXT_KEYS.get(ctx_key), str))
            has_adopted = resident is not None and not exported_here
        if not has_adopted:
            cache_spec = _disk_cache_spec(req_arch, schema_arch, engine, want_pf, bundle=eff_bundle)

    mem_spec: Optional[tuple[tuple, list[str], Any]] = None
    if cache_spec is None and bundle is not None and not eff_overrides and _unpatched_export_hooks(loader) and _python_only_knob() is None:
        try:
            mem_guarded = _guarded_files(eff_bundle, req_arch, schema_arch)
            mem_guard = input_identity.guard(mem_guarded)
            static_digests = _static_timing_digests()
            mem_stamp = (
                "mem", req_arch, schema_arch, engine, want_pf,
                tuple(loader.bundle_stamp(eff_bundle, a) for a in dict.fromkeys((req_arch, schema_arch))),
                static_digests, _schema_stamp(schema_arch), _table_code_stamp(),
            )
            mem_spec = (mem_stamp, mem_guarded, mem_guard)
        except OSError:
            mem_spec = None
    if mem_spec is not None:
        mem_stamp, mem_guarded, mem_guard = mem_spec
        with _CTX_LOCK:
            held = CONTEXTS.get(ctx_key)
            if (
                held is not None
                and _CONTEXT_KEYS.get(ctx_key) == mem_stamp
                and input_identity.guard(mem_guarded) == mem_guard
            ):
                return held[1], held[0]

    if cache_spec is not None:
        cache_dir, cache_key, guarded, guard_before = cache_spec
        with _CTX_LOCK:
            held = CONTEXTS.get(ctx_key)
            if (
                held is not None
                and _CONTEXT_KEYS.get(ctx_key) == cache_key
                and input_identity.guard(guarded) == guard_before
            ):
                return held[1], held[0]
            if (
                cache_dir is not None
                and (cache_dir / f"{cache_key}.json").exists()
                and (cache_dir / f"{cache_key}.meta.json").exists()
            ):
                _require_static_timing_files()
                try:
                    meta, json_bytes, parsed_doc = _cached_entry(cache_dir, cache_key)
                    ctx = _owned_context(
                        lib,
                        schema_arch,
                        None,
                        bundle_bytes=json_bytes,
                        bundle_dir=cache_dir,
                    )
                    rc, out = _call(lib.sass_rs_ctx_tables_json, ctx)
                    loaded = json.loads(out) if rc == 0 else None
                    missing = (
                        _missing_from_signature(meta.get("sig"), loaded)
                        + _missing_from_signature(_cache_signature(parsed_doc), loaded)
                    ) if rc == 0 else [out.decode(errors="replace")]
                    if missing:
                        raise RuntimeError(f"cached tables mismatch: {missing}")
                    if input_identity.guard(guarded) != guard_before:
                        raise loader.Unavailable(
                            f"the {req_arch} {engine} scheduler's bundle or timing files changed while the Rust "
                            f"context was loaded from cache; retry once the update is complete"
                        )
                    CONTEXTS[ctx_key] = (None, ctx)
                    _CONTEXT_KEYS[ctx_key] = cache_key
                    return ctx, None
                except loader.Unavailable:
                    raise
                except Exception:  # noqa: BLE001 -- stale/corrupt disk cache entry rebuilds cleanly from Python
                    pass

    fb_spec: Optional[tuple[tuple, list[str], Any]] = None
    if cache_spec is None and mem_spec is None:
        fb_files = _guarded_files(eff_bundle, req_arch, schema_arch)
        fb_guard = input_identity.guard(fb_files)
        fb_key = (
            "native-files",
            _static_timing_digests(),
            _schema_stamp(schema_arch),
            _table_code_stamp(),
        )
        fb_spec = (fb_key, fb_files, fb_guard)

    # Cache miss or monkeypatched test loader: export from the full Python Scheduler, which the loader returns
    # whatever SASS_SCHED_RS says, so the export never recurses into Rust.
    load_dir = eff_bundle.data_dir if (data_dir is not None or bundle is not None) else None
    if bundle is not None and not eff_overrides and _unpatched_export_hooks(loader):
        sched = sched_api.Scheduler(req_arch, engine, eff_bundle, python=True)
    elif load_dir is not None:
        sched = loader.load(req_arch, engine, data_dir=load_dir)
    else:
        sched = loader.load(req_arch, engine)
    # Rust always sets stalls and yields together, so its lift's twin is Python's joint table (what
    # schedule_kernel(want_yield=True) lifts on), not the input-yield one.
    pf_tbl = sched_api.export_pred_floors_table(sched)
    want_pf = bool(want_pf and pf_tbl is not None and bool(getattr(pf_tbl, "conservative", False)))
    ctx_key = _ctx_key_for(req_arch, engine, want_pf, data_dir=data_dir, bundle=bundle)

    if cache_spec is not None:
        expected_key: Any = cache_spec[1]
        active_files, active_guard = cache_spec[2], cache_spec[3]
    elif mem_spec is not None:
        expected_key = mem_spec[0]
        active_files, active_guard = mem_spec[1], mem_spec[2]
    else:
        assert fb_spec is not None
        expected_key, active_files, active_guard = fb_spec
    with _CTX_LOCK:                        # one build per key, so no racing thread's context is lost
        held = CONTEXTS.get(ctx_key)
        guard_ok = input_identity.guard(active_files) == active_guard
        if (
            held is not None
            and held[0] is sched
            and guard_ok
            and _CONTEXT_KEYS.get(ctx_key) == expected_key
        ):
            return held[1], held[0]
        _require_static_timing_files()
        sent = rust_tables(sched, req_arch, engine)
        with tempfile.TemporaryDirectory(prefix=f"sched_rs_{req_arch}_{engine}_") as tmp_dir_s:
            tmp_dir = Path(tmp_dir_s)
            pf_file: Optional[Path] = None
            pf_sha: Optional[str] = None
            if want_pf:
                pf = getattr(pf_tbl, "pred_floors", None)
                if isinstance(pf, dict) and pf:
                    pf_arch = _table_arch(pf_tbl, req_arch, schema_arch, what=f"{req_arch} {engine} scheduler's pred_floors table")
                    pf_file, pf_sha = _write_pred_floors_bin(
                        pf, pf_arch, header_arch=schema_arch, dest_dir=tmp_dir, filename="pred_floors.pfbin"
                    )
                    sent["pred_floors_path"] = pf_file.name
                    sent["pred_floors_sha256"] = pf_sha
                    sent["pred_floors_knobs"] = _pred_floors_knobs()
            tables_bytes = json.dumps(sent, separators=(",", ":"), sort_keys=True).encode()
            tables = tmp_dir / "tables.json"
            tables.write_bytes(tables_bytes)
            ctx = _owned_context(
                lib,
                schema_arch,
                tables,
                bundle_bytes=tables_bytes,
                bundle_dir=tmp_dir,
            )
            rc, out = _call(lib.sass_rs_ctx_tables_json, ctx)
            missing = _missing(sent, json.loads(out)) if rc == 0 else [out.decode(errors="replace")]
            if missing:
                raise RuntimeError(f"the Rust scheduler's {req_arch} {engine} context did not load every mined table "
                                   f"the bridge sent: {', '.join(missing)}")
            if input_identity.guard(active_files) != active_guard:
                CONTEXTS.pop(ctx_key, None)
                _CONTEXT_KEYS.pop(ctx_key, None)
                raise loader.Unavailable(
                    f"the {req_arch} {engine} scheduler's bundle or timing files changed while the Rust context "
                    f"was built; retry once the update is complete"
                )
            # Persist verified bundle to _fastload/sched_rs when inputs matched end-to-end.
            published_key: Optional[Any] = None
            if _python_only_knob(sched) is None:
                if cache_spec is not None:
                    cache_dir, cache_key, _, _ = cache_spec
                    published_key = cache_key  # Valid in-memory cache key even if disk write fails or fastload=0.
                    # the code that exported the tables, taken after the export so every module it
                    # loaded is named; code that cannot be named writes no entry
                    made_by = artifact_io.code_identity() if cache_dir is not None else None
                    if made_by is not None:
                        try:
                            _assert_confined_dir(cache_dir)
                            cache_dir.mkdir(parents=True, exist_ok=True)
                            cached_sent = dict(sent)
                            if pf_file is not None and pf_sha is not None:
                                cached_pf = cache_dir / f"{cache_key}.{pf_sha[:16]}.pfbin"
                                have_valid_pf = False
                                try:
                                    have_valid_pf = _pfbin_content_sha256(cached_pf, cache_dir) == pf_sha
                                except (OSError, ValueError):
                                    have_valid_pf = False
                                if not have_valid_pf:
                                    _copy_file_atomic(pf_file, cached_pf)
                                cached_sent["pred_floors_path"] = cached_pf.name
                            json_bytes = json.dumps(cached_sent, separators=(",", ":"), sort_keys=True).encode()
                            core_io.atomic_write_bytes(
                                cache_dir / f"{cache_key}.json",
                                json_bytes,
                                mkdir=True,
                                fsync=False,
                            )
                            meta_doc = {
                                "v": _BUNDLE_CACHE_VERSION,
                                "cache_key": cache_key,
                                "code": artifact_io.fastload_code_maps(str(cache_dir)).save(made_by),
                                "json_sha256": hashlib.sha256(json_bytes).hexdigest(),
                                "sig": _cache_signature(cached_sent),
                            }
                            core_io.atomic_write_bytes(
                                cache_dir / f"{cache_key}.meta.json",
                                json.dumps(meta_doc, sort_keys=True).encode(),
                                mkdir=True,
                                fsync=False,
                            )
                        except OSError:
                            pass
                else:
                    published_key = expected_key
        CONTEXTS[ctx_key] = (sched, ctx)
        if published_key is not None:
            _CONTEXT_KEYS[ctx_key] = published_key
        else:
            _CONTEXT_KEYS.pop(ctx_key, None)
        return ctx, sched


def export_bundle(
    arch: str,
    preset: str,
    out_dir: str | os.PathLike,
    *,
    data_dir: Optional[str] = None,
    bundle: Optional[Any] = None,
) -> Path:
    """Export a standalone pickle-free JSON (+ optional PFBIN002) Rust scheduler bundle for ``(arch, preset)``."""
    from sass_sched import api as sched_api, loader

    ensure_library()
    check_knobs()
    req_arch = arches.canonical_arch(arch, alias=False, error=ValueError)
    schema_arch = arches.canonical_arch(req_arch, alias=True, error=ValueError)
    engine, _ = _preset_raw(preset)
    eff_dir = bundle.data_dir if bundle is not None else data_dir
    if bundle is not None and not getattr(bundle, "overrides", True) and _unpatched_export_hooks(loader):
        sched = sched_api.Scheduler(req_arch, engine, bundle, python=True)
    else:
        sched = loader.load(req_arch, engine, data_dir=eff_dir)
    check_knobs(sched)
    sent = rust_tables(sched, req_arch, engine)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    stem = f"{req_arch}_{engine}"
    pf_tbl = sched_api.export_pred_floors_table(sched)
    if engine == "conservative" and pf_tbl is not None and bool(getattr(pf_tbl, "conservative", False)):
        pf = getattr(pf_tbl, "pred_floors", None)
        if isinstance(pf, dict) and pf:
            pf_arch = _table_arch(pf_tbl, req_arch, schema_arch, what=f"{req_arch} {engine} scheduler's pred_floors table")
            with tempfile.TemporaryDirectory(prefix=f"sched_rs_export_{req_arch}_") as tmp_dir_s:
                pf_tmp, pf_sha = _write_pred_floors_bin(
                    pf, pf_arch, header_arch=schema_arch, dest_dir=Path(tmp_dir_s), filename="pred_floors.pfbin"
                )
                pf_dest = out_path / f"{stem}.{pf_sha[:16]}.pfbin"
                _copy_file_atomic(pf_tmp, pf_dest)
            sent["pred_floors_path"] = pf_dest.name
            sent["pred_floors_sha256"] = pf_sha
            sent["pred_floors_knobs"] = _pred_floors_knobs()
    dest_json = out_path / f"{stem}.json"
    core_io.atomic_write_bytes(dest_json, json.dumps(sent, separators=(",", ":"), sort_keys=True).encode(), mkdir=True, fsync=False)
    return dest_json


def _context(
    arch: str,
    engine: Optional[str],
    *,
    want_pred_floors: bool = False,
    data_dir: Optional[str] = None,
    bundle: Optional[Any] = None,
) -> ctypes.c_void_p:
    """The context for (arch, engine); engine None is a decode-only context with no tables."""
    return _context_and_sched(arch, engine, want_pred_floors=want_pred_floors, data_dir=data_dir, bundle=bundle)[0]


def _checked(name: str, rc: int, out: bytes) -> dict | list:
    if rc not in (0, 1):
        raise RuntimeError(f"{name} failed (rc {rc}): {out.decode(errors='replace')}")
    return json.loads(out)


def decode(arch: str, words: Sequence[int], *, check_legality: bool = True) -> list:
    """Decode 128-bit words, one entry per word."""
    lib = _library()
    halves, n = _words(words)
    rc, out = _call(lib.sass_rs_decode_words, _context(arch, None), halves, n, int(check_legality))
    if rc != 0:
        raise RuntimeError(f"sass_rs_decode_words failed (rc {rc}): {out.decode(errors='replace')}")
    return json.loads(out)


#: the timing modes a verify may run under. "exact" is not one: it skips the timing law's clamp and the contract
#: floors, so a window with no proof verifies clean (the exact preset is labelled unverified), and PolicyConfig's
#: deserializer refuses it too
_VERIFY_MODES = frozenset({"nvidia_mimicry", "conservative", "hardware", "strict_fail_closed"})


def _apply_policy_overrides(
    policy_bytes: bytes,
    verify_mode: Optional[str] = None,
    pinned_verify_mode: Optional[str] = None,
    compiled_own: Optional[bool] = None,
    vouch_tryalloc: Optional[bool] = None,
) -> bytes:
    """Validate and apply optional verification/policy overrides."""
    if verify_mode is None and pinned_verify_mode is None and compiled_own is None and vouch_tryalloc is None:
        return policy_bytes
    obj = json.loads(policy_bytes)
    for label, val in (("verify_mode", verify_mode), ("pinned_verify_mode", pinned_verify_mode)):
        if val is not None:
            norm = val.strip().lower()
            if norm == "exact":
                raise ValueError(f"{label} 'exact' is refused: the exact timing mode skips the law clamp and the "
                                 "contract floors, so a verify under it proves nothing")
            if norm not in _VERIFY_MODES:
                raise ValueError(f"unknown {label} {val!r}: expected one of {sorted(_VERIFY_MODES)}")
            key = "verify_timing_mode" if label == "verify_mode" else "pinned_verify_timing_mode"
            obj[key] = norm
    if compiled_own is not None:
        obj["compiled_own"] = bool(compiled_own)
    if vouch_tryalloc is not None:
        obj["vouch_tryalloc"] = bool(vouch_tryalloc)
    return json.dumps(obj).encode()


def _refuse_given_traps() -> None:
    """Refuse a verify or schedule while sass_sched's ``cfg.given_traps`` files traps. Rust cannot see them:
    Python ends every walk at exactly the given traps, while Rust proves traps from the program's own layout.
    With a reference, Rust then vouches for a TRY_ALLOC drain window on its own reach that Python keeps
   ; without one, a trap Rust proves and the given set leaves out would stop Rust's barrier walks
    where Python's go on. The traps can only be set once sass_sched.cfg is imported."""
    sched_cfg = sys.modules.get("sass_sched.cfg")
    if sched_cfg is None or not sched_cfg.traps_given():
        return
    from sass_sched import rs_backend
    raise RuntimeError("the Rust scheduler cannot see the traps sass_sched.cfg.given_traps files, which change "
                       "Python's control flow, so it refuses a verify or schedule inside that context: "
                       + rs_backend.PYTHON_ROUTE)


def _common(
    arch,
    preset,
    words,
    elf,
    reference,
    origin,
    for_schedule: bool = False,
    data_dir: Optional[str] = None,
    *,
    bundle: Optional[Any] = None,
    pipe_extrapolation: Optional[bool] = None,
):
    """The arguments verify and schedule share: (those before the pins, those after them). An empty ``elf``
    is refused: Rust reads a zero length as "no ELF given" and would check the words alone, which is not
    what a caller who passed a (truncated) cubin asked for."""
    if elf is not None and len(elf) == 0:
        raise ValueError("elf is empty: pass None to check the words alone, or the cubin's bytes")
    _refuse_given_traps()
    check_knobs()
    engine, raw_policy = _preset_raw(preset)
    want_pf = bool(for_schedule and preset.strip().lower() in ("conservative", "conservative_edits"))
    ctx_kwargs: dict[str, Any] = {}
    if data_dir is not None:
        ctx_kwargs["data_dir"] = data_dir
    if bundle is not None:
        ctx_kwargs["bundle"] = bundle
    ctx, sched = _context_and_sched(arch, engine, want_pred_floors=want_pf, **ctx_kwargs)
    check_knobs(sched)
    policy = _apply_pipe_extrap_env(raw_policy, sched=sched, override=pipe_extrapolation)
    halves, n = _words(words)
    ref, n_ref = _words(reference or [])
    origin_json = json.dumps(list(origin)).encode() if origin is not None else b""
    return (
        (ctx, halves, n, elf or None, len(elf or b""), policy),
        (ref, n_ref, origin_json),
    )


def prewarm(
    arch: str,
    preset: str,
    *,
    want_yield: bool = True,
    data_dir: Optional[str] = None,
    bundle: Optional[Any] = None,
) -> None:
    """Load and warm the Rust context (and disk cache when enabled) for `(arch, preset)`."""
    check_knobs()
    engine, _ = _preset_raw(preset)
    want_pf = bool(want_yield and preset.strip().lower() in ("conservative", "conservative_edits"))
    _, sched = _context_and_sched(arch, engine, want_pred_floors=want_pf, data_dir=data_dir, bundle=bundle)
    check_knobs(sched)


def baked(
    arch: str,
    preset: str,
    *,
    want_yield: bool = True,
    data_dir: Optional[str] = None,
    bundle: Optional[Any] = None,
) -> bool:
    """Whether the fast-load cache holds the context that `prewarm` builds for these arguments, as a
    new process's first load would take it (`_cached_entry`, under the key that load computes). It
    builds nothing and makes no context, so it does not show that the library accepts the tables.
    It raises where `prewarm` would before it builds: for a knob, preset or arch the Rust scheduler
    refuses, with no library loaded, and without the timing files."""
    check_knobs()
    engine, _ = _preset_raw(preset)
    req_arch = arches.canonical_arch(arch, alias=False, error=ValueError)
    schema_arch = arches.canonical_arch(req_arch, alias=True, error=ValueError)
    want_pf = bool(want_yield and engine == "conservative"
                   and preset.strip().lower() in ("conservative", "conservative_edits"))
    spec = _disk_cache_spec(req_arch, schema_arch, engine, want_pf, data_dir=data_dir, bundle=bundle)
    if spec is None or spec[0] is None:  # the bundle is not usable, or fast-load is off
        return False
    try:
        _cached_entry(spec[0], spec[1])
    except Exception:  # noqa: BLE001 -- as in the load, an entry that does not read whole is a miss
        return False
    return True


def verify(arch: str, words: Sequence[int], preset: str, *, elf: Optional[bytes] = None,
           reference: Optional[Sequence[int]] = None, origin: Optional[Sequence[Optional[int]]] = None,
           pins: Optional[dict] = None, verify_mode: Optional[str] = None,
           pinned_verify_mode: Optional[str] = None, compiled_own: Optional[bool] = None,
           vouch_tryalloc: Optional[bool] = None,
           data_dir: Optional[str] = None, bundle: Optional[Any] = None,
           pipe_extrapolation: Optional[bool] = None) -> dict:
    """The Rust verifier's report on ``words`` under ``preset``: clean when its "hazards" is empty."""
    common_kw: dict[str, Any] = {}
    if bundle is not None:
        common_kw["bundle"] = bundle
    if pipe_extrapolation is not None:
        common_kw["pipe_extrapolation"] = pipe_extrapolation
    head, tail = _common(arch, preset, words, elf, reference, origin, False, data_dir, **common_kw)
    if (
        verify_mode is not None
        or pinned_verify_mode is not None
        or compiled_own is not None
        or vouch_tryalloc is not None
    ):
        head = (
            *head[:5],
            _apply_policy_overrides(head[5], verify_mode, pinned_verify_mode, compiled_own, vouch_tryalloc),
        )
    if pins is not None:
        pin_json = json.dumps(pins).encode()
        return _checked("sass_rs_verify_words_v3", *_call(_library().sass_rs_verify_words_v3, *head, pin_json, *tail))
    return _checked("sass_rs_verify_words_v2", *_call(_library().sass_rs_verify_words_v2, *head, *tail))


def schedule(arch: str, words: Sequence[int], preset: str, *, pins: Optional[dict] = None,
             elf: Optional[bytes] = None, reference: Optional[Sequence[int]] = None,
             origin: Optional[Sequence[Optional[int]]] = None, verify_mode: Optional[str] = None,
             pinned_verify_mode: Optional[str] = None, compiled_own: Optional[bool] = None,
             vouch_tryalloc: Optional[bool] = None,
             allow_pinned_wait_add: bool = False,
             allow_pinned_stall_raise: bool = False,
             data_dir: Optional[str] = None, bundle: Optional[Any] = None,
             pipe_extrapolation: Optional[bool] = None) -> dict[str, Any]:
    """The Rust scheduler's result for ``words`` under ``preset``. Its "words" are the scheduled words
    when it is Accepted with len(words) rows, and None otherwise, with "status" and "hazards" saying why."""
    common_kw: dict[str, Any] = {}
    if bundle is not None:
        common_kw["bundle"] = bundle
    if pipe_extrapolation is not None:
        common_kw["pipe_extrapolation"] = pipe_extrapolation
    head, tail = _common(arch, preset, words, elf, reference, origin, True, data_dir, **common_kw)
    if (
        verify_mode is not None
        or pinned_verify_mode is not None
        or compiled_own is not None
        or vouch_tryalloc is not None
    ):
        head = (
            *head[:5],
            _apply_policy_overrides(head[5], verify_mode, pinned_verify_mode, compiled_own, vouch_tryalloc),
        )
    eff_pins = pins
    if pins is not None and (allow_pinned_wait_add or allow_pinned_stall_raise):
        eff_pins = dict(pins)
        if allow_pinned_wait_add:
            eff_pins["allow_pinned_wait_add"] = True
        if allow_pinned_stall_raise:
            eff_pins["allow_pinned_stall_raise"] = True
    pin_json = json.dumps(eff_pins).encode() if eff_pins is not None else b""
    rc, out = _call(_library().sass_rs_schedule_words_v2, *head, pin_json, *tail, None)
    result = _checked("sass_rs_schedule_words_v2", rc, out)
    # the report itself must say Accepted with the rows given: rc 0 alone is not enough
    if rc != 0 or result.get("status") != "Accepted" or len(result.get("words") or ()) != len(words):
        result["words"] = None             # refused, or a NOP carrier changed the row count
    else:                                  # the control fields are in each word's high half
        edit_suspension.refuse_changed_words(arches.canonical_arch(arch) or arch, [w >> 64 for w in words],
                                             [w >> 64 for w in result["words"]], "sched_rs schedule")
    return result


def pair_floors_json(pf: Any, arch: str, *, full_raw_counts: Any = None,
                     sampled_arch: Optional[str] = None) -> dict[str, Any]:
    """predict_stall.PairFloors' tables for one arch, in the Rust bundle's JSON form (MinedBundle). A WAR
    role fall keeps all four of its numbers and its definition (war_role_falls_def), so Rust applies one
    only where floor_queries._eligible_war_fall does (T2). ``sampled_arch`` (default ``arch``) is the
    arch whose NVIDIA support counts fill the two sampled sets: the canonical one, which
    hardware_timing.HardwareTiming.nvidia reads, while the numbers keep the table's own spelling."""
    support_arch = sampled_arch or arch

    def ext3(tbl: Any, width: int) -> dict[str, int]:
        out: dict[str, int] = {}
        for k, v in (tbl or {}).items():
            if (not isinstance(k, tuple) or len(k) != width or k[0] != arch
                    or not all(isinstance(x, str) and "|" not in x for x in k[1:])):
                continue
            val = v[0] if isinstance(v, tuple) else v
            if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
                out["|".join(k[1:])] = int(val)
        return out

    def ext3_sampled(tbl: Any, counts: Any = None) -> list[str]:
        out: list[str] = []
        for k, v in (tbl or {}).items():
            # only Python's own key shape (arch, producer, kind, consumer), all strings, is support, as
            # contract.Floors looks it up: a non-string part that prints like a real name is not that name
            if (not isinstance(k, tuple) or len(k) != 4 or k[0] != support_arch
                    or not all(isinstance(x, str) and "|" not in x for x in k[1:])):
                continue
            if isinstance(v, tuple):
                n = v[1] if len(v) >= 2 else None
            elif counts is not None:
                n = counts.get(k)
            else:
                n = None
            if isinstance(n, int) and not isinstance(n, bool) and n > 0:
                out.append("|".join(k[1:]))
        out.sort()
        return out

    def keyed(name: str, width: int, arch_at: int) -> dict[str, int]:
        out: dict[str, int] = {}
        for k, v in (getattr(pf, name, None) or {}).items():
            if isinstance(k, tuple) and len(k) == width and k[arch_at] == arch and isinstance(v, int):
                out["|".join(str(x) for i, x in enumerate(k) if i != arch_at)] = int(v)
        return out

    def classes(name: str) -> dict[str, dict]:
        return getattr(pf, name, None) or {}

    pipe_pooled = sorted({"|".join(str(x) for x in k[1:]) for k in (getattr(pf, "pipe_pooled", None) or ())
                          if isinstance(k, tuple) and len(k) == 5 and k[0] == arch})
    # (arch, reader, role, bank, writer) -> (expected strict floor, role floor, reads, reads at it). Python
    # applies only a row of four ints, so a row Rust could not read as [u32; 4] is one Python never applies.
    war_role_falls = {}
    for k, v in (getattr(pf, "war_role_falls", None) or {}).items():
        if (isinstance(k, tuple) and len(k) == 5 and k[0] == arch and all(type(x) is str for x in k)
                and isinstance(v, tuple) and len(v) == 4 and all(type(x) is int and 0 <= x < 1 << 32 for x in v)):
            war_role_falls["|".join(k[1:])] = list(v)
    # Python applies a fall only while the tables' definition is the live analyze_deps.ROLE_DEF, and Rust compares
    # it with a copy compiled in, which can go stale, so a definition Python would not apply goes out as None
    import analyze_deps
    role_def = getattr(pf, "war_role_falls_def", None)
    role_def = role_def if role_def == analyze_deps.ROLE_DEF else None

    # sass_sched.partial installs a reference overlay on the shared tables only for the length of one fill,
    # and its floors hold for that fill's kernel alone, so they never belong in a context every kernel shares
    if getattr(pf, "reference", None) is not None:
        raise RuntimeError(f"the {arch} pair-floor tables carry a partial fill's reference overlay, whose floors "
                           "hold for that fill's kernel alone; build the Rust context outside a fill")

    figs = getattr(pf, "figures", None) or {}
    figures_raw = ext3(figs.get("raw"), 4)
    figures_raw_pos: dict[str, int] = {}
    figures_raw_pos_max: dict[str, int] = {}
    for k, sub in (figs.get("raw_pos") or {}).items():
        if not isinstance(k, tuple) or len(k) != 4 or k[0] != arch or not hasattr(sub, "items"):
            continue
        fk = "|".join(str(x) for x in k[1:])
        top = figures_raw.get(fk, 0)
        for pos, val in sub.items():
            if isinstance(pos, tuple) and len(pos) == 2 and isinstance(val, int):
                figures_raw_pos[f"{fk}|{pos[0]}|{pos[1]}"] = int(val)
                top = max(top, int(val))
        figures_raw_pos_max[fk] = top

    out = {"arch": arch}
    for prefix, name in (("full", "full"), ("strict", "strict"), ("filled", "filled"), ("rootmax", "rootmax"),
                         ("classmax", "classmax"), ("cap", "classcap"), ("calib", "calib")):
        for cls in ("raw", "waw", "war"):
            if prefix in ("classmax", "cap"):
                width = 3 if cls == "raw" else 2
            else:
                width = 4 if cls == "raw" else 3
            out[f"{prefix}_{cls}"] = ext3(classes(name).get(cls), width)
    raw_counts = full_raw_counts if full_raw_counts is not None else (getattr(pf, "full_n", None) or {}).get("raw")
    out["classcap_full_raw"] = ext3(classes("classcap_full").get("raw"), 3)
    out["full_raw_sampled"] = ext3_sampled(classes("full").get("raw"), counts=raw_counts)
    out["strict_raw_sampled"] = ext3_sampled(classes("strict").get("raw"))
    out.update(dep_class=keyed("dep_class", 4, 1), prod_lat=keyed("prod_lat", 4, 0),
               prod_lat_root=keyed("prod_lat_root", 4, 0), pipe_pooled=pipe_pooled, war_role_falls=war_role_falls,
               war_role_falls_def=role_def, ctx_floors_coarse={}, bundle_mode=None,
               reference_raw={}, reference_waw={}, reference_war={},
               figures_raw=figures_raw, figures_raw_pos=figures_raw_pos, figures_raw_pos_max=figures_raw_pos_max,
               figures_war=ext3(figs.get("war"), 3), figures_waw=ext3(figs.get("waw"), 3))
    base = getattr(pf, "base", None)
    out["base"] = pair_floors_json(base, arch, sampled_arch=sampled_arch) if base is not None else None
    return out


_REAL_PAIR_FLOORS_JSON = pair_floors_json


def optimize(request, *, arch=None, words=()):
    """Propose an editor order, cleanup, or legal reuse masks for the filled stream."""
    lib = ensure_library()
    halves, n = _words(words)
    ctx = _context(arch, None) if arch else None
    return _checked("sass_rs_optimize", *_call(lib.sass_rs_optimize, ctx, halves, n,
                                               json.dumps(request, separators=(",", ":")).encode()))
