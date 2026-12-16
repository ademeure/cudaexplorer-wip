"""Seed bytes and the seed plan of a run item: deterministic fills, recorded fill digests,
which buffers ride as recipes, and the expansion-cap refusals."""
from __future__ import annotations

import collections
import contextvars
import hashlib
import json
import math
import os
import threading
from typing import Dict, List, NamedTuple, Optional

import numpy as np

from rsi_core import digest as _dg, wire as _wire

from . import page_side as _page_side
from . import sasspatch
from .abi import ELEM_BYTES
from .plan_eval import _VALUE_FILLS
from .seed_policy import fill_salt


# sassrun elem -> (kernelbox output dtype, numpy readback dtype). torch has no uint32/uint64
# tensors and no zero-copy bf16 view on the worker, so those ride bit-identical signed specs
# and the readback bytes are decoded with the real dtype (bf16 widens to f32 host-side).
_ELEM_SPEC = {
    "f32": ("float32", np.float32), "f64": ("float64", np.float64),
    "i32": ("int32", np.int32),     "u32": ("int32", np.uint32),
    "i64": ("int64", np.int64),     "u64": ("int64", np.uint64),
    "f16": ("float16", np.float16), "bf16": ("int16", np.uint16),
    "i16": ("int16", np.int16),     "u16": ("int16", np.uint16),
    "i8": ("int8", np.int8),        "u8": ("uint8", np.uint8),
}


def _bf16_bits_from_f32(arr: np.ndarray) -> np.ndarray:
    """kerneltools.seed_patterns.bf16_bits_from_f32, for serve/run_h5.py, which still calls it by this
    name. Imported on first use, so this module loads without the generator's tables."""
    return _seed_patterns_mod().bf16_bits_from_f32(arr)


def _f32_from_bf16_bits(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def _seed_patterns_mod():
    """``kerneltools.seed_patterns``, the worker's own pattern expander, imported on first use (it
    takes about 130 ms). KernelScope requires kerneltools (its pyproject, and every image and
    bundle that ships lineinfo_split ships kerneltools beside it); sharing it makes a recipe seed
    and the bytes it replaces the same buffer, and the worker's sha256 echo catches numpy drift."""
    from kerneltools import seed_patterns
    return seed_patterns


def _seed_bytes(a: dict, pi: int) -> bytes:
    """:func:`_seed_bytes_unchecked`, held to the plan's recorded fill digest when there is one."""
    raw = _seed_bytes_unchecked(a, pi)
    if _has_row_digest(a):
        rd = _row_digest(a)
        alg = _dg.parse(rd)[0]
        if alg not in _dg.available():
            raise SeedDigestRefusal(
                f"the plan records a {alg} fill digest and this "
                f"host cannot check one ({_dg.unavailable_words(alg)}), so it "
                "will not send bytes built here in its place")
        got = _dg.of_bytes(raw, alg)
        if got != rd:
            raise SeedDigestRefusal(
                f"this host draws {got[:23]}… for the fill, the "
                f"plan records {rd[:23]}…: the plan was evaluated under other "
                "fill rules or another generator; re-evaluate it")
    return raw


def _seed_bytes_unchecked(a: dict, pi: int) -> bytes:
    """The buffer's initial bytes: ``bytes`` the caller's bytes zero-padded, every other pattern
    ``kerneltools.seed_patterns``, the worker's own generator (tests/test_mcp_exec_seeds.py proves
    it bit-identical to its reference fill)."""
    if a.get("init") in _page_side.FILLS:
        # measured by the worker on this run's own buffers (page_side.py)
        raise ValueError(f"param {pi}: a {a['init']} table is measured by "
                         "the worker; this path cannot ship it")
    if a.get("init") == sasspatch.ARTIFACT_INIT:
        # its bytes are on KernelBox only (put_artifact): SeedRow.wire names it instead
        raise ValueError(f"param {pi}: an artifact's bytes are on KernelBox only, and this path "
                         "needs them here: bind it in a plain run (no input_transform, not packed) "
                         "on a KernelBox whose server_status has run_cubin_seed_artifact, or bind "
                         "the dataset itself ({pattern: h5, path, dataset})")
    if a.get("init") == "bytes":
        raw = bytes(a["seed_bytes"])
        return raw + b"\0" * (a["count"] * ELEM_BYTES[a["elem"]] - len(raw))
    sp = _seed_patterns_mod()
    init = a.get("init", "zero")
    # The validator gates init and elem, and pattern_bytes refuses an unknown one by name. Tuned
    # fills go through it too, or the bytes here would differ from the worker's recipe and sha.
    return sp.pattern_bytes(init, a["elem"], a["count"],
                            seed=int(a.get("seed", 1)), salt=fill_salt(init, a, pi),
                            value=a.get("value", 0),
                            params=a.get("fill_params") or None,
                            fast=a.get("fast"), wrap=a.get("wrap"),
                            label=f"param {pi}")


# A generated buffer without an eval-computed fill_digest is expanded here just to hash it;
# above this many storage bytes that is refused (~13 GiB of recipe pools OOM-killed the serve).
_EXPAND_MAX_BYTES = int(os.environ.get("KSCOPE_DISPATCH_EXPAND_MAX_BYTES", str(256 << 20)))


def worker_seed_min_bytes() -> Optional[int]:
    """Storage bytes at or above which a generated fill with no eval-computed sha is built on
    the worker from its recipe (``SeedRow.wire``); None = off. ``KSCOPE_WORKER_SEED_MIN_BYTES``,
    default 1 MiB (``ktime --args`` spent 9-19 s drawing 128 MiB of randn on the host)."""
    raw = os.environ.get("KSCOPE_WORKER_SEED_MIN_BYTES", str(1 << 20))
    if raw.strip().lower() in ("0", "off", "false", "no", ""):
        return None
    try:
        v = int(raw)
    except ValueError:
        return 1 << 20
    return v if v > 0 else None


def _pattern_expect(digest: str) -> dict:
    """The echo a seed sent with ``digest`` must return: the digest, plus the old
    ``sha256`` key for a sha256 (the trace's exact-input identity reads it)."""
    exp = {"source": "pattern", "digest": digest}
    h = _dg.sha256_hex(digest)
    if h is not None:
        exp["sha256"] = h
    return exp


def _expect_digest(exp: dict) -> Optional[str]:
    """The digest an expectation holds the echo to: ``digest``, or the old ``sha256``."""
    if exp.get("digest"):
        return exp["digest"]
    if exp.get("sha256"):
        try:
            return _dg.from_sha256(exp["sha256"])
        except ValueError:
            return None
    return None


class SeedDigestRefusal(ValueError):
    """A recorded fill digest cannot ride to this worker: no common algorithm, or the recipe
    draws other bytes than it records."""


# A cache: (row digest, target algorithm, recipe JSON) -> target digest, the newest
# _REHASH_MEMO_MAX kept (a 1.5 GB fill costs about a second of sha256). The key is the content
# that decides the answer, so nothing invalidates it.
_REHASH_MEMO: "collections.OrderedDict[str, str]" = collections.OrderedDict()
_REHASH_LOCK = threading.Lock()     # guards _REHASH_MEMO
_REHASH_MEMO_MAX = 64


def _worker_digest(enc, digest: str, recipe: dict, pi: int, algs=None) -> str:
    """``digest``, or a digest of the same bytes in an algorithm the worker checks
    (``algs`` narrows them): the recipe is redrawn in bounded memory and the recorded digest
    checked in the same pass. SeedDigestRefusal when no algorithm is common or the bytes
    disagree; never a digest the worker cannot check."""
    peer = tuple(algs if algs is not None else getattr(enc, "digests", None) or ("sha256",))
    have = _dg.parse(digest)[0]
    if have in peer:
        return digest
    if have not in _dg.available():
        # replacing a guard this host cannot verify would throw it away
        raise SeedDigestRefusal(
            f"param {pi}: the plan records a {have} fill digest, the worker "
            f"checks only {list(peer)}, and this host cannot check a {have} "
            f"digest ({_dg.unavailable_words(have)}), so it cannot verify the "
            "record before sending another: install it here, redeploy the "
            "KernelBox worker, or re-evaluate the plan on this host")
    target = _dg.preferred(peer)
    if target is None:
        raise SeedDigestRefusal(
            f"param {pi}: the plan records a {have} fill digest, and the "
            f"worker checks only {list(peer)}, none of which this host "
            f"computes ({list(_dg.available())}): install the blake3 "
            "package here (it is in the studio venv), or redeploy the KernelBox worker")
    key = json.dumps([digest, target, recipe], sort_keys=True, default=str)
    with _REHASH_LOCK:
        hit = _REHASH_MEMO.get(key)
        if hit is not None:
            _REHASH_MEMO.move_to_end(key)
            return hit
    sp = _seed_patterns_mod()
    try:
        got = sp.recipe_digest_of(recipe, [target, have])
    except ValueError as e:
        raise SeedDigestRefusal(f"param {pi}: {e}") from None
    if got[have] != digest:
        raise SeedDigestRefusal(
            f"param {pi}: the plan records fill digest {digest[:23]}…, and "
            f"its recipe draws {got[have][:23]}… on this host: the plan was "
            "evaluated under other fill rules or another generator; re-evaluate it")
    with _REHASH_LOCK:
        _REHASH_MEMO[key] = got[target]
        while len(_REHASH_MEMO) > _REHASH_MEMO_MAX:
            _REHASH_MEMO.popitem(last=False)
    return got[target]


def _row_digest(a: dict) -> Optional[str]:
    """A buffer's eval-computed fill digest, or None. A malformed or contradictory one is a
    broken guard: SeedDigestRefusal, never an unguarded recipe."""
    try:
        return _dg.row_digest(a)
    except ValueError as e:
        raise SeedDigestRefusal(f"the plan's recorded fill digest is not "
                                f"usable ({e}); re-evaluate the plan") from None


def _check_zero_digest(a: dict, pi: int) -> None:
    """A zero fill with a digest rides as the zeros fill only if that is the digest of its
    zero bytes."""
    if not _has_row_digest(a):
        return
    rd = _row_digest(a)
    alg = _dg.parse(rd)[0]
    if alg not in _dg.available():
        raise SeedDigestRefusal(
            f"param {pi}: a zero fill records a {alg} digest this host "
            f"cannot check ({_dg.unavailable_words(alg)})")
    nbytes = _storage_bytes(a)
    if _dg.of_zeros(nbytes, alg) != rd:
        raise SeedDigestRefusal(
            f"param {pi}: a zero fill records digest {rd[:23]}…, which is not "
            f"the digest of {nbytes} zero bytes: the record describes other bytes; re-evaluate the plan")


def _has_row_digest(a: dict) -> bool:
    return "fill_digest" in a or "fill_sha256" in a


# The fill params each pattern's recipe reads, as kerneltools.seed_patterns.recipe_args picks
# them (tests/test_fill_sha_dispatch.py holds them equal); others read the quantized keys.
_FILL_PARAM_KEYS = {"randn": sasspatch._RANDN_FILL_KEYS,
                    "perm": ("pool", "group"), "randint": ("lo", "hi"),
                    "offsets": ("total",)}


def _recipe_for(a: dict, pi: int) -> Optional[dict]:
    """The wire recipe for a pattern fill (what seed_patterns.expand reads), else None."""
    init = a.get("init", "zero")
    if init == "bytes":
        return None
    if init == sasspatch.ARTIFACT_INIT:
        return {"artifact": a["artifact"]}      # what decides its bytes, for an identity
    r = {"pattern": init, "elem": a["elem"], "count": int(a["count"]),
         "seed": int(a.get("seed", 1)), "salt": fill_salt(init, a, pi)}
    if init in _VALUE_FILLS:
        r["value"] = a.get("value", 0)
    fp = a.get("fill_params")
    if isinstance(fp, dict):
        # a fill's params ride flat beside seed/salt
        for k in _FILL_PARAM_KEYS.get(init, sasspatch._QUANT_FILL_KEYS):
            if k in fp:
                r[k] = fp[k]
    r.update(_tuning_keys(a))
    return r


def _tuning_keys(a: dict) -> dict:
    """The fill's 'fast' and 'wrap', which change its bytes; fast = false is the full draw,
    which an absent key already means."""
    return {k: a[k] for k in sasspatch._FILL_TUNING_KEYS
            if a.get(k) is not None and not (k == "fast" and a[k] is False)}


def _zero_constant(v) -> bool:
    """``constant`` whose storage bytes are all zeros: not float -0.0 (0x8000...)."""
    return not v and not (isinstance(v, float) and math.copysign(1.0, v) < 0)


def _recipe_streams(sp, recipe: dict) -> bool:
    """Does ``seed_patterns.iter_pattern_bytes`` stream this recipe in bounded chunks? It streams
    the quantized fills, randint, fast tiles and mix fills, a wrap whose period fits the cap, and
    bits, zero and constant (one word or element repeated: ``UNIFORM_PATTERNS``, which an older
    kerneltools without that name builds whole). Other patterns (seq, linspace and lis without
    wrap, full-draw randn, rand and randbytes, perm, offsets) come back as one whole-buffer chunk,
    which a bounded identity must never ask for. The branches follow iter_pattern_bytes in order
    (tests/test_fill_sha_dispatch.py)."""
    pat = recipe.get("pattern")
    nb = int(recipe.get("count", 0)) * int(
        getattr(sp, "ELEM_BYTES", {}).get(recipe.get("elem"), 8))
    fast, wrap = recipe.get("fast"), recipe.get("wrap")
    # a fast tile and a wrap period are generated whole: streamed only when that piece fits
    if isinstance(fast, int) and not isinstance(fast, bool) \
            and min(int(fast), nb) > _EXPAND_MAX_BYTES:
        return False
    if wrap is not None:
        try:
            piece = min(int(wrap), int(recipe.get("count", 0))) * (
                nb // max(1, int(recipe.get("count", 1))))
        except (TypeError, ValueError):
            return False
        return piece <= _EXPAND_MAX_BYTES
    if pat in getattr(sp, "QUANT_PATTERNS", ()) or pat == "randint":
        return True
    if fast not in (None, False):
        return True
    return (pat == "bits" or pat in getattr(sp, "UNIFORM_PATTERNS", ())) and not any(
        k in recipe for k in sasspatch._RANDN_FILL_KEYS
        + sasspatch._QUANT_FILL_KEYS)


def _recipe_understood(enc, a: dict, init: str) -> bool:
    """Can this worker rebuild the fill from its recipe (pattern and every tuning key)?"""
    if init not in enc.patterns:
        return False
    return not _missing_tuning(enc, a)


def _missing_tuning(enc, a: dict) -> list:
    """Tuning capabilities the fill needs that ``enc`` lacks (``fast:mix`` included)."""
    miss = [k for k in sasspatch._FILL_TUNING_KEYS
            if a.get(k) not in (None, False) and k not in enc.tuning]
    if a.get("fast") == "mix" and "fast:mix" not in enc.tuning:
        miss.append("fast:mix")
    return miss


def _toml_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, str):
        return json.dumps(v)
    return repr(v)


# the kernel's parameter names for refusal words; None says "param N"
_ARG_NAMES: "contextvars.ContextVar[Optional[list]]" = contextvars.ContextVar(
    "kscope_expand_arg_names", default=None)


def _arg_name(pi: int) -> Optional[str]:
    names = _ARG_NAMES.get()
    if names and 0 <= pi < len(names) and names[pi]:
        return str(names[pi])
    return None


def _plan_fill_example(a: dict, pi: int, **change) -> str:
    """Param ``pi``'s fill as a plan's ``[args]`` row spells it, with ``change`` applied
    (None drops a key): the line a refusal tells the author to write."""
    row = {"fill": a.get("init", "zero"), "n": int(a.get("count", 0))}
    for k in ("seed", "salt", "value"):
        if k in a:
            row[k] = a[k]
    if isinstance(a.get("fill_params"), dict):
        row.update(a["fill_params"])
    row.update(_tuning_keys(a))
    row.update(change)
    return (f"{_arg_name(pi) or f'<param {pi}>'} = {{ "
            + ", ".join(f"{k} = {_toml_value(v)}" for k, v in row.items()
                        if v is not None) + " }")


def _unbuilt_cause(enc, a: dict) -> str:
    """Why ``enc``'s worker cannot build this fill, naming each missing capability."""
    init = a.get("init", "zero")
    miss = _missing_tuning(enc, a)
    said = []
    if init not in enc.patterns:
        said.append(f"the {init!r} pattern (capability run_cubin_seed_patterns)")
    if miss:
        said.append(f"{' or '.join(miss)} (capability run_cubin_seed_tuning)")
    return "it does not advertise " + " nor ".join(said)


def _unbuilt_plan_change(enc, a: dict) -> Optional[dict]:
    """``{key: new value}`` (None = drop) that makes this worker build the fill; None when no
    plan key can (the pattern itself is missing)."""
    if a.get("init", "zero") not in enc.patterns:
        return None
    change = {}
    for k in _missing_tuning(enc, a):
        # 'fast:mix' and a tile both fall back to the full draw (the absent key)
        change["fast" if k.startswith("fast") else k] = (
            False if k.startswith("fast") else None)
    return change


def _and(words: List[str]) -> str:
    return (words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1])


# a full randn draw's evaluation speed on a loaded host, bytes/s (8-20 MB/s measured on the host;
# the mix fill is 10-20x faster)
_FULL_DRAW_EVAL_BPS = 15e6


def _unbuilt_plan_fix(enc, bufs, saved_plan: bool = False) -> Optional[str]:
    """The plan edit, in the plan's spelling, that lets this worker build every fill of
    ``bufs``, with an example line per edit and its cost; None when one cannot be fixed by
    a plan key. ``saved_plan``: the edited fills ride only with eval-computed digests."""
    groups: Dict[tuple, list] = {}
    full = 0                         # bytes the edit turns into a full draw
    for pi, a in bufs:
        change = _unbuilt_plan_change(enc, a)
        if not change:
            return None
        verbs = tuple(v for k, v in (("fast", "set fast = false on"),
                                     ("wrap", "drop wrap from"))
                      if k in change)
        if "fast" in change and a.get("init") in ("randn", "rand", "randbytes"):
            full += _storage_bytes(a)
        groups.setdefault(verbs, []).append((pi, a, change))
    if not groups:
        return None
    parts = []
    for verbs, rows in groups.items():
        pi, a, change = rows[0]
        who = _and([_arg_name(r[0]) or f"param {r[0]}" for r in rows])
        parts.append(
            f"{' and '.join(verbs)} the {'fill' if len(rows) == 1 else 'fills'} of {who} in the "
            f"plan's [args] (e.g. {_plan_fill_example(a, pi, **change)}; in an args_spec JSON row: "
            + ", ".join(('"fast": false' if k == "fast" else
                         f'no "{k}"') for k in change) + ")")
    notes = ["that draws other bytes, so the plan's fill digests change when it is evaluated again"]
    if any("wrap" in r[2] for rows in groups.values() for r in rows):
        notes.append("without wrap an index fill runs 0..n-1 instead of "
                     "repeating its period, other values")
    if full >= (64 << 20):
        secs = full / _FULL_DRAW_EVAL_BPS
        note = (f"the full draw is slow: evaluating {full / 1e9:.2f} GB of "
                f"it takes about {secs:.0f} s on a loaded host (~{_FULL_DRAW_EVAL_BPS / 1e6:.0f} MB/s)")
        if secs > 30:
            note += (", past the 30 s plan-evaluation wall, so raise "
                     "KSCOPE_PLAN_EVAL_TIMEOUT_S (up to 600; a serve op still stops near 300 s)")
        notes.append(note + ", and the worker redraws it at that speed on every dispatch")
    return (" and ".join(parts)
            + (", then run from that saved plan, whose fill digests let them ride" if saved_plan else "")
            + " (" + "; ".join(notes) + ")")


def _unbuilt_fixes(plan) -> List[str]:
    """Ways past the expansion cap for the fills this plan's worker cannot build: a worker
    that builds them, and the plan edit for all of them at once, offered only when the whole
    spec then passes from a saved plan."""
    fixes = ["redeploy the KernelBox worker (the fast route: a current "
             "one advertises every pattern and tuning key this host sends, "
             "and builds the mix fill at memory speed)"]
    enc = plan.enc
    edited = list(plan.spec or ())
    for pi, a in plan.unbuilt:
        change = _unbuilt_plan_change(enc, a)
        if change:
            edited[pi] = {k: v for k, v in a.items() if not (k in change and change[k] is None)}
            edited[pi].update({k: v for k, v in change.items() if v is not None})
    fixed = compile_seeds(edited, enc)
    if fixed.totals.planned > _EXPAND_MAX_BYTES:
        return fixes
    # without digests the edited fills may still expand here (small, or worker-built off)
    edit = _unbuilt_plan_fix(enc, plan.unbuilt, saved_plan=fixed.totals.now > _EXPAND_MAX_BYTES)
    if edit is not None:
        fixes.append(edit)
    return fixes


def _recipe_tier_refusal(a: dict, pi: int, init: str, enc) -> str:
    """The refusal for a generated fill over the value-carrying cap that ``enc`` cannot
    rebuild: every missing capability at once, and the fix that follows. The dispatch's tier
    guard and the value trace share these words."""
    miss = _missing_tuning(enc, a)
    lacks = []
    if init not in enc.patterns:
        lacks.append("the pattern (capability run_cubin_seed_patterns)")
    if miss:
        lacks.append(f"the fill key(s) {miss} (capability run_cubin_seed_tuning)")
    if init not in enc.patterns:
        fix = (f"use a worker that advertises {'them' if miss else 'it'}, or shrink the buffer")
    else:
        fix = (f"update the worker, drop {[k for k in miss if ':' not in k]} "
               "from the fill" if [k for k in miss if ":" not in k] else
               "update the worker, set fast = false (the full draw)")
        fix += ", or shrink the buffer"
    return (f"param {pi}: {a['count']} {a['elem']} elements of generated "
            f"fill {init!r} cannot ride as a recipe — this worker does not "
            f"advertise {' and '.join(lacks)}, so the seed would ship as "
            f"literal data over the {sasspatch._MAX_BUF_ELEMS}-element value-carrying cap; {fix}")


def _storage_bytes(a):
    return int(a["count"]) * ELEM_BYTES.get(a["elem"], 8)


class HostBytes(NamedTuple):
    """Bytes a seed is built from on this host, on each route a run can take."""
    now: int            # the spec as it stands
    planned: int        # from a saved plan, whose fill digests let understood recipes ride
    transformed: int    # under an input transform, which rewrites every seed here


class SeedRow:
    """One buffer's finalized route facts; bytes and digests resolve later."""

    def __init__(self, pi, a, enc, floor, transformed):
        self.param, self.spec, self.enc = pi, a, enc
        self.transformed = transformed
        self.nbytes = _storage_bytes(a)
        init = a.get("init", "zero")
        self.zero = init == "zero" or (init == "constant" and _zero_constant(a.get("value", 0)))
        self.packed = isinstance(a.get("pack"), dict)
        self.recorded = _has_row_digest(a)
        self.understood = enc is not None and _recipe_understood(enc, a, init)
        # an artifact's bytes are on KernelBox (put_artifact): none are drawn or shipped here
        self.artifact = a.get("artifact") if init == sasspatch.ARTIFACT_INIT else None
        generated = (not self.zero and init != "bytes" and init not in _page_side.FILLS
                     and self.artifact is None)
        # drawing the fill here costs generated_bytes; shipping its bytes, literal_bytes
        self.generated_bytes = self.nbytes if generated else 0
        self.literal_bytes = 0 if init in _page_side.FILLS or self.artifact else self.nbytes
        self.worker = (floor is not None and self.understood and generated
                       and not self.packed and not self.recorded and self.nbytes >= floor)
        trusted = enc is None or self.understood
        self.costs = HostBytes(
            now=0 if (self.recorded and trusted) or self.worker else self.generated_bytes,
            planned=0 if trusted or self.worker else self.generated_bytes,
            transformed=self.literal_bytes)
        self._recipe = None

    def recipe(self):
        if self._recipe is None:
            self._recipe = _recipe_for(self.spec, self.param)
        return self._recipe

    def tier_refusal(self):
        a, pi = self.spec, self.param
        init = a.get("init", "zero")
        if (self.zero or init == "bytes" or self.artifact
                or a["count"] <= sasspatch._MAX_BUF_ELEMS):
            return None
        if self.transformed:
            return (f"param {pi}: {a['count']} {a['elem']} elements of "
                    f"generated fill {init!r} cannot ride as a recipe — "
                    "the input transform rewrites the seed bytes host-side, "
                    "so they would ship as literal data over the "
                    f"{sasspatch._MAX_BUF_ELEMS}-element value-carrying "
                    "cap; drop the input_transform for this run, or shrink the buffer")
        return None if self.understood else _recipe_tier_refusal(a, pi, init, self.enc)

    def stream_digest(self, alg="sha256"):
        if (not self.understood or self.recorded or self.packed
                or not self.generated_bytes
                or self.nbytes < min(_STREAM_DIGEST_MIN_BYTES, _EXPAND_MAX_BYTES + 1)):
            return None
        sp = _seed_patterns_mod()
        if not _recipe_streams(sp, self.recipe()):
            return None
        try:
            return sp.recipe_digest_of(self.recipe(), [alg], nbytes=self.nbytes)[alg]
        except ValueError as e:
            raise SeedDigestRefusal(f"param {self.param}: {e}") from None

    def wire(self, *, algs=None, identity=False, worker=False):
        if self.transformed:
            return None
        if self.artifact:
            # bound on the worker, which checks each shard's sha256 and echoes the handle; a
            # worker without the binding leaves it to _seed_bytes_unchecked's refusal
            if not getattr(self.enc, "artifacts", False):
                return None
            return ({"artifact": self.artifact, "elem": self.spec["elem"]},
                    {"source": "artifact", "artifact": self.artifact})
        if self.zero:
            _check_zero_digest(self.spec, self.param)
            return {"fill": "zeros"}, {"source": "zeros"}
        digest = _row_digest(self.spec)
        if digest and self.understood:
            digest = _worker_digest(self.enc, digest, self.recipe(), self.param, algs)
        elif identity:
            digest = self.stream_digest()
        if digest and self.understood:
            wire = dict(self.recipe())
            wire.update(_dg.recipe_wire(digest))
            return wire, _pattern_expect(digest)
        if worker and self.worker:
            wire = dict(self.recipe())
            key = hashlib.sha256(json.dumps(wire, sort_keys=True, default=str).encode()).hexdigest()
            return wire, {"source": "pattern", "sha256": None, "digest": None,
                          "worker_built": True, "recipe_key": key, "param": self.param}
        return None


_STREAM_DIGEST_MIN_BYTES = 1 << 20


class SeedPlan:
    """Ordered final seed facts shared by expansion checks and wire producers."""

    def __init__(self, args_spec, enc, transformed=False):
        self.spec, self.enc, self.transformed = args_spec, enc, transformed
        floor = worker_seed_min_bytes()
        self.rows = {pi: SeedRow(pi, a, enc, floor, transformed)
                     for pi, a in enumerate(args_spec or ())
                     if isinstance(a, dict) and a.get("kind") == "buffer"}
        self.groups, self.unbuilt, self.totals = {}, [], HostBytes(0, 0, 0)
        self.packed_of, self.group_members, self.group_bytes = {}, {}, {}
        for row in self.rows.values():
            if row.packed:
                pack = row.spec["pack"]
                group = pack.get("group")
                self.packed_of[row.param] = (group, int(pack.get("offset", 0)))
                self.group_members.setdefault(group, []).append(row.param)
                self.group_bytes[group] = int(pack.get("bytes", 0))
                # a group is built here on every route, once, at its full size
                row.costs = HostBytes(*(0 if group in self.groups
                                        else int(pack.get("bytes", 0)),) * 3)
                self.groups.setdefault(group, row.costs.now)
            elif enc is not None and row.generated_bytes and not row.understood:
                self.unbuilt.append((row.param, row.spec))
            self.totals = HostBytes(*(a + b for a, b in zip(self.totals, row.costs)))

    @property
    def pack_layout(self):
        return self.packed_of, self.group_members, self.group_bytes

    def fast_wires(self, *, algs=None, identity=False, worker=False):
        return {pi: row.wire(algs=algs, identity=identity, worker=worker)
                for pi, row in self.rows.items() if not row.packed}

    def host_bytes(self, fast_wires):
        return list(self.groups.values()) + [row.nbytes for pi, row in self.rows.items()
                                            if not row.packed and fast_wires.get(pi) is None]

    def routes(self, transformed=None):
        transformed = self.transformed if transformed is None else transformed
        plain = self.totals.now <= _EXPAND_MAX_BYTES
        planned = self.totals.planned <= _EXPAND_MAX_BYTES
        routes = []
        if transformed:
            if plain:
                routes.append("run without the input transform")
            elif planned:
                routes.append("run without the input transform and from a saved "
                              "plan, so each fill's eval-computed sha rides and the worker builds it")
        elif planned:
            routes.append("run through a saved plan so each fill's eval-computed "
                          "sha rides and the worker builds it")
        return routes + ["shrink the buffers"]

    def row_refusal(self, pi):
        row = self.rows[pi]
        a, enc, transformed = row.spec, self.enc, self.transformed
        nb = row.literal_bytes if transformed else row.generated_bytes
        if nb <= _EXPAND_MAX_BYTES:
            return None
        init = a.get("init", "zero")
        fix = " or ".join(self.routes())
        unbuilt = (enc is not None and row.generated_bytes and not row.understood)
        if unbuilt and not transformed:
            # Not a hash: the worker cannot build these bytes, so name each capability it
            # lacks and the plan key that makes it build them (a pre-fast:mix worker and
            # the Llama plan's 1.46 GB randn).
            return (f"param {pi}: expansion of {nb} bytes at dispatch — this "
                    f"worker cannot build {_arg_name(pi) or f'param {pi}'}'s {init!r} fill from its "
                    f"recipe ({_unbuilt_cause(enc, a)}), so its "
                    f"{a['count']}-element {a['elem']} bytes would be built host-side and shipped; "
                    + ", or ".join(
                        _unbuilt_fixes(self)
                        # a saved plan cannot help: this buffer alone is over
                        + [r for r in self.routes(False)
                           if "saved plan" not in r])
                    + f" (cap {_EXPAND_MAX_BYTES} bytes, KSCOPE_DISPATCH_EXPAND_MAX_BYTES)")
        if unbuilt:
            fix += (f" (this worker does not build {init!r} fills from this "
                    f"recipe: {_unbuilt_cause(enc, a)}, so a saved plan's sha would not let it ride)")
        if transformed:
            return (f"param {pi}: expansion of {nb} bytes at dispatch — the "
                    "input transform rewrites the "
                    f"{a['count']}-element {a['elem']} {init!r} fill host-side, "
                    f"so it is materialized whatever its sha; {fix} (cap "
                    f"{_EXPAND_MAX_BYTES} bytes, KSCOPE_DISPATCH_EXPAND_MAX_BYTES)")
        return (f"param {pi}: expansion of {nb} bytes at dispatch — a "
                f"{a['count']}-element {a['elem']} {init!r} fill with no "
                "usable eval-computed fill sha would be materialized host-side "
                f"just to hash it; {fix} (cap "
                f"{_EXPAND_MAX_BYTES} bytes, KSCOPE_DISPATCH_EXPAND_MAX_BYTES)")

    def refusal(self):
        def over(total):
            # Each buffer may pass the per-buffer cap while their sum does not (two 256 MiB
            # lis buffers materialize 512 MiB). Only routes that pass for the whole spec on
            # this worker are offered.
            if total <= _EXPAND_MAX_BYTES:
                return None
            routes = self.routes()
            unbuilt = [f"param {pi}'s {str(a.get('init', 'zero'))!r} fill"
                       for pi, a in self.unbuilt]
            if unbuilt:
                # as the per-buffer refusal says it, naming the buffers
                one, names = len(unbuilt) == 1, _and(unbuilt)
                lack = "; ".join((_unbuilt_cause(self.enc, a) if one else
                                  f"param {pi}: {_unbuilt_cause(self.enc, a)}")
                                 for pi, a in self.unbuilt)
                if not self.transformed:
                    # the worker that builds them and the plan edit, before shrinking
                    routes[-1:-1] = _unbuilt_fixes(self)
                planned = [i for i, r in enumerate(routes) if "saved plan" in r]
                if planned:
                    # no "all but": a packed member's group is built here on every route
                    routes[planned[0]] += (
                        f" (though not {names}: this worker cannot build "
                        f"{'its recipe' if one else 'their recipes'}; {lack})")
                else:
                    routes[-1] += (
                        f" (this worker does not build {names} from "
                        f"{'its recipe' if one else 'their recipes'}: {lack}, "
                        f"so a saved plan's sha would not let {'it' if one else 'them'} ride)")
            fix = " or ".join(routes)
            return (f"the buffers materialized host-side at dispatch total "
                    f"{total} bytes, over the {_EXPAND_MAX_BYTES}-byte cap "
                    f"(KSCOPE_DISPATCH_EXPAND_MAX_BYTES): {fix}")
        total = 0
        for pi, row in self.rows.items():
            cost = row.costs.transformed if self.transformed else row.costs.now
            if not row.packed and cost:
                why = self.row_refusal(pi)
                if why is not None:
                    return why
            total += cost
            why = over(total)
            if why is not None:
                return why
        return None


def compile_seeds(args_spec, enc, *, transformed=False):
    return SeedPlan(args_spec, enc, transformed)


def quant_spec_refusal(args_spec: List[dict]) -> Optional[str]:
    """The quantized fills' layout check, run wherever the spec is validated (sasspatch never
    imports kernelbox, so a dry run could pass what the worker refuses)."""
    sp = _seed_patterns_mod()
    for pi, a in enumerate(args_spec):
        if a.get("kind") != "buffer":
            continue
        init = a.get("init", "zero")
        if init not in getattr(sp, "QUANT_PATTERNS", ()):
            continue
        try:
            sp.quant_params(init, int(a["count"]), salt=fill_salt(init, a, pi),
                            params=a.get("fill_params") or None,
                            label=f"param {pi}")
        except ValueError as e:
            return str(e)
    return None


def _zeros_sha256(nbytes: int) -> str:
    """sha256 of ``nbytes`` zero bytes in bounded memory."""
    return _dg.sha256_hex(_dg.of_zeros(nbytes, "sha256"))


def out_slot(oi) -> tuple:
    """``(output index, byte offset)`` of an ``out_index`` entry; only a packed member has one."""
    return oi if isinstance(oi, tuple) else (oi, 0)


def output_ptr(oi, extra: int = 0) -> dict:
    """The step param pointing at a buffer's output; the offset rides only when nonzero."""
    bi, off = out_slot(oi)
    p = {"ptr": "output", "idx": bi}
    if off + extra:
        p["offset"] = off + extra
    return p


def expand_param_bytes(a: dict, out_index: dict) -> List[dict]:
    """A ``param_bytes`` row -> step params every deployed worker has (docs/IMPORT_BINARY.md
    §8.6): ``{"bytes": b64}`` gaps between address sites and ``{"ptr": "output", "idx", 
    "offset"}`` sites. kernelbox packs bytes verbatim and pointers 8-aligned, and every site
    is 8-aligned, so the packed buffer is the patched blob byte for byte."""
    blob = _wire.decode_bytes(a["bytes_b64"], validate=True)
    if len(blob) != int(a["size"]):
        raise ValueError(f"the blob is {len(blob)} bytes, not {a['size']}")
    out: List[dict] = []
    cur = gap_bytes = 0
    for p in sorted(a["patches"], key=lambda q: int(q["at"])):
        at = int(p["at"])
        if at % 8 or at < cur or at + 8 > len(blob):
            raise ValueError(f"site {at} is not an 8-aligned, in-bounds, non-overlapping address site")
        if at > cur:
            out.append({"bytes": _wire.encode_bytes(blob[cur:at])})
            gap_bytes += at - cur
        out.append(output_ptr(out_index[int(p["buffer"])], int(p.get("offset") or 0)))
        cur = at + 8
    if cur < len(blob):
        out.append({"bytes": _wire.encode_bytes(blob[cur:])})
        gap_bytes += len(blob) - cur
    n_ptr = sum(1 for q in out if "ptr" in q)
    if gap_bytes + 8 * n_ptr != len(blob):
        raise ValueError(f"the expansion covers {gap_bytes} + 8 x {n_ptr} "
                         f"bytes, not the blob's {len(blob)}")
    return out
