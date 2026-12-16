"""bench_pair: two different kernels of one artifact timed against each other in ONE
run_cubin dispatch, in ABBA rounds, so that both run on one board (the design
is docs/SAME_BOARD_COMPARE.md, whose section numbers the comments below cite).

:func:`_op_bench_pair` is the op. :func:`dispatch_pair` checks the request, resolves
one bench for both sides, exports each side as a single run of it would be sent,
checks the pair before the GPU is spent, lays out A0 B0 and the round copies, sends
them as one batch, and checks that every item came back on one GPU (build step 1). It
ends at :class:`PairBatch`, the decoded and GPU-checked results, or a refusal.
serve/pair_verdict.py judges the batch (the outputs, the work, the timing call and its
gates, build step 2), and :func:`_store` keeps the pair as one run row, a run file per
side and two ledger rows.
"""
from __future__ import annotations

import hashlib
import math
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .launch_request_ops import LAUNCH_REQUEST_KEYS
from .validate import _ms, _req_name, refuse
from rsi_core import mcp as _mcp

__all__ = ["PAIR_KEYS", "PAIR_SIDE_KEYS", "PairBatch", "PairSide", "dispatch_pair",
           "run_pair", "_op_bench_pair"] + ["VOUCH_KEYS", "PairVouch"]      # PAIR_VOUCH

# Every key a pair takes (section 4.2). wait_s is the dispatcher's (serve/run_pending.py).
# "work" (WORK_DIFFERS_OPT_IN: may be dropped; the note in
# serve/pair_verdict.py lists every line it touches)
PAIR_KEYS = frozenset({"name", "a", "b", "bench", "phased_timing", "rounds", "outputs",
                       "gpu_type", "timeout", "wait_s", "download_files",
                       "placement_wait_s"} | {"work"}
                      | {"vouch"})      # PAIR_VOUCH
# Launch keys that belong to the pair, so each has one place to be said. A side that
# names one refuses with unknown_key; "name" is there because both sides are functions
# of one artifact (section 12, question 1).
PAIR_OWNED_KEYS = frozenset({"name", "gpu_type", "timeout", "bench", "cubins"})
# What a side object takes: a single run's launch keys, minus the pair's own, and minus the
# determinism check, which a pair's timed copies drop and its verdict never reads (run {repeat}
# checks a side alone).
PAIR_SIDE_KEYS = frozenset(LAUNCH_REQUEST_KEYS - PAIR_OWNED_KEYS - {"repeat"})

SIDES = ("a", "b")
ROUNDS_MIN, ROUNDS_MAX = 2, 16
OUTPUTS = ("each", "same")

# PAIR_VOUCH (section 13.2, droppable as work: "differs" is): a
# vouch runs each side's own build once more, untimed, at these launch keys and nothing
# else, after every timed item. Every line it touches carries the marker; the note beside
# serve/pair_verdict.py:PAIR_VOUCH lists them.
VOUCH_KEYS = frozenset({"plan", "shape", "dims", "args", "input", "grid", "block", "shmem",
                        "cooperative"})
# the vouch's refusals (section 13.2), all before the GPU is spent but the in-dispatch
# byte check of pair_vouch_cubin_differs
PAIR_VOUCH_REFUSED = "pair_vouch_refused"
PAIR_VOUCH_CUBIN_DIFFERS = "pair_vouch_cubin_differs"
PAIR_VOUCH_UNCHECKED = "pair_vouch_unchecked"
PAIR_VOUCH_PARTIAL = "pair_vouch_partial"
VOUCH = "vouch"         # PAIR_VOUCH: the round slot of a vouch item in a layout
# PAIR_VOUCH: the launch keys a vouch takes from its side unless it sets them itself, so a
# check at another size keeps the timed launch's block and cooperative mode
VOUCH_CARRIED = ("block", "cooperative")

# no-call reasons the dispatch finds (section 7, last group); serve/pair_verdict.py has the rest
PAIR_GPU_UNKNOWN = "pair_gpu_unknown"
PAIR_TIMING_WITHHELD = "pair_timing_withheld"
PAIR_ONE_ROUND = "pair_one_round"

_OP = "bench_pair"
# WORK_DIFFERS_OPT_IN: the word "work" below
# PAIR_VOUCH: the words "vouch" and "a vouch takes ..." below
_KEYS_HINT = ("help {tool: \"bench_pair\"} documents every key: a pair takes name, a, b, "
              "bench, rounds, outputs, work, vouch, gpu_type, timeout and wait_s; a side takes "
              "function and its own launch keys (patch_id, version_id, plan, shape, dims, args, "
              "input, grid, block, shmem, cooperative, stored_launch); a vouch takes plan, "
              "shape, dims, args, input, grid, block, shmem and cooperative, for both sides "
              "or per side as {a}, {b} or {a, b}")


@dataclass
class PairSide:
    """One side as exported: the item a single run of it would send (section 5, step 2)."""
    name: str            # "a" or "b"
    request: dict        # what export_request was asked, cubins "ref" when the item was big
    export: dict         # export_request's reply
    judge: dict          # its _judge block: symbol, wire args, ctx, params, tolerances
    item: dict           # round 0's item as it was dispatched


@dataclass
class PairVouch:
    """PAIR_VOUCH: one side's vouch item (section 13.2): its side's own build exported at
    the vouch's launch keys, untimed and read back whole, and what came back."""
    side: PairSide       # the vouch export, as a side is exported
    result: Optional[dict] = None    # the raw worker result
    run: object = None               # its decoded RunResult
    echo: Optional[str] = None       # the worker's echo of the cubin it loaded, if any
    # why the side's items as sent, and the worker's echoes, do not show that the vouch ran
    # the very cubin the timed items ran (None when they do); and (echoed, items) over the
    # side's timed items and its vouch
    unproven: Optional[str] = None
    echoes: Tuple[int, int] = (0, 0)


@dataclass
class PairBatch:
    """The pair's one dispatch, decoded and GPU-checked: what step 2 judges.

    ``items``, ``layout``, ``results`` and ``runs`` are in dispatch order, A0 B0 and
    then the round copies: the timed items only. ``runs`` are mcp_exec.decode_results'
    RunResults (a copy is decoded with its side's ctx and no readback). ``bench_rounds``
    is timing_verdict.bench_rounds_block over every timed item, with the sides named "a"
    and "b". ``one_round``, ``no_call`` and ``withheld`` are each None or ``{why_code,
    why, ...}``. ``vouch`` (PAIR_VOUCH) is None, or each side's :class:`PairVouch`, whose
    items went after every timed one; ``gpus`` covers them too."""
    sides: Dict[str, PairSide]
    bench: dict
    bench_from: str                  # "request", "plans" or "default"
    outputs: str                     # "each" or "same"
    rounds_asked: int
    gpu_type: Optional[str]
    items: List[dict]
    layout: List[Tuple[str, int]]    # (side, round) of each item
    results: List[dict]
    runs: list
    gpus: dict                       # mcp_result.batch_gpus over every item
    bench_rounds: dict
    one_round: Optional[dict]
    no_call: Optional[dict]
    withheld: Optional[dict]
    elapsed_ms: int
    vouch: Optional[Dict[str, PairVouch]] = None     # PAIR_VOUCH
    # what the request's phased_timing choice did to the bench (serve/phased_timing_bench.py)
    bench_note: Optional[str] = None


def _bad(msg: str, **extra):
    return refuse(400, "request", "bad_request", msg, hint=_KEYS_HINT, **extra)


def _check_request(body) -> Optional[Tuple[int, dict]]:
    """Section 5, step 1: the request's own shape, before anything is built."""
    from .validate import unknown_keys
    if not isinstance(body, dict):
        return _bad("the request body must be a JSON object")
    bad = unknown_keys(body, PAIR_KEYS, _OP)
    if bad is not None:
        return bad[0], dict(bad[1], hint=_KEYS_HINT)
    if not isinstance(body.get("name"), str) or not body["name"]:
        return _bad("'name' is required: the artifact both sides are functions of")
    _name, why = _req_name(body)
    if why is not None:
        return _bad(why[1].get("error") or "'name' is not an artifact name")
    rounds = body.get("rounds", 4)
    if isinstance(rounds, bool) or not isinstance(rounds, int) \
            or not ROUNDS_MIN <= rounds <= ROUNDS_MAX or rounds % 2:
        return _bad(f"'rounds' must be an even int in [{ROUNDS_MIN}, {ROUNDS_MAX}] (ABBA "
                    "rounds in the one dispatch, so each side runs first equally often); "
                    f"got {rounds!r}")
    if not isinstance(body.get("download_files", False), bool):
        return _bad("'download_files' must be a boolean: true when the page saves the sides' "
                    ".h5 files as soon as they exist")
    if body.get("outputs", "each") not in OUTPUTS:
        return _bad("'outputs' must be \"each\" (each side against its own plan's checks) "
                    "or \"same\" (b's outputs also against a's)")
    if body.get("work", "same") not in ("same", "differs"):     # WORK_DIFFERS_OPT_IN
        return _bad("'work' must be \"same\" (the default: a call needs both sides to do the "
                    "same work) or \"differs\" (a call although they do not, with a caveat)")
    bench = body.get("bench", True)
    if bench is not True and not isinstance(bench, dict):
        return _bad("'bench' must be true (both sides' plans decide, alike) or a bench "
                    "object: a pair is always timed")
    # run's own checks of the pair's keys, here so that a refusal never names a side
    from .run.gpu import validated_gpu_type
    from .run.prepare import launch_timeout
    for key, check in (("gpu_type", lambda: validated_gpu_type(body, None)),
                       ("timeout", lambda: launch_timeout(body))):
        if body.get(key) is not None:
            _v, why = check()
            if why is not None:
                return _bad(str(why[1].get("error")))
    for s in SIDES:
        side = body.get(s)
        if not isinstance(side, dict):
            return _bad(f"'{s}' is required and must be an object: one side's launch, "
                        "at least its function")
        extra = sorted(k for k in side if k not in PAIR_SIDE_KEYS)
        if extra:
            owned = [k for k in extra if k in PAIR_OWNED_KEYS]
            return refuse(400, "request", "unknown_key",
                          f"/api/{_OP}: side '{s}' takes no key(s) {extra}"
                          + (f"; {', '.join(owned)} belong(s) to the pair and is said once, "
                             "outside both sides" if owned else "")
                          + ("; both sides are functions of the one artifact 'name', so put the "
                             "other kernel's function in its source (propose_version) to pair "
                             "them, while run {same_as: <run_id>} checks outputs across "
                             "artifacts" if "name" in extra else ""),
                          hint=_KEYS_HINT, side=s,
                          detail={"unknown": extra, "allowed": sorted(PAIR_SIDE_KEYS)})
        if not isinstance(side.get("function"), str) or not side["function"]:
            return _bad(f"side '{s}' needs 'function': the kernel it runs", side=s)
    return _check_vouch(body)       # PAIR_VOUCH


def _vouch_of(body: dict, s: str) -> Optional[dict]:     # PAIR_VOUCH
    """PAIR_VOUCH: side ``s``'s vouch launch keys, or None when that side has no vouch.
    One object is both sides' vouch; ``{a}``, ``{b}`` or ``{a, b}`` vouches per side."""
    v = body.get("vouch")
    if not isinstance(v, dict):
        return None
    if "a" in v or "b" in v:
        return v.get(s) if isinstance(v.get(s), dict) else None
    return v


def _check_vouch(body: dict) -> Optional[Tuple[int, dict]]:     # PAIR_VOUCH
    """PAIR_VOUCH: the vouch's own shape (section 13.2): one object of launch keys for
    both sides, or per side as ``{a}``, ``{b}`` or ``{a, b}``, so a pair can vouch only
    the side that needs it. Under ``outputs: "same"`` the vouch compares b's vouch with
    a's, so it needs both. A vouch always runs its side's own build, so it takes no
    subject key, and it never takes a key that is the pair's."""
    if body.get("vouch") is None:
        return None
    v = body["vouch"]
    if not isinstance(v, dict):
        return _bad("'vouch' must be an object of launch keys for both sides (e.g. {shape: "
                    "\"check\"}), or per side as {a: {...}}, {b: {...}} or both")
    per_side = "a" in v or "b" in v
    if per_side:
        extra = sorted(k for k in v if k not in SIDES)
        if extra:
            return refuse(400, "request", "unknown_key",
                          f"/api/{_OP}: a vouch given per side ({{a}}, {{b}} or {{a, b}}) takes "
                          f"no other key(s) {extra}", hint=_KEYS_HINT,
                          detail={"unknown": extra, "allowed": list(SIDES)})
        bad = [s for s in SIDES if s in v and not isinstance(v[s], dict)]
        if bad:
            return _bad(f"vouch.{bad[0]} must be an object of launch keys")
        if body.get("outputs") == "same" and not all(s in v for s in SIDES):
            return _bad("under outputs \"same\" a vouch compares b's vouch outputs with a's, "
                        "so it needs both sides: give one object, or {a, b}")
    for s in SIDES:
        if per_side and s not in v:
            continue
        o = v[s] if per_side else v
        extra = sorted(k for k in o if k not in VOUCH_KEYS)
        if extra:
            subject = [k for k in extra if k in ("function", "patch_id", "version_id",
                                                 "stored_launch")]
            owned = [k for k in extra if k in PAIR_OWNED_KEYS]
            words = [f"/api/{_OP}: {'vouch.' + s if per_side else 'vouch'} takes only launch "
                     f"keys ({', '.join(sorted(VOUCH_KEYS))}), not {extra}"]
            if subject:
                words.append(f"{', '.join(subject)}: a vouch always runs its side's own build "
                             "and inherits none of the side's launch keys")
            if owned:
                words.append(f"{', '.join(owned)} belong(s) to the pair")
            return refuse(400, "request", "unknown_key", "; ".join(words), hint=_KEYS_HINT,
                          **({"side": s} if per_side else {}),
                          detail={"unknown": extra, "allowed": sorted(VOUCH_KEYS)})
        if not per_side:
            break
    return None


def _boundary_refusal() -> Optional[Tuple[int, dict]]:
    """``no_boundary`` in the sweep's words, before anything is exported."""
    from .. import kbox_client
    ok, why = _mcp.configured()
    if ok:
        return None
    why, hint = kbox_client.unconfigured_words(why)
    return refuse(200, "mcp-config", "no_boundary",
                  "bench_pair runs on a GPU through the KernelBox MCP boundary, which is "
                  f"not configured: {why}", hint=hint)


def _side_refused(s: str, code: int, got) -> Tuple[int, dict]:
    """``pair_side_refused``, carrying the side's own code, error and hint."""
    got = got if isinstance(got, dict) else {}
    return refuse(code if isinstance(code, int) and code >= 400 else 409,
                  got.get("stage") or "request", "pair_side_refused",
                  f"side {s}'s own launch refused ({got.get('code') or 'refused'}): "
                  + str(got.get("error") or "no reason given"),
                  hint=got.get("hint"), side=s, side_code=got.get("code"),
                  side_error=got.get("error"),
                  **({"side_detail": got["detail"]} if got.get("detail") else {}))


def _plan_bench(cfg, name: str, side: dict, implied: Optional[list] = None,
                phased: Optional[list] = None):
    """The bench table of one side's plan as a run of that side reads it -> ``(table or
    None, refusal)``; None when the plan has none or the side runs without one. ``phased``
    gains a mixed table's Power phases (plan_eval.split_bench), which phased_timing "plan" runs."""
    from .run import artifact_function_names, plan_layer, normalize_plan_ref
    ref, why = normalize_plan_ref(side.get("plan", True), side.get("shape"))
    if why is not None:
        return None, why
    wire, why = plan_layer(cfg, name, side["function"], ref,
                            artifact_function_names(cfg, name), evaluate=True)
    if why is not None:
        return None, why
    bench = (wire or {}).get("bench")
    if implied is not None and isinstance((wire or {}).get("bench_implied"), list):
        # the keys bench_wire added to the plan's table, which phased_timing "off" takes out
        implied.extend(wire["bench_implied"])
    if phased is not None and (wire or {}).get("bench_phased") is not None:
        phased.append(wire["bench_phased"])
    return (dict(bench) if isinstance(bench, dict) else None), None


def _resolve_bench(cfg, body: dict):
    """One concrete bench object for both sides (section 4.2) -> ``(bench, from, refusal,
    bench_note)``, under the request's ``phased_timing`` choice (serve/phased_timing_bench.py),
    which each side's plan table meets as a run of that side would, and the note says what the
    choice did.

    ``bench: true`` must never reach a side's export, because run replaces it with that
    side's own plan table, and the paired verdict needs both sides timed alike."""
    from ..plan_eval import DEFAULT_BENCH
    from .phased_timing_bench import choice_refusal, wire_bench
    bad = choice_refusal(body)
    if bad is not None:
        return None, None, bad, None
    asked = body.get("bench", True)
    if isinstance(asked, dict):
        wired, note, bad = wire_bench(body, asked)
        if bad is not None:
            return None, None, _bad(bad[1]["error"]), None
        return wired, "request", None, note
    tables, benches, notes = {}, {}, {}
    for s in SIDES:
        implied: list = []
        phased: list = []
        table, why = _plan_bench(cfg, body["name"], body[s], implied, phased)
        if why is not None:
            return None, None, _side_refused(s, why[0], why[1]), None
        tables[s] = table
        # what a run of this side would time with: a plan without a table times with
        # DEFAULT_BENCH, so bench = true and no table at all time alike
        benches[s], notes[s], bad = wire_bench(
            body, table if table is not None else DEFAULT_BENCH,
            from_plan=table is not None, plan_wire={"bench_implied": implied, "bench": table,
                       "bench_phased": phased[0] if phased else None})
        if bad is not None:
            return None, None, _side_refused(s, bad[0], bad[1]), None
    if benches["a"] == benches["b"]:
        said = [notes[s] for s in SIDES if notes[s]]
        # one note when the choice did the same to both sides, else each side's by name
        note = (said[0] if len(said) == 2 and said[0] == said[1]
                else "; ".join(f"side {s}: {notes[s]}" for s in SIDES if notes[s]) or None)
        return dict(benches["a"]), ("default" if tables["a"] is None
                                    and tables["b"] is None else "plans"), None, note
    said = "; ".join(f"{s}: {benches[s]}" + ("" if tables[s] is not None
                                             else " (no bench table, so the default)")
                     for s in SIDES)
    return None, None, refuse(
        409, "plan", "pair_bench_differs",
        f"the two sides' plans time differently ({said}), and the paired verdict needs "
        "both sides timed the same way (L2 mode, warm-up and launches per sample)",
        hint="pass 'bench' as an object, e.g. bench: {benchtime: 0.25, warmup: 10}",
        benches=benches), None


def _cubin_of(item: dict, staged_blobs: dict) -> Optional[bytes]:
    """The bytes of an item's kernel cubin, inline or staged in this scope, or None."""
    from .launch_request_ops import _item_cubin_bytes
    c = (item.get("cubins") or [None])[0]
    if isinstance(c, dict) and isinstance(c.get("sha256"), str) and "data_z64" not in c:
        return staged_blobs.get(c["sha256"])
    try:
        blobs, _odd = _item_cubin_bytes({"cubins": [c]})
    except (ValueError, TypeError):
        return None
    return blobs[0] if blobs else None


def _catalog_arches() -> Optional[list]:
    """``[(gpu_type, sm_arch)]`` of every GPU that can be picked: the cached catalog,
    else the in-tree one; None when neither reads."""
    from ..launch import gpu as _gpu
    gpus = _gpu.cached_gpus()
    if gpus:
        return [(g.get("gpu_type"), g.get("sm_arch")) for g in gpus
                if isinstance(g, dict) and g.get("sm_arch") and g.get("selectable") is not False]
    try:
        cat = _gpu.in_tree_catalog()
        return [(t, cat.gpu_type_to_sm_arch(t)) for t in cat.catalog_gpu_types()]
    except (ImportError, ValueError, LookupError, OSError):
        return None


def _arch_refusal(cubins: Dict[str, Optional[bytes]]) -> Optional[Tuple[int, dict]]:
    """``pair_arch_mismatch`` when no GPU of the catalog loads both cubins. A cubin
    whose arch does not read, or no catalog at all, cannot tell, so the worker decides,
    as run's own preflight leaves it (launch/gpu.py:preflight_refusal)."""
    from ..launch.gpu import arch_accepts
    from .cubin_ref import _arch
    arch = {s: (_arch(b) if b else None) for s, b in cubins.items()}
    if not all(arch.values()):
        return None
    cat = _catalog_arches()
    if not cat:
        return None
    if any(arch_accepts(g, arch["a"]) and arch_accepts(g, arch["b"]) for _t, g in cat):
        return None
    return refuse(409, "plan", "pair_arch_mismatch",
                  f"no GPU loads both cubins: a is built for {arch['a']} and b for "
                  f"{arch['b']}, and the two sides must run in one dispatch on one GPU",
                  hint="rebuild one side for the other's GPU", arches=arch)


def _one_device(ta: Optional[str], tb: Optional[str]) -> bool:
    """Whether two sides' labels name the one GPU of a dedicated box: a local or SSH backend
    runs every label it marks selectable on its one device (the host serves its RTX 5070 as
    RTX-5070 and as its old RTX-PRO-6000), and None is its default."""
    from .validate import _boundary_catalog
    cat = _boundary_catalog()
    if cat is None or cat.get("gpu_backend") in (None, "modal") or cat.get("local_probe_error"):
        return False
    sel = {g.get("gpu_type") for g in cat.get("gpus") or []
           if isinstance(g, dict) and g.get("selectable") is not False}
    return all(t is None or t in sel for t in (ta, tb))


def _gpu_type_refusal(body: dict, exports: dict) -> Optional[Tuple[int, dict]]:
    """``pair_gpu_types_differ`` when the request names no GPU and the sides pick two."""
    if body.get("gpu_type") is not None:
        return None
    ta, tb = exports["a"].get("gpu_type"), exports["b"].get("gpu_type")
    if ta == tb or _one_device(ta, tb):
        return None
    return refuse(409, "plan", "pair_gpu_types_differ",
                  f"the request names no gpu_type, and the sides resolve to different GPUs "
                  f"(a: {ta or 'the server default'}, b: {tb or 'the server default'}, from "
                  "their plans or launch settings), but one dispatch runs on one GPU",
                  hint="pass 'gpu_type' for the pair", gpu_types={"a": ta, "b": tb})


def _inputs_refusal(judges: dict, vouch_judges: Optional[dict] = None
                    ) -> Optional[Tuple[int, dict]]:
    """``pair_inputs_too_large`` (section 5, step 5): a grouped session or the seed memo
    can keep both sides' buffers resident at once, so their sum is held to the per-run
    cap (section 12, question 7). On an ungrouped batch the sides never overlap, so this
    is conservative. A vouch item's buffers count too (PAIR_VOUCH, section 13.2)."""
    from ..launch import inputs as _inputs
    need = {s: _inputs.alloc_total_bytes(judges[s].get("args_spec") or []) for s in SIDES}
    vneed = {s: _inputs.alloc_total_bytes((vouch_judges or {}).get(s, {}).get("args_spec")
                                           or []) for s in SIDES}       # PAIR_VOUCH
    cap, setting = _inputs.run_total_cap()
    total = sum(need.values()) + sum(vneed.values())
    if total <= cap:
        return None
    return refuse(413, "request", "pair_inputs_too_large",
                  f"the two sides' buffers total {total:,} bytes (a "
                  f"{need['a']:,}, b {need['b']:,}"
                  + (f", their vouch items {sum(vneed.values()):,}" if vouch_judges else "")
                  + f"), over the per-run cap of {cap:,} "
                  f"({setting}), and one dispatch may hold both at once",
                  hint="a smaller shape", alloc_bytes=need, cap_bytes=cap,
                  **({"vouch_alloc_bytes": vneed} if vouch_judges else {}))


def _canonical(v):
    """A recipe value as its bytes would read it: -0.0 is not 0.0, and 1.0 is 1."""
    if isinstance(v, dict):
        return {k: _canonical(x) for k, x in sorted(v.items())}
    if isinstance(v, (list, tuple)):
        return [_canonical(x) for x in v]
    if isinstance(v, float) and not isinstance(v, bool):
        if math.isfinite(v) and v == int(v) and math.copysign(1.0, v) > 0:
            return int(v)
        return ["float", v.hex()]
    return v


def _seed_identity(seed, nbytes: int) -> Optional[dict]:
    """The identity of the bytes a wire seed puts in a buffer, or None when the wire names
    no bytes (a recipe the worker expands with no digest beside it)."""
    import base64
    import zlib
    from rsi_core import digest as _dg
    if not isinstance(seed, dict):
        return None
    if seed.get("fill") == "zeros":
        return {"zeros": nbytes}
    d = _dg.echo_digest(seed)
    if d is not None:
        return {"digest": d}
    if isinstance(seed.get("data_b64"), str):
        raw = base64.b64decode(seed["data_b64"])
        if seed.get("encoding") == "zlib+b64":
            raw = zlib.decompress(raw)
        return {"digest": "sha256:" + hashlib.sha256(raw).hexdigest()}
    return None


def _fill_identity(a: dict, pi: int, seed=None) -> dict:
    """What a buffer's starting bytes are: the digest of the bytes its wire seed carries,
    else a host-built fill's sha256, else its recipe. In a recipe the resolved salt counts
    unless the pattern ignores it (seed_policy.fill_salt salts some patterns by their
    argument index, so one plan fill at two positions differs, and an implicit salt equals
    the explicit one it resolves to)."""
    from ..abi import ELEM_BYTES
    from ..mcp_seeds import _recipe_for, _seed_bytes_unchecked
    from ..seed_policy import SALT_FREE_PATTERNS
    nbytes = int(a.get("count") or 0) * ELEM_BYTES.get(a.get("elem"), 8)
    got = _seed_identity(seed, nbytes)
    if got is not None:
        return got
    init = a.get("init", "zero")
    if init == "bytes":
        return {"digest": "sha256:"
                + hashlib.sha256(_seed_bytes_unchecked(a, pi)).hexdigest()}
    recipe = dict(_recipe_for(a, pi) or {})
    if init in SALT_FREE_PATTERNS:
        recipe.pop("salt", None)
    return {"recipe": _canonical(recipe)}


def _buffers(judge: dict, item: dict) -> Dict[str, dict]:
    """One side's buffers by name: whether the kernel writes it (as a compare judges it:
    by its signature, never a probe or a measured table), its elem, count, readback, and
    the wire seed it starts from (None for a pack member, whose group shares one)."""
    out = {}
    outs = item.get("outputs") or []
    index = (judge.get("ctx") or {}).get("out_index") or {}
    for pi, (a, m) in enumerate(zip(judge.get("args_spec") or [], judge.get("meta") or [])):
        if not isinstance(a, dict) or a.get("kind") != "buffer" or not isinstance(m, dict):
            continue
        role = m.get("sig_role", m.get("role"))
        oi = index.get(pi)
        seed = (outs[oi].get("seed") if isinstance(oi, int) and not isinstance(oi, bool)
                and 0 <= oi < len(outs) and isinstance(outs[oi], dict) else None)
        out[str(m.get("name"))] = {
            "param": pi,
            "written": role != "input" and not m.get("measured") and not a.get("probe"),
            "elem": a.get("elem"), "count": a.get("count"),
            "read_back": int(a.get("read_back") or 0), "a": a, "seed": seed}
    return out


def _same_outputs_refusal(judges: dict, items: dict) -> Optional[Tuple[int, dict]]:
    """The three preconditions of ``outputs: "same"`` (section 6.2), before dispatch:
    matching outputs, the same inputs and the same readback."""
    A, B = _buffers(judges["a"], items["a"]), _buffers(judges["b"], items["b"])
    wa = sorted(n for n, x in A.items() if x["written"])
    wb = sorted(n for n, x in B.items() if x["written"])

    def unmatched(words, buffers):
        return refuse(409, "plan", "pair_outputs_unmatched",
                      f"outputs: \"same\" compares b's outputs with a's by name, and {words}",
                      hint='use outputs: "each", which judges each side by its own plan',
                      buffers=buffers)
    if wa != wb:
        return unmatched(f"the sides write different buffers (a: {wa}, b: {wb})",
                         sorted(set(wa) ^ set(wb)))
    shape = [n for n in wa if (A[n]["elem"], A[n]["count"]) != (B[n]["elem"], B[n]["count"])]
    if shape:
        return unmatched("these outputs differ in element type or count: " + ", ".join(
            f"{n} (a {A[n]['elem']}[{A[n]['count']}], b {B[n]['elem']}[{B[n]['count']}])"
            for n in shape), shape)
    window = [n for n in wa if A[n]["read_back"] != B[n]["read_back"]]
    if window:
        return unmatched("the sides read back different windows of: " + ", ".join(
            f"{n} (a {A[n]['read_back']}, b {B[n]['read_back']} elements)" for n in window),
            window)
    # every buffer named alike, not only signature inputs: a kernel also reads a buffer
    # passed through a non-const pointer, an accumulator, an in-place buffer and the
    # unwritten part of an output, so its starting bytes must match too
    differ = []
    for n in sorted(set(A) & set(B)):
        try:
            same = (_fill_identity(A[n]["a"], A[n]["param"], A[n]["seed"])
                    == _fill_identity(B[n]["a"], B[n]["param"], B[n]["seed"]))
        except (ValueError, KeyError, TypeError):
            same = False        # a fill whose recipe does not read is not proven equal
        if not same:
            differ.append(n)
    if differ:
        return refuse(409, "plan", "pair_inputs_differ",
                      "outputs: \"same\" needs both sides to start from the same bytes, and "
                      f"these buffers start from different fills: {', '.join(differ)} (a fill "
                      "salted by its argument index differs at another position unless "
                      "it states a salt)",
                      hint='use outputs: "each", or give both plans the same fill (with an '
                           "explicit salt where the positions differ)",
                      buffers=differ)
    return None


# ------------------------------------------------------------------ PAIR_VOUCH

def _where(plan, shape) -> str:             # PAIR_VOUCH
    """Where a launch sat, in words: its shape, and its plan when that is not the main one
    (``plan check``, ``shape small``, ``plan check, shape small``)."""
    name = _bounded(plan.get("name")) if isinstance(plan, dict) else None
    shape = _bounded(shape)
    if shape and (not name or name == "main"):
        return f"shape {shape}"
    if name and shape:
        return f"plan {name}, shape {shape}"
    return f"plan {name}" if name else "its default launch"


def _bounded(name, n: int = 64):            # PAIR_VOUCH
    """A name as words carry it: whole up to ``n`` characters (a plan name's limit), so a
    sentence built from names has a known bound and is never cut where it matters."""
    if not isinstance(name, str) or len(name) <= n:
        return name
    return name[:n - 1] + "…"


def _short_sha(sha) -> str:                 # PAIR_VOUCH
    return sha[:12] if isinstance(sha, str) and sha else "none"


def _written_short(judge: dict, item: dict) -> Dict[int, int]:     # PAIR_VOUCH
    """PAIR_VOUCH: ``{param: count}`` of each buffer the kernel writes that is read back
    less than whole (written as serve/pair_ops.py:_buffers judges it)."""
    return {x["param"]: int(x["count"] or 0) for x in _buffers(judge, item).values()
            if x["written"] and x["read_back"] < int(x["count"] or 0)}


def _vouch_refused(s: str, code, got) -> Tuple[int, dict]:     # PAIR_VOUCH
    """PAIR_VOUCH: ``pair_vouch_refused``, carrying the vouch launch's own code, error
    and hint, as ``pair_side_refused`` carries a side's."""
    got = got if isinstance(got, dict) else {}
    return refuse(code if isinstance(code, int) and code >= 400 else 409,
                  got.get("stage") or "request", PAIR_VOUCH_REFUSED,
                  f"side {s}'s vouch launch refused ({got.get('code') or 'refused'}): "
                  + str(got.get("error") or "no reason given"),
                  hint=got.get("hint"), side=s, vouch_code=got.get("code"),
                  vouch_error=got.get("error"),
                  **({"vouch_detail": got["detail"]} if got.get("detail") else {}))


def _vouch_partial(s: str, why: str, hint: Optional[str] = None,
                   **extra) -> Tuple[int, dict]:     # PAIR_VOUCH
    return refuse(409, "plan", PAIR_VOUCH_PARTIAL,
                  f"side {s}'s vouch cannot judge everything it would vouch for: {why}",
                  hint=hint or "vouch at a smaller launch (a check plan or shape) whose "
                               "outputs fit a whole readback", side=s, **extra)


def _export_vouch(cfg, body: dict, s: str, shared: dict, context):     # PAIR_VOUCH
    """PAIR_VOUCH: side ``s``'s vouch item -> ``(PairSide, None)`` or ``(None, refusal)``.

    The side's own build (its function, patch and version, so its cubin) at the vouch's
    launch keys, plus the side's ``block`` and ``cooperative`` unless the vouch sets them
    (:data:`VOUCH_CARRIED`), with no bench, so the item is untimed. Every buffer the kernel
    writes is read back whole: an export that reads one back in part is asked again
    with that buffer's ``read_back`` at its count, and a launch that still cannot read
    it all back refuses ``pair_vouch_partial`` (section 13.2)."""
    from .sweep_ops import export_item
    side = body[s]
    v = _vouch_of(body, s) or {}
    req = dict(v, **{k: side[k] for k in ("function", "patch_id", "version_id") if k in side},
               # the side's block and cooperative mode, unless the vouch sets its own
               **{k: side[k] for k in VOUCH_CARRIED if k in side and k not in v},
               name=body["name"], **shared)
    short: Dict[int, int] = {}
    for again in (False, True):
        code, got, req = export_item(cfg, req, context=context)
        if not isinstance(got, dict) or not got.get("ok"):
            if again:
                # the export that reads every written buffer whole was refused, for a reason
                # other than its size (a readback past a limit is cut, never refused)
                return None, _vouch_partial(
                    s, f"the export that reads every buffer the kernel writes whole was refused: "
                       f"{got.get('error') if isinstance(got, dict) else got}",
                    vouch_code=got.get("code") if isinstance(got, dict) else None)
            return None, _vouch_refused(s, code, got)
        judge = got.get("_judge") if isinstance(got.get("_judge"), dict) else None
        if judge is None:
            return None, refuse(500, "request", PAIR_VOUCH_REFUSED,
                                f"side {s}'s vouch export carries no judge block, so its "
                                "result could not be read", side=s)
        item = got["submit"]["items"][0]
        short = _written_short(judge, item)
        if not short or again:
            break
        args = dict(req.get("args") or {})
        for pi, n in short.items():
            ent = args.get(str(pi))
            args[str(pi)] = dict(ent, read_back=n) if isinstance(ent, dict) else {"read_back": n}
        req = dict(req, args=args)
    if short:
        names = [str(judge["meta"][pi].get("name")) for pi in sorted(short)]
        return None, _vouch_partial(
            s, f"{', '.join(names)} would be read back only in part, so the vouch would judge "
               "less than the kernel wrote", buffers=names)
    item = {k: v for k, v in item.items() if k != "benchmark"}       # untimed
    return PairSide(s, req, got, judge, item), None


def _cubin_differs(s: str, why: str, found_at: str,
                   **extra) -> Tuple[int, dict]:     # PAIR_VOUCH
    """``pair_vouch_cubin_differs``: before the dispatch from the exports, or inside it
    from the worker's echo of the cubin each item loaded (``found_at``)."""
    code, stage = (409, "plan") if found_at == "request" else (502, "kernelbox-mcp")
    return refuse(code, stage, PAIR_VOUCH_CUBIN_DIFFERS,
                  f"side {s}'s vouch must run the very bytes its timed items ran, and "
                  f"{why}, so it would vouch for another cubin",
                  hint=("vouch with launch keys that leave the build alone (shape, dims, args "
                        "or a check plan of the same kernel); a plan that changes the build "
                        "or the cluster changes the bytes" if found_at == "request" else
                        "run it again, and if it repeats, report it as a KernelBox bug"),
                  side=s, found_at=found_at, **extra)


# PAIR_VOUCH
def _vouch_refusal(outputs: str, sides: Dict[str, PairSide],
                   vouches: Dict[str, PairSide]) -> Optional[Tuple[int, dict]]:
    """PAIR_VOUCH: the vouch's checks before the GPU is spent (section 13.2): the same
    cubin as its side, something to check under ``"each"``, and under ``"same"`` the
    preconditions of section 6.2 at the vouch launches."""
    for s in vouches:
        want = sides[s].judge.get("ctx") or {}
        got = vouches[s].judge.get("ctx") or {}
        differ = [k for k in ("source_cubin_sha256", "cubin_sha256") if want.get(k) != got.get(k)]
        if differ or not want.get("cubin_sha256"):
            return _cubin_differs(
                s, f"its export dispatches {_short_sha(got.get('cubin_sha256'))} where the "
                   f"timed items dispatch {_short_sha(want.get('cubin_sha256'))}",
                found_at="request", cubins={"timed": want.get("cubin_sha256"),
                                            "vouch": got.get("cubin_sha256")})
    if outputs == "each":
        for s in vouches:
            if not vouches[s].judge.get("expected_map"):
                lp = vouches[s].export.get("launch_plan") or {}
                where = _where(lp, lp.get("shape") or vouches[s].request.get("shape"))
                return refuse(409, "plan", PAIR_VOUCH_UNCHECKED,
                              f"side {s}'s vouch at {where} has nothing to check (its plan "
                              "has no [expected] there), so under outputs \"each\" it would "
                              "vouch for nothing",
                              hint="vouch at a check plan or shape whose plan has [expected] "
                                   "(e.g. vouch: {plan: \"check\"}), or use outputs: \"same\" "
                                   "when both kernels share their buffers", side=s)
        return None
    bad = _same_outputs_refusal({s: vouches[s].judge for s in SIDES},
                                {s: vouches[s].item for s in SIDES})
    if bad is None:
        # b's vouch outputs agreeing with a's proves nothing when the two vouch launches do
        # different work, a scalar included: the work key must match too
        from types import SimpleNamespace
        from .pair_verdict import work_differs
        differ = work_differs(SimpleNamespace(sides=vouches))
        if not differ:
            return None
        return refuse(409, "plan", PAIR_VOUCH_PARTIAL,
                      "outputs \"same\" judges b's vouch outputs against a's, and the two vouch "
                      "launches do different work ("
                      + ", ".join(f"{d['param']}: {d['what']}" for d in differ)
                      + "), so outputs that agree would prove nothing",
                      hint="vouch both sides at the same check launch (one vouch object, with no "
                           "args that differ between them)",
                      precondition="pair_work_differs", params=[d["param"] for d in differ])
    code, p = bad
    return refuse(409, "plan", PAIR_VOUCH_PARTIAL,
                  "outputs \"same\" judges the vouch items as it judges the timed ones, and at "
                  f"the vouch launches {p.get('error', '')}",
                  hint="vouch both sides at launches whose buffers line up (the same check "
                       "shape or plan on both)",
                  precondition=p.get("code"), buffers=p.get("buffers"))


def _echo_of(res) -> Optional[str]:
    """PAIR_VOUCH: the cubin sha256 a worker echoes for the kernel it loaded, or None."""
    k = res.get("kernels") if isinstance(res, dict) else None
    if isinstance(k, list) and k and isinstance(k[0], dict) \
            and isinstance(k[0].get("cubin_sha256"), str) and k[0]["cubin_sha256"]:
        return k[0]["cubin_sha256"]
    return None


def _wire_sha(item: dict) -> Optional[str]:                 # PAIR_VOUCH
    """The sha256 of the kernel cubin an item carries as sent (:func:`_payload_sha`); a
    ``{data_b64}`` form, which KernelBox never takes for a cubin, reads as None."""
    c = (item.get("cubins") or [None])[0] if isinstance(item, dict) else None
    return None if isinstance(c, dict) and "data_b64" in c else _payload_sha(c)


def _payload_sha(c) -> Optional[str]:
    """The sha256 of the bytes one wire payload carries, read as mcp_exec reads it
    (``rsi_core.wire``, mcp_exec.py:stage_inline_cubins): inline base64, a ``{data_b64,
    encoding}`` or ``{data_z64, sha256}`` payload's decoded bytes (a stated sha256 must
    agree), or a staged ``{file, sha256}`` reference's sha256; None when none of them reads."""
    import binascii
    import zlib
    from rsi_core import wire as _wire
    try:
        if isinstance(c, str):
            return hashlib.sha256(_wire.decode_bytes(c)).hexdigest()
        for key, enc in (("data_z64", "zlib+b64"), ("data_b64", None)):
            if isinstance(c, dict) and isinstance(c.get(key), str):
                got = hashlib.sha256(_wire.decode_bytes(
                    c[key], encoding=enc or c.get("encoding"))).hexdigest()
                return got if c.get("sha256") in (None, got) else None
        if isinstance(c, dict) and isinstance(c.get("file"), str) \
                and isinstance(c.get("sha256"), str) \
                and len(c["sha256"]) == 64 and all(x in "0123456789abcdef" for x in c["sha256"]):
            return c["sha256"]
    except (ValueError, TypeError, binascii.Error, zlib.error):
        return None
    return None


#: an item's and an output's keys that only shape what is copied back or judged after the run
_AFTER_RUN_KEYS = ("return", "per_gpu_readback", "expected")

#: the keys that say how a payload's bytes travel, which :func:`_by_content` replaces
_TRANSPORT_KEYS = ("data_b64", "data_z64", "encoding", "file", "sha256")


def _by_content(v):
    """``v`` with every byte payload (a seed, expected values, a staged reference) named by the
    sha256 of its bytes, because how bytes travel (inline, compressed or staged behind the first
    export) must never tell two items apart. A payload that does not read raises ValueError."""
    if isinstance(v, list):
        return [_by_content(x) for x in v]
    if not isinstance(v, dict):
        return v
    if "data_b64" in v or "data_z64" in v or ("file" in v and "sha256" in v):
        sha = _payload_sha(v)
        if sha is None:
            raise ValueError("a payload that does not read")
        return dict({k: _by_content(x) for k, x in v.items() if k not in _TRANSPORT_KEYS},
                    sha256=sha)
    return {k: _by_content(x) for k, x in v.items()}


def _vouch_bytes(results: list, layout: list, items: list, sides: Dict[str, PairSide],
                 s: str):                                      # PAIR_VOUCH
    """Inside the dispatch, one rule for every item of side ``s`` (each timed item and the
    vouch) -> ``(refusal, unproven, (echoed, items))``: its cubin's sha256 as sent must read
    (:func:`_wire_sha`), an echo of the cubin the worker loaded must equal that sha256 (else
    a KernelBox bug, refused ``pair_vouch_cubin_differs``), and all of those sha256 values
    must be one, and the export's. Anything short of that is ``unproven``, so the vouch never
    counts (a vouch's own echo once stood in for timed items that
    echoed nothing)."""
    want = (sides[s].judge.get("ctx") or {}).get("cubin_sha256")
    idx = [i for i, (side, _k) in enumerate(layout) if side == s]
    sent = {i: _wire_sha(items[i]) for i in idx}
    echo = {i: _echo_of(results[i]) for i in idx}
    echoed = sum(1 for i in idx if echo[i] is not None)

    def what(i):
        return "its vouch item" if layout[i][1] == VOUCH else f"round {layout[i][1]}'s item"
    for i in idx:
        if echo[i] is not None and sent[i] is not None and echo[i] != sent[i]:
            return _cubin_differs(
                s, f"the worker loaded {_short_sha(echo[i])} for {what(i)}, which was sent "
                   f"{_short_sha(sent[i])}", found_at="dispatch",
                cubins={"sent": sent[i], "loaded": echo[i]}), None, (echoed, len(idx))
    unread = [what(i) for i in idx if sent[i] is None]
    if unread:
        return None, (f"the sha256 of the cubin sent with {', '.join(unread)} does not read, "
                      "so nothing shows the vouch ran the timed cubin"), (echoed, len(idx))
    shas = sorted(set(sent.values()))
    if shas != [want]:
        return None, ("the side's items were not sent one cubin ("
                      + ", ".join(_short_sha(x) for x in shas) + f"; its export built "
                      f"{_short_sha(want)}), so nothing shows the vouch ran the timed cubin"), \
            (echoed, len(idx))
    return None, None, (echoed, len(idx))


def _limit_why(items: list) -> Optional[str]:
    """Why these items cannot go out as one dispatch (the server's item and inline
    readback limits, then the request budget), or None."""
    from .. import mcp_exec
    from .sweep_ops import _item_bytes, _request_budget
    why = mcp_exec.dispatch_limit_refusal(items)
    if why is not None:
        return why
    sizes = [_item_bytes(it) for it in items]
    cap = mcp_exec.max_item_bytes()
    over = [i for i, n in enumerate(sizes) if n > cap]
    if over:
        # export_request held each item to this cap, but a rebuild may inline its cubins
        return (f"item {over[0]} is {sizes[over[0]]} bytes encoded, over KernelBox's "
                f"per-item cap {cap}")
    nbytes, budget = sum(sizes), _request_budget()
    if nbytes > budget:
        return (f"the request would carry {nbytes} bytes, over the budget {budget} "
                "(KBOX_MCP_MAX_REQUEST_MIB)")
    return None


def _layout(sides: Dict[str, PairSide], bench: dict, rounds: int):
    """Section 5, step 4 -> ``(items, layout, ctxs, one_round)``. A0 and B0 are the full
    items with round 0's share of the benchtime; the copies come from abba_plan in its
    side order (B A, A B, B A for 4 rounds), each a timing-only round_copy of its side's
    own item, decoded with that side's ctx and no readback."""
    from ..mcp_bench import abba_one_round_why, abba_plan, round_copy, with_item_span
    first, copies = abba_plan(bench, rounds)
    items, layout, ctxs = [], [], []
    # copies, so the exports keep the items they made
    round0 = {s: dict(sides[s].item, benchmark=with_item_span(
        dict(sides[s].item.get("benchmark") or {}, **first), sides[s].item)) for s in SIDES}
    for s in SIDES:
        items.append(round0[s])
        layout.append((s, 0))
        j = sides[s].judge
        ctxs.append((j["symbol"], j["wire_args"], j["ctx"]))
    for k, (side, b) in enumerate(copies):
        s = SIDES[side]
        j = sides[s].judge
        items.append(round_copy(round0[s], dict(round0[s]["benchmark"], **b),
                                other=round0[SIDES[1 - side]]))
        layout.append((s, 1 + k // 2))
        ctxs.append((j["symbol"], [dict(a, read_back=0) if isinstance(a, dict) else a
                                   for a in j["wire_args"]], j["ctx"]))
    why = abba_one_round_why(bench, rounds)
    one_round = ({"why_code": PAIR_ONE_ROUND, "cause": "benchtime", "why": why}
                 if why is not None else None)
    return items, layout, ctxs, one_round


def _ask_whole(items: list, ctxs: list, sides: Dict[str, "PairSide"]) -> None:
    """Section 5, step 4b: KernelBox judges every element of B0's written buffers against A0's on the GPU
    (outputs[].reference, mcp_exec._ask_whole_compare), as a compare run does, so the pair's outputs verdict
    (pair_verdict.same_outputs_of) covers each whole buffer, not only its read-back window (a
    window can be as small as 65,536 of a buffer's 8,388,608 elements). Only round 0 asks, on its own copies of B0's outputs and ctx, so
    the round copies time what they timed before."""
    from .. import mcp_exec
    from ..launch.base import RUN_DEFAULT_TOL
    from .pair_verdict import _JUDGE_MARKS
    ja, jb = sides["a"].judge, sides["b"].judge
    at_a = {str(m.get("name")): pa for pa, m in enumerate(ja.get("meta") or []) if isinstance(m, dict)}
    spec_a, spec_b = ja.get("args_spec") or [], jb.get("args_spec") or []

    def marked(meta, spec, pi):
        m = meta[pi] if pi < len(meta) and isinstance(meta[pi], dict) else {}
        a = spec[pi] if pi < len(spec) and isinstance(spec[pi], dict) else {}
        return any(m.get(k) or a.get(k) for k in _JUDGE_MARKS)
    params = {}
    for pb, m in enumerate(jb.get("meta") or []):
        a = spec_b[pb] if pb < len(spec_b) and isinstance(spec_b[pb], dict) else {}
        pa = at_a.get(str(m.get("name"))) if isinstance(m, dict) else None
        # a written buffer both sides take; an input is the inputs' own, never the verdict's
        if pa is None or a.get("kind") != "buffer" or m.get("sig_role", m.get("role")) == "input" \
                or marked(jb.get("meta") or [], spec_b, pb) or marked(ja.get("meta") or [], spec_a, pa):
            continue
        t = (jb.get("tol_by_param") or {}).get(pb) or {}
        params[pb] = (pa, float(t.get("atol", RUN_DEFAULT_TOL)), float(t.get("rtol", RUN_DEFAULT_TOL)),
                      a["elem"], None)       # no per-row argmax: a pair is not a summary compare
    if not params:
        return
    items[1] = dict(items[1], outputs=[dict(o) if isinstance(o, dict) else o
                                       for o in items[1].get("outputs") or []])
    sym, wire, ctx = ctxs[1]
    ctxs[1] = (sym, wire, dict(ctx))
    mcp_exec._ask_whole_compare(items, [c for _s, _w, c in ctxs],
                                {"reference": 0, "run": 1, "params": params})


def _too_large(why: str, rounds: int, vouch: bool = False) -> Tuple[int, dict]:
    """``pair_dispatch_too_large`` when a and b's round-0 items (with any vouch items) do not fit one
    dispatch, so no count of rounds does: ``rounds_fit`` is 0, as _rounds_too_large names it."""
    if vouch:
        # PAIR_VOUCH: a vouch is never dropped to fit, so it refuses by name
        return refuse(413, "request", "pair_dispatch_too_large",
                      "a and b's round-0 items and their two vouch items do not fit one "
                      f"dispatch, and a vouch is never dropped to make room: {why}",
                      hint="a smaller vouch launch (a check shape or plan), a smaller shape, "
                           "or less readback (read_back)", rounds_asked=rounds, rounds_fit=0, vouch=True)
    return refuse(413, "request", "pair_dispatch_too_large",
                  f"a and b's round-0 items alone do not fit one dispatch: {why}",
                  hint="a smaller shape, or less readback (read_back)", rounds_asked=rounds, rounds_fit=0)


def _rounds_fit(items: list, timed: int, bench: dict, r: int) -> bool:
    """Whether ``r`` rounds of these items fit one dispatch, with the vouch items (those past
    ``timed``), which always go. The first 2r timed items are r rounds (A0 B0, B1 A1, ...), each
    with the benchtime and warmup shares abba_plan gives r rounds, so the bytes measured are the
    bytes a request for r rounds sends (a share's digits change an item's size). A
    count whose rounds would get under 10 ms times one round, so it never fits."""
    from ..mcp_bench import abba_one_round_why, abba_plan
    if abba_one_round_why(bench, r) is not None:
        return False
    first, copies = abba_plan(bench, r)
    sent = [dict(it, benchmark=dict(it.get("benchmark") or {},
                                    **(first if i < 2 else copies[i - 2][1])))
            for i, it in enumerate(items[:2 * r])]
    return _limit_why(sent + items[timed:]) is None


def _rounds_too_large(why: str, rounds: int, fit: int, vouch: bool,
                      phased: bool = False) -> Tuple[int, dict]:
    """``pair_dispatch_too_large`` for ABBA rounds that do not fit one dispatch, before anything runs
   . One AB round times a before b every time, which is the order effect the rounds exist
    to cancel, so the pair never drops to it: it names ``fit``, the most even rounds that would fit
    (0 when not even two do). ``vouch``: the timed rounds alone would fit, and the vouch items,
    never dropped, are what push the dispatch past its limit. A ``phased`` pair's rounds are whole
    copies (mcp_bench.abba_plan), measured the same way, and its words lead with why it needs two."""
    from .timing_verdict import PHASED_ONE_ROUND
    lead = f"{PHASED_ONE_ROUND}; " if phased else ""
    cost = (" The timed rounds alone would fit; the vouch items, which are never dropped, are what "
            "push the dispatch past it.") if vouch else ""
    if fit:
        return refuse(413, "request", "pair_dispatch_too_large",
                      f"{lead}the {rounds} ABBA rounds asked do not fit one dispatch: {why}.{cost} The pair "
                      f"never times fewer rounds than asked in their place, and {fit} rounds would fit",
                      hint=f"rounds: {fit}, a smaller shape, or less readback (read_back)",
                      rounds_asked=rounds, rounds_fit=fit, **({"vouch": True} if vouch else {}))
    return refuse(413, "request", "pair_dispatch_too_large",
                  f"{lead}not even 2 ABBA rounds (a b, then b a) fit one dispatch: {why}.{cost} One a b round "
                  "alone would time a before b every time, so the pair does not run it",
                  hint="a smaller shape, or less readback (read_back)",
                  rounds_asked=rounds, rounds_fit=0, **({"vouch": True} if vouch else {}))


def _results_missing(sent: int, got) -> Tuple[int, dict]:
    return refuse(502, "kernelbox-mcp", "pair_results_missing",
                  f"{sent} items were sent in one dispatch and {got} results came back, so "
                  "the pair cannot be judged",
                  hint="run it again, and if it repeats, report it as a KernelBox bug",
                  items_sent=sent, results=got)


def _dispatch_refusal(e, ctxs: list, mcp_span, gpu_type) -> Tuple[int, dict]:
    """A whole-dispatch failure or a cancel, in the words and code run gives it
    (mcp_exec._unsent_refusals: the queue and the wait diagnosis)."""
    from .. import mcp_exec
    from ..json_indent import json_sanitize
    rr = mcp_exec._unsent_refusals(e, ctxs, mcp_span, gpu_type)[0]
    p = {"ok": False, "stage": rr.detail.get("stage", "run"), "code": rr.code,
         "error": rr.reason, "detail": json_sanitize(rr.detail)}
    if rr.detail.get("hint"):
        p["hint"] = rr.detail["hint"]
    return 200, p


def _gpu_refusal(results: list, runs: list, layout: list):
    """Section 5, step 7, before any time is read -> ``(gpus, refusal, no_call)``: two
    chips refuse the pair, a failed round-0 item refuses it, and an item that ran but
    named no chip leaves one board unproven, so no call."""
    from ..mcp_result import batch_gpus
    from .timing_verdict import GPU_UNPROVEN, gpu_short, split_gpus_why
    from ..json_indent import json_sanitize
    gpus = batch_gpus(results, [bool(getattr(rr, "ok", False)) for rr in runs])
    if gpus["same_gpu"] is False:
        why = split_gpus_why(gpus["uuids"])
        return gpus, refuse(
            502, "kernelbox-mcp", "pair_split_gpus", why,
            hint="run it again, and if it repeats, report it as a KernelBox bug",
            items=[{"item": i, "side": s, "round": k,
                    "gpu": gpu_short(u) if u else None}
                   for i, ((s, k), u) in enumerate(zip(layout, gpus["uuids"]))]), None
    for i in (0, 1):
        rr = runs[i]
        if not rr.ok:
            p = {"ok": False, "stage": rr.detail.get("stage", "run"), "code": "pair_item_failed",
                 "error": f"side {layout[i][0]}'s round-0 item failed, so the pair has no "
                          f"checked result: {rr.reason}",
                 "side": layout[i][0], "item_code": rr.code,
                 "detail": json_sanitize(rr.detail)}
            if rr.detail.get("hint"):
                p["hint"] = rr.detail["hint"]
            return gpus, (200, p), None
    no_call = ({"why_code": PAIR_GPU_UNKNOWN, "why": GPU_UNPROVEN}
               if gpus["same_gpu"] is None else None)
    return gpus, None, no_call


def _sm_side_chip_refusal(cfg, gpu_type, results: list, runs: list, layout: list,
                          judges: dict, vjudges: Optional[dict]) -> Optional[Tuple[int, dict]]:
    """Every item that ran and shipped an sm_side map must have read its own chip's map, and
    all of them one map on one chip, as run and sweep check it (smside_ops.check_maps); a
    mismatch refuses the pair and moves or drops the GPU type's hint, so the next pair measures
    the chip it lands on. A map measured in place becomes each side's buffer bytes, so the
    ledger's work key hashes what the kernel read. A failed item is skipped, as a sweep's error
    row is: batch_gpus leaves it out, and the pair says its failure its own way."""
    from . import smside_ops
    read, sides, uuid = [], [], None
    for i, (s, k) in enumerate(layout):
        j = (vjudges or {}).get(s) if k == VOUCH else judges.get(s)
        uuid = uuid or (j or {}).get("sm_side_uuid")
        if not (j or {}).get("sm_side_uuid") or i >= len(results) \
                or not getattr(runs[i], "ok", False):
            continue
        read.append((results[i] if isinstance(results[i], dict) else {},
                     getattr(runs[i], "seed_expects", None)))
        sides.append(s)
    rec = smside_ops.check_maps(getattr(cfg, "data_dir", None), gpu_type, uuid, read)
    if rec is None:
        return None
    if rec["why"]:
        # the side whose launch did not hold, or the first side when the two disagree
        side = next((s for s, (raw, exp) in zip(sides, read)
                     if smside_ops.launch_record(raw, exp, uuid)["why"]),
                    sides[0] if sides else None)
        return refuse(409, "kernelbox-mcp", smside_ops.refusal_code(rec), rec["why"], side=side,
                      hint="run the pair again: its sm_side map is measured on the chip it "
                           "lands on" if not rec["code"] else None)
    for j in list(judges.values()) + list((vjudges or {}).values()):
        smside_ops.adopt((j or {}).get("args_spec"), rec["read"])
    return None


def _withheld(bench_rounds: dict) -> Optional[dict]:
    """``pair_timing_withheld`` when a round copy failed, failed its verify or had its
    benchmark withheld (the rounds timing_verdict withholds), else None."""
    from . import timing_verdict as tv
    rounds = tv._withheld_rounds(bench_rounds)
    if not rounds:
        return None
    return {"why_code": PAIR_TIMING_WITHHELD, "rounds": rounds,
            "why": tv.timing_withheld_why({"mode": "pair", "bench_rounds": bench_rounds})}


def dispatch_pair(cfg, body: dict, *, precheck=None, against_pin: bool = False
                  ) -> Tuple[Optional[PairBatch], Optional[Tuple[int, dict]]]:
    """A pair's one dispatch, decoded and GPU-checked -> ``(PairBatch, None)``, or
    ``(None, refusal)`` with nothing judged (sections 5 and 7). ``precheck(sides)``,
    when given, sees both exported :class:`PairSide` after the pair's own checks and
    before the GPU is spent, and may refuse (ref_compare's checks of a pinned predicate).
    ``against_pin``: side a is the kernel's pin and its stored predicate judges the pair
    (ref_compare with ``ref: "ref"``), so each side's export judges as under that pin."""
    from .. import kbox_client
    t0 = time.monotonic()
    bad = _check_request(body) or _boundary_refusal()
    if bad is not None:
        return None, bad
    # one recording scope over the exports and the dispatch, so a rebuild can restage
    notes: dict = {}
    with kbox_client._recording_staged_blobs() as staged_blobs:
        batch, bad = _dispatch(cfg, body, staged_blobs, t0, precheck, notes, against_pin)
    if bad is not None and notes.get("default_launch") and isinstance(bad[1], dict):
        bad = (bad[0], _with_default_launch(bad[1], notes["default_launch"]))
    return batch, bad


def _with_default_launch(payload: dict, launches: Dict[str, dict]) -> dict:
    """A refusal after the sides were exported, led by the warning a reply would lead with
    when a side runs on a launch nobody set, with each such side's ``default_launch``, so a
    pair that fails on made-up sizes still says so."""
    from .run.default_launch import default_launch_warning
    line = " Also: ".join(default_launch_warning(dict(dl, side=s)) for s, dl in launches.items())
    had = payload.get("warning")
    out = {k: payload[k] for k in ("ok", "stage") if k in payload}
    out["warning"] = line + (f" Also: {had}" if isinstance(had, str) and had else "")
    out.update((k, v) for k, v in payload.items() if k not in out)
    out["default_launch"] = dict(launches)
    return out


def _dispatch(cfg, body: dict, staged_blobs: dict, t0: float, precheck=None,
              notes: Optional[dict] = None, against_pin: bool = False):
    from .. import mcp_exec, stages
    from ..kbox_client import KboxMcpError
    from . import timing_verdict as tv
    from .run import SWEEP_COMPARE_SEAM, SWEEP_SEAM, LaunchContext
    from .sweep_ops import _restaged, export_item
    outputs = body.get("outputs", "each")
    rounds = body.get("rounds", tv.COMPARE_ROUNDS)
    bench, bench_from, bad, bench_note = _resolve_bench(cfg, body)
    if bad is not None:
        return None, bad
    # a pair measures Compare's own length where the phases are the server's (section 13.6)
    said = [bench_note] if bench_note else []
    bench = tv.compare_phased(bench, said)
    from ..mcp_bench import (PHASED_CAPPED_NOTE, PHASED_COMPARE_HINT, PHASED_COMPARE_TOO_LONG,
                             compare_rounds, phase_cap_ms, phased_compare_too_long)
    asked, rounds = rounds, compare_rounds(bench, rounds)
    if rounds < asked:
        # a KernelBox whose GPU many people share caps each phase, and a phased pair's rounds with it
        said.append(PHASED_CAPPED_NOTE.format(cap=phase_cap_ms(), rounds=rounds, asked=asked))
    bench_note = "; ".join(said) or None
    why = phased_compare_too_long(bench, rounds)
    if why is not None:
        # every round repeats the whole phased item per side (design section 9)
        return None, refuse(409, "request", PHASED_COMPARE_TOO_LONG, why,
                            hint=PHASED_COMPARE_HINT)
    # one sm_side map for both sides, measured at the first export that needs it, as a sweep's
    context = LaunchContext(judge=SWEEP_COMPARE_SEAM if outputs == "same" else SWEEP_SEAM,
                            sm_side={}, against_pin=against_pin and outputs == "same")
    shared = {k: body[k] for k in ("gpu_type", "timeout") if body.get(k) is not None}
    sides: Dict[str, PairSide] = {}
    # what each side's export says its bench lost (a plan's bench.pre the pair's own table left
    # out, prepare.pre_left_out), beside the pair's own note, each said once
    notes_said: Dict[str, None] = dict.fromkeys(said)
    for s in SIDES:
        req = dict(body[s], name=body["name"], bench=dict(bench), **shared)
        code, got, req = export_item(cfg, req, context=context)
        if not isinstance(got, dict) or not got.get("ok"):
            return None, _side_refused(s, code, got)
        for part in str(got.get("bench_note") or "").split("; "):
            if part:
                notes_said[f"side {s}: {part}" if "bench.pre (" in part else part] = None
        judge = got.get("_judge") if isinstance(got.get("_judge"), dict) else None
        if judge is None:
            return None, refuse(500, "request", "pair_side_refused",
                                f"side {s}'s export carries no judge block, so its "
                                "result could not be read", side=s)
        cap = judge.get("capture_off") if outputs == "same" else None
        if isinstance(cap, dict):
            # the compare judge turns this side's capture off, as a compare sweep refuses it
            return None, (400, dict(cap, ok=False, side=s))
        sides[s] = PairSide(s, req, got, judge, got["submit"]["items"][0])
        if notes is not None and isinstance(got.get("default_launch"), dict):
            # a side on a launch nobody set: a refusal from here on says so (dispatch_pair)
            notes.setdefault("default_launch", {})[s] = got["default_launch"]
    bench_note = "; ".join(notes_said) or None
    vouches: Optional[Dict[str, PairSide]] = None
    if any(_vouch_of(body, s) is not None for s in SIDES):
        # PAIR_VOUCH: each vouching side's own build at its vouch's launch keys, untimed
        vouches = {}
        for s in SIDES:
            if _vouch_of(body, s) is None:
                continue
            vouches[s], bad = _export_vouch(cfg, body, s, shared, context)
            if bad is not None:
                return None, bad
    # section 5, step 3: the pair, before the GPU is spent
    exports = {s: sides[s].export for s in SIDES}
    judges = {s: sides[s].judge for s in SIDES}
    vjudges = {s: v.judge for s, v in vouches.items()} if vouches else None  # PAIR_VOUCH
    bad = (_arch_refusal({s: _cubin_of(sides[s].item, staged_blobs) for s in SIDES})
           or _gpu_type_refusal(body, exports) or _inputs_refusal(judges, vjudges)
           or (_same_outputs_refusal(judges, {s: sides[s].item for s in SIDES})
               if outputs == "same" else None)
           or (_vouch_refusal(outputs, sides, vouches) if vouches else None)    # PAIR_VOUCH
           or (precheck(sides) if precheck is not None else None))
    if bad is not None:
        return None, bad
    gpu_type = body.get("gpu_type") or exports["a"].get("gpu_type")
    items, layout, ctxs, one_round = _layout(sides, bench, rounds)
    if outputs == "same":
        # only a same-outputs verdict reads it; under "each" A's copy would sit on the GPU for nothing
        _ask_whole(items, ctxs, sides)
    # the timed items lead; any vouch items go after the last of them (PAIR_VOUCH: "timed")
    state = {"too_large": None, "timed": len(items)}
    if vouches:
        # PAIR_VOUCH: after every timed item, so they cannot change the L2 or the clocks the
        # rounds start from; decoded with their own ctx and their whole readback
        for s in vouches:
            j = vouches[s].judge
            items.append(dict(vouches[s].item))
            layout.append((s, VOUCH))
            ctxs.append((j["symbol"], j["wire_args"], j["ctx"]))
    # A and B may not share a context their state outlives: every launch of every item, the
    # round copies and the vouches included
    from .run.input_checks import item_runs, keep_apart, mark_apart
    mark_apart(keep_apart(item_runs(items, staged_blobs)), items, [c for _s, _w, c in ctxs])

    def _fit() -> Optional[str]:
        # section 5, step 5: the whole plan fits one dispatch, here and in a rebuild that inlines
        # cubins, or the pair refuses before anything runs. It never drops the round copies to time
        # one a b round, whose order is a before b every time -> why it does not fit, or None
        why = _limit_why(items)
        if why is None:
            return None
        n = state["timed"]                                      # PAIR_VOUCH
        why0 = _limit_why(items[:2] + items[n:])                # PAIR_VOUCH
        if why0 is not None:
            return why0
        state["rounds_fit"] = next((r for r in range(rounds - 2, ROUNDS_MIN - 1, -2)
                                    if _rounds_fit(items, n, bench, r)), 0)
        state["vouch_cost"] = n < len(items) and _limit_why(items[:n]) is None    # PAIR_VOUCH
        return why

    def _too_large_now(why: str):                       # PAIR_VOUCH
        if "rounds_fit" in state:
            return _rounds_too_large(why, rounds, state["rounds_fit"], state["vouch_cost"],
                                     phased=tv.is_phased_bench(bench))
        # when A0 and B0 alone fit, the vouch items are what does not
        return _too_large(why, rounds, vouch=bool(vouches) and _limit_why(items[:2]) is None)
    why0 = _fit()
    if why0 is not None:
        return None, _too_large_now(why0)

    def _rebuild():
        # a stale staging: restage every referenced blob from the bytes recorded above
        from types import SimpleNamespace
        caps = mcp_exec._seed_caps()
        for pos in range(len(items)):
            again, why_ = _restaged(items[pos], staged_blobs, caps)
            if why_ is not None:
                return SimpleNamespace(reason=why_, detail={})
            items[pos] = again
        # a server that stopped taking staged cubins gets them inline: fit the limits again
        state["too_large"] = _fit()
        if state["too_large"] is not None:
            return SimpleNamespace(reason="the restaged items do not fit one dispatch: "
                                   + state["too_large"], detail={})
        return None
    # section 5, step 6: one dispatch
    with stages.span(stages.MCP) as mcp_span:
        try:
            results = list(mcp_exec._dispatch_with_restage(items, _rebuild, gpu_type, None)
                           or [])
        except KboxMcpError as e:
            det = e.detail if isinstance(getattr(e, "detail", None), dict) else {}
            if state["too_large"] is not None:
                return None, _too_large_now(state["too_large"])
            if isinstance(det.get("items_sent"), int) \
                    and det.get("results_returned") != det["items_sent"]:
                # the client counts first (kbox_client.run_cubin_batch); the pair names it
                return None, _results_missing(det["items_sent"], det.get("results_returned"))
            return None, _dispatch_refusal(e, ctxs, mcp_span, gpu_type)
    # section 5, step 7: decode_results zips, so a missing slot would vanish silently
    if len(results) != len(items):
        return None, _results_missing(len(items), len(results))
    if isinstance(results[1], dict):
        # the boundary's timings, folded once per dispatch as run_cubin_batch_mcp folds them
        from ..mcp_result import run_provenance
        mcp_exec.fold_remote(run_provenance(results[1]), mcp_span)
    with stages.span(stages.DECODE):
        runs = mcp_exec.decode_results(results, ctxs)
    # every item's chip, the vouch items' too, so a vouch on another board splits the pair
    gpus, bad, no_call = _gpu_refusal(results, runs, layout)
    if bad is None:
        bad = _sm_side_chip_refusal(cfg, gpu_type, results, runs, layout, judges, vjudges)
    if bad is not None:
        return None, bad
    vouch_runs: Optional[Dict[str, PairVouch]] = None
    if vouches:
        # PAIR_VOUCH: the very bytes the timed items ran, item by item, as sent and as echoed
        vouch_runs = {}
        for s in vouches:
            bad, unproven, echoes = _vouch_bytes(results, layout, items, sides, s)
            if bad is not None:
                return None, bad
            i = layout.index((s, VOUCH))
            vouch_runs[s] = PairVouch(PairSide(s, vouches[s].request, vouches[s].export,
                                               vouches[s].judge, items[i]),
                                      result=results[i], run=runs[i], echo=_echo_of(results[i]),
                                      unproven=unproven, echoes=echoes)
    n = state["timed"]                                          # PAIR_VOUCH
    items, layout, results, runs = items[:n], layout[:n], results[:n], runs[:n]  # PAIR_VOUCH
    br = tv.bench_rounds_block(runs[0], runs[1], runs[2:], bench, sides=tv.PAIR_SIDES,
                               rounds=rounds)
    sides_now = {s: PairSide(p.name, p.request, p.export, p.judge, items[i])
                 for i, (s, p) in enumerate(sides.items())}
    return PairBatch(sides=sides_now, bench=bench, bench_from=bench_from, outputs=outputs,
                     rounds_asked=asked, gpu_type=gpu_type, items=items, layout=layout,
                     results=results, runs=runs, gpus=gpus, bench_rounds=br,
                     one_round=one_round, no_call=no_call, withheld=_withheld(br),
                     elapsed_ms=_ms(t0), vouch=vouch_runs, bench_note=bench_note), None


def _side_file_id(run_id: str, side: str) -> str:
    """The id a side's run file is written under. b's is the pair's own run id, so a tool
    that reads a run's file by its id (the H5 pane) finds the side the
    person works on; a's is derived from it in the rn_ + 24 hex form run_h5 takes."""
    if side == "b":
        return run_id
    return "rn_" + hashlib.sha256(f"{run_id}:{side}".encode()).hexdigest()[:24]


def _run_row(body: dict, batch: PairBatch, reply: dict) -> dict:
    """The pair's rindex row (section 6.3): b's function, version and cubin at the top,
    because readers of a run row (runs_ops._state_match, the web UI) take one, and b is
    the side being worked on; both sides in full under ``sides``."""
    from .run.verdict import outcome_row
    from .verdict import schedule_warning
    b = reply["b"]
    sides = {}
    for s in SIDES:
        sp = reply[s]
        sides[s] = {k: sp[k] for k in ("function", "version_id", "patch_id", "cubin_sha256",
                                        "schedule_verdict", "plan", "shape", "launch", "input_layers", "h5_path",
                                        "measured_from") if sp.get(k) is not None}
        sides[s].update(schedule_warning(sp, brief=True))
        sides[s]["outcome"] = (sp.get("outcome") or {}).get("state")
    ex = reply.get("execution") or {}
    row = {"kind": "pair", "mode": "pair", "artifact": body["name"],
           "function": b["function"], "patch_id": b.get("patch_id"),
           "version_id": b.get("version_id"), "cubin_sha256": b.get("cubin_sha256"),
           "ok": True, "sides": sides,
           "outputs": {k: reply["outputs"][k] for k in ("mode", "state")
                       if k in reply["outputs"]},
           "bench": batch.bench, "bench_rounds": reply.get("bench_rounds"),
           "timing": reply.get("timing"),
           "runner": reply.get("runner"), "gpu_type": batch.gpu_type, "gpu": ex.get("gpu"),
           "submission_id": ex.get("submission_id"), "elapsed_ms": batch.elapsed_ms,
           **outcome_row(reply)}
    if isinstance(reply.get("split_unproven"), dict):
        row["split_unproven"] = reply["split_unproven"]
    if isinstance(reply.get("vouch"), dict):
        # PAIR_VOUCH: where each side was checked, its verdict and whether it counted
        row["vouch"] = reply["vouch"]
    if b.get("measured_from") == "look":
        # a saved state's build on b: the row is that state's (serve/look_measure.py)
        row.update(measured_version_id=b.get("version_id"), measured_from="look")
    return row


def _store(cfg, body: dict, batch: PairBatch, reply: dict) -> None:
    """Keep the pair: each side's readback in its own run file, one run row, and two
    ledger rows that share the pair's id. The reply gains ``run_id``, each side's
    ``h5_path``, and ``persisted``. The ledger is advisory, as a run's is."""
    import sys
    from .. import saved_endpoint, stages
    from .ledger_ops import LedgerRefusal, _append_entries, _ledger_entries_from_run
    from .run.records import new_run_id, persist_run_record, run_row_persisted
    from lineinfo_split.items.run_payloads import Pending
    from .run.readback import exact_outputs, mark_held
    from .run_h5 import in_flight, reply_fields, write_run_h5
    from .validate import _artifact_dir
    name = body["name"]
    rid = new_run_id()
    reply["run_id"] = rid
    power_rec = _keep_power(cfg, name, rid, batch, reply)
    file_ids = tuple(_side_file_id(rid, x) for x in SIDES)
    # in flight until both sides are stored, so no other run's .h5 rule removes side a's file
    # before side b's is written, or either before the pair is stored
    with in_flight(cfg, file_ids):
        pending = {}
        for s in SIDES:
            j, sp = batch.sides[s].judge, reply[s]
            meta = j["meta"]
            tol = {meta[pi]["name"]: dict(t) for pi, t in (j.get("tol_by_param") or {}).items()
                   if isinstance(pi, int) and 0 <= pi < len(meta)}
            held: set = set()
            outs = exact_outputs(sp["outputs"], batch.runs[SIDES.index(s)])
            # "Saved outputs" caps each side's file as a run's, from that side's plan
            caps = j.get("saved_caps") or {}
            rel, err = write_run_h5(cfg, name, _side_file_id(rid, s), meta, [(s, outs)],
                                    j["args_spec"], same_run=file_ids, held=held, saved=caps,
                                    attrs={
                                        "function": sp["function"], "mode": "pair",
                                        "pair_id": rid, "pair_side": s,
                                        "patch_id": sp.get("patch_id"),
                                        "gpu_type": batch.gpu_type,
                                        "device_name": ((reply.get("execution") or {}).get("gpu") or {}).get("device_name"),
                                        "tol": tol or None})
            sp.update(reply_fields(cfg, rel, err))
            mark_held(sp, held, saved=caps)
            if rel:
                try:
                    # each side's file becomes the pair's payload once its row is stored, and the row
                    # names where it will be
                    pending[s] = Pending(cfg.data_dir, name, rid, "h5",
                                         os.path.join(os.path.realpath(cfg.workdir), rel), side=s)
                    sp["h5_path"] = pending[s].ref
                except Exception:                       # noqa: BLE001 - the file stays scratch
                    pending.pop(s, None)
        try:
            with stages.span(stages.PERSIST):
                persist_run_record(cfg, dict(_run_row(body, batch, reply), **power_rec), run_id=rid)
        except BaseException:
            for p in pending.values():
                p.abort()
            raise
        reply["persisted"] = run_row_persisted(cfg, rid)
        for s, p in pending.items():
            try:
                kept = p.publish()
            except Exception:                           # noqa: BLE001 - the file is back in scratch
                kept = None
            if kept is None:
                reply[s]["h5_path"] = os.path.relpath(p.src, os.path.realpath(cfg.workdir))
    if reply["persisted"] and power_rec:
        from .power_store import mirror
        mirror(cfg, rid, name)
    if not reply["persisted"]:
        reply["persist_warning"] = (
            "this pair could NOT be catalogued in rindex.json: the call in this response is "
            "real but exists only here and in the bench ledger; re-run to record it")
    try:
        from .pair_verdict import work_key
        # each row is matched on its side's inputs; the reply itself stays without the keys
        entries = _ledger_entries_from_run(dict(reply, **{
            s: dict(reply[s], work_key=work_key(batch.sides[s])) for s in SIDES
            if isinstance(reply.get(s), dict)}))
        _dir, err = _artifact_dir(cfg.workdir, name) if entries else (None, "nothing timed")
        if err is None:
            _append_entries(cfg.workdir, name, entries)
    except LedgerRefusal as e:
        # still advisory, but an operator must see a planted link
        print(f"[bench-ledger] {name}: {e}", file=sys.stderr)
    except Exception as e:                  # noqa: BLE001 - the GPU already ran
        print(f"[bench-ledger] {name}: pair rows: {saved_endpoint.redact_text(repr(e))}", file=sys.stderr)


def _keep_power(cfg, name: str, rid: str, batch: PairBatch, reply: dict) -> dict:
    """The pair's interval tables and series into its run payloads, keyed a/b and round, and
    the reply trimmed to summaries (serve/power_store.py) -> the run row's ``power`` fields.
    Advisory, as the ledger is: a failure keeps the reply whole."""
    from . import power_store
    items = []
    for e in (batch.bench_rounds or {}).get("items") or ():
        i = e.get("item") if isinstance(e, dict) else None
        if isinstance(i, int) and 0 <= i < len(batch.results) \
                and isinstance(batch.results[i], dict):
            r = e.get("round") or 0
            items.append(power_store.Item(i, e.get("side"), r,
                                          batch.results[i].get("benchmark"),
                                          order="AB" if r % 2 == 0 else "BA"))
    ex = batch.results[1].get("_envelope") if len(batch.results) > 1 \
        and isinstance(batch.results[1], dict) else None
    ex = ex if isinstance(ex, dict) else {}
    try:
        handles = power_store.keep(cfg, name, rid, reply, items, sides=SIDES,
                                   boundary=ex.get("boundary"), endpoint_id=ex.get("endpoint_id"))
    except Exception as e:                          # noqa: BLE001 - the GPU already ran
        reply["power_note"] = power_store.not_kept(e)
        return {}
    # the row's bench_rounds already holds each round's summary with its handle
    return power_store.record_fields(reply, handles, sides=SIDES, summaries=False)


def run_pair(cfg, body: dict, *, predicate: Optional[dict] = None,
             precheck=None) -> Tuple[int, dict]:
    """The whole pair: dispatch, judge, store and the text line -> ``(code, reply)``.
    The op passes no ``predicate`` and the same-build precheck. ref_compare
    (serve/ref_compare_ops.py) passes its pinned reference's acceptance predicate, which
    judges ``outputs: "same"``, and a ``precheck`` (:func:`dispatch_pair`)."""
    from .. import kbox_client as _kc
    from . import pair_verdict
    # a pair whose batch waits in the GPU queue is not charged that wait, as a run is not
    queue_tok = _kc.set_queue_credit(_kc.RUN_QUEUE_CREDIT_MAX_S)
    from .run.records import artifact_version_id
    # before the dispatch, so a build landing while the pair runs names no side's version
    vid = artifact_version_id(cfg, body["name"])
    try:
        # ref_compare passes a predicate only for its pin (ref: "ref"), which then judges the exports too
        batch, bad = dispatch_pair(cfg, body, precheck=precheck, against_pin=predicate is not None)
    finally:
        _kc.reset_queue_credit(queue_tok)
    if bad is not None:
        code, failed = bad
        if isinstance(failed, dict) and failed.get("code") == "pair_item_failed":
            # a side that ran and failed still ran an "off" cubin, if it did
            from . import look_measure
            note = look_measure.unproven_note(cfg, body["name"], tuple(
                (s, (body.get(s) or {}).get("version_id") or vid) for s in SIDES))
            if note:
                return code, dict(failed, split_unproven=note)
        return bad
    reply = pair_verdict.judge(cfg, body, batch, predicate=predicate, version_id=vid)
    _store(cfg, body, batch, reply)
    reply["text"] = pair_verdict.text_line(reply)
    return 200, reply


def _same_build_refusal(sides: Dict[str, PairSide]) -> Optional[Tuple[int, dict]]:
    """``pair_same_build`` when both sides would dispatch the same item, else None.

    Patch 0 of an inline SASS kernel runs its active patch, so a pair of patch 0 and that
    patch timed one kernel against itself and called PARITY. The key is the item as
    sent, with every cubin and byte payload named by its sha256, so that a per-side knob such
    as a pack offset, which changes the pointers, keeps two sides apart, and transport never
    does. ref_compare does not ask this, because a reference pinned at the current build is
    still a fair answer."""
    def sent(item):
        shas = [_payload_sha(c) for c in item.get("cubins") or ()]
        if not shas or None in shas:
            return None
        # what is copied back or judged after the run is not the timed work, so it never parts
        # two sides
        work = {k: v for k, v in item.items() if k not in _AFTER_RUN_KEYS}
        work["outputs"] = [{k: v for k, v in o.items() if k not in _AFTER_RUN_KEYS}
                           if isinstance(o, dict) else o for o in item.get("outputs") or ()]
        try:
            return _by_content(dict(work, cubins=shas))
        except ValueError:
            return None
    a, b = (sent(sides[s].item) for s in SIDES)
    if a is None or a != b:
        return None
    notes = {s: sides[s].export["patch_note"] for s in SIDES if sides[s].export.get("patch_note")}
    pid = sides["b"].export.get("patch_id", 0)
    error = (f"Both sides run the same build (cubin {a['cubins'][0][:12]}, function "
             f"{sides['a'].request.get('function')}, the same launch and inputs), so the pair "
             "would time one kernel against itself.")
    if notes:
        error += (f" Side {' and side '.join(notes)} named patch 0 or no patch, but patch 0 of "
                  "an inline SASS kernel is its marker twin, which cannot run, so "
                  f"{'they' if len(notes) > 1 else 'it'} would run the active patch p{pid} "
                  "instead.")
        hint = ("Time the patch against the else twin, the CUDA build of the blocks' else bodies, "
                "which the serve pins as ref \"ref\" when every block has an else body: run "
                f"{{name, function, patch_id: {pid}, compare: true, ref: \"ref\", bench: true}}. "
                f"Or make {'one side' if len(notes) > 1 else 'side ' + next(iter(notes))} a "
                "CUDA-only copy of the function, with no __sass__ blocks.")
    else:
        hint = "Give the two sides different builds (patch_id or version_id), functions or launches."
    return refuse(409, "request", "pair_same_build", error, hint=hint,
                  **({"patch_note": notes} if notes else {}))


def _op_bench_pair(cfg, body: dict) -> Tuple[int, dict]:
    """Two kernels of one artifact (sides a and b) timed in ONE dispatch on one GPU, in ABBA rounds: each side's outputs and time, b's call against a, why when there is none."""
    return run_pair(cfg, body, precheck=_same_build_refusal)
