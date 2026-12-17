"""Benchmark requests: the worker capabilities a benchmark key needs, and the ABBA timing
rounds of a two-side compare."""
from __future__ import annotations

from typing import Optional, Tuple

from kerneltools.phased import REQUEST_KEY as _PHASED


# The worker restores every seeded buffer before each timed sample (benchmark.refresh_inputs).
BENCH_REFRESH_CAPABILITY = "run_cubin_bench_refresh"

BENCH_REFRESH_MISSING = (
    "the KernelBox server does not advertise run_cubin_bench_refresh: its "
    "workers may time a kernel that keeps state in an input buffer across "
    "samples (benchmark.refresh_inputs is unknown to them); redeploy KernelBox")


def bench_refresh_supported(caps) -> bool:
    """Fail-closed: only the literal ``True`` in a capability answer is a yes."""
    return isinstance(caps, dict) and caps.get(BENCH_REFRESH_CAPABILITY) is True


# The worker checks timed samples picked from a client seed (benchmark.verify_sample).
BENCH_VERIFY_SAMPLE_CAPABILITY = "run_cubin_bench_verify_sample"

BENCH_VERIFY_SAMPLE_MISSING = (
    "the KernelBox server does not advertise run_cubin_bench_verify_sample: "
    "its workers check only the launch after the timed samples, which a "
    "kernel can tell apart from them (benchmark.verify_sample is unknown to them); redeploy KernelBox")


def bench_verify_sample_supported(caps) -> bool:
    return isinstance(caps, dict) and \
        caps.get(BENCH_VERIFY_SAMPLE_CAPABILITY) is True


# The worker honours benchmark.poison_outputs and benchmark.inputs_unchanged.
BENCH_POISON_CAPABILITY = "run_cubin_bench_poison"

BENCH_POISON_MISSING = (
    "the KernelBox server does not advertise run_cubin_bench_poison: its "
    "workers start every launch's outputs from zeros (a kernel that skips "
    "writing zeros reads as right) and never check that the inputs are unchanged; redeploy KernelBox")


def bench_poison_supported(caps) -> bool:
    return isinstance(caps, dict) and caps.get(BENCH_POISON_CAPABILITY) is True


# The bench keys that read the last timed launch, and the capability each needs.
LAST_LAUNCH_CAPABILITIES = {"verify_last_launch": "run_cubin_bench_verify_last_launch",
                            "readback_last_launch": "run_cubin_bench_readback_last_launch"}


# A timing-only round copy is timed, never judged (the full side is): nothing is read back,
# compared, sanitized, salvaged or repeated.
_ROUND_COPY_DROP = ("sanitizer", "numscope", "salvage", "repeat", "return_compiled",
                    "per_gpu_readback")


# the least time KernelBox's worker times an item for; a shorter round is stretched to it
WORKER_MIN_BENCHTIME_S = 0.01


def abba_one_round_why(benchmark: dict, rounds: int) -> Optional[str]:
    """Why a compare is timed in one round rather than ``rounds``: a split under the worker's
    per-item minimum (4 x 2.5 ms became 4 x 10 ms). Never for a phased block, which has no
    benchtime to split."""
    if _PHASED in benchmark:
        return None
    bt = float(benchmark.get("benchtime", 1.0))
    if rounds >= 2 and bt / rounds < WORKER_MIN_BENCHTIME_S:
        return (f"bench.benchtime {bt:g} s over {rounds} rounds is under "
                f"KernelBox's {WORKER_MIN_BENCHTIME_S * 1000:g} ms per timed "
                f"item; {rounds * WORKER_MIN_BENCHTIME_S:g} s or more times the rounds")
    return None


# a phased item's setup (worker checkout, LOAD, warm-up and the pilot) until M3c measures it
PHASED_SETUP_ALLOWANCE_S = 1.0
# the boundary's GPU task timeout when its capabilities do not say
# (KBOX_MCP_GPU_TASK_TIMEOUT_S's default)
GPU_TASK_TIMEOUT_FALLBACK_S = 120.0


#: the code and hint of the refusal (sassrun's compare, bench_pair, both legs of ref_compare)
PHASED_COMPARE_TOO_LONG = "phased_compare_too_long"
PHASED_COMPARE_HINT = ("shorten the phases (pre_ms and measure_ms first), ask for fewer "
                       "rounds where the op takes them, or time the two builds apart")


def _cached_caps() -> dict:
    from . import kbox_client
    try:
        return kbox_client._caps_peek()
    except Exception:                           # noqa: BLE001 - the fallbacks stand
        return {}


def task_timeout_s(caps: Optional[dict] = None) -> float:
    """The boundary's GPU task timeout, KernelBox's own deadline for a whole call: ``config.gpu_task_timeout_s`` of
    the cached capabilities (``caps``, read here when None), else :data:`GPU_TASK_TIMEOUT_FALLBACK_S`. Never a
    network call."""
    from .kbox_shapes import _TASK_TIMEOUT_KEY
    t = (_cached_caps() if caps is None else caps).get(_TASK_TIMEOUT_KEY)
    return float(t) if isinstance(t, (int, float)) and not isinstance(t, bool) and t > 0 \
        else GPU_TASK_TIMEOUT_FALLBACK_S


def phased_server_defaults(caps: Optional[dict] = None) -> dict:
    """The phase settings the KernelBox server takes for those a request leaves out: the
    defaults its capability exports in the cached capabilities (``caps``, read here when None),
    else kerneltools'. Never a network call."""
    from kerneltools.phased import CAPABILITY, DEFAULTS
    spec = (_cached_caps() if caps is None else caps).get(CAPABILITY)
    keys = spec.get("keys") if isinstance(spec, dict) else None
    defaults = dict(DEFAULTS)
    if isinstance(keys, dict):
        defaults.update({k: v["default"] for k, v in keys.items()
                         if isinstance(v, dict) and isinstance(v.get("default"), int)})
    return defaults


# The most ABBA rounds a phased Compare or pair runs when the KernelBox server caps each phase (its
# schema's limits.max_phase_ms, which an owner sets on a box whose one GPU many people share, 200 ms
# by default on a self-host page-only studio): a Power Compare is then 4 phased items, not 8 (the maintainer
# 2026-12-04, "power mode is way too long on the host"). Two rounds give the verdict's t95 one degree of freedom, where four give
# it three, so a small difference reads INCONCLUSIVE more often; each side still runs first once.
PHASED_CAPPED_ROUNDS = 2
PHASED_CAPPED_NOTE = ("this KernelBox caps each phase at {cap} ms, so a phased pair runs {rounds} "
                      "ABBA rounds, not {asked}")


def phase_cap_ms(caps: Optional[dict] = None) -> Optional[int]:
    """The KernelBox server's cap on each phase in ms, from its phased timing schema in the cached
    capabilities (``caps``, read here when None), or None when it sets none. An older server's
    schema has no such limit, so it reads as uncapped. Never a network call."""
    from kerneltools.phased import CAPABILITY, MAX_PHASE_MS
    spec = (_cached_caps() if caps is None else caps).get(CAPABILITY)
    limits = spec.get("limits") if isinstance(spec, dict) else None
    cap = limits.get(MAX_PHASE_MS) if isinstance(limits, dict) else None
    return cap if isinstance(cap, int) and not isinstance(cap, bool) else None


def compare_rounds(benchmark, rounds: int) -> int:
    """The ABBA rounds a Compare or pair that asks ``rounds`` runs: at most PHASED_CAPPED_ROUNDS for
    a phased block when the KernelBox server caps each phase (:func:`phase_cap_ms`), else
    ``rounds``."""
    ph = benchmark.get(_PHASED) if isinstance(benchmark, dict) else None
    if ph is None or ph is False or phase_cap_ms() is None:
        return rounds
    return min(rounds, PHASED_CAPPED_ROUNDS)


def phased_compare_too_long(benchmark: dict, rounds: int) -> Optional[str]:
    """Why a phased Compare of ``rounds`` ABBA rounds would outrun the boundary's GPU task
    timeout, or None (design section 9). Its predicted length is 2 x rounds x (pre_ms, the
    longest pre can wait to settle, + idle_ms + measure_ms + post_ms + a setup allowance of
    1 s per item). Settings left out read as phased_server_defaults; the timeout is the cached
    capabilities' ``config.gpu_task_timeout_s``, else 120 s. Never a network call."""
    ph = benchmark.get(_PHASED) if isinstance(benchmark, dict) else None
    if ph is None or ph is False or rounds < 1:
        return None
    from kerneltools.phased import PHASE_KEYS
    caps = _cached_caps()
    settings = dict(phased_server_defaults(caps), **(ph if isinstance(ph, dict) else {}))
    per_item_ms = sum(int(settings.get(k) or 0) for k in PHASE_KEYS)
    predicted = 2 * rounds * (per_item_ms / 1000.0 + PHASED_SETUP_ALLOWANCE_S)
    timeout = task_timeout_s(caps)
    if predicted <= timeout:
        return None
    return (f"a phased Compare of {rounds} rounds runs 2 x {rounds} phased items of up to "
            f"{per_item_ms / 1000.0:g} s each (pre_ms + idle_ms + measure_ms + post_ms) plus "
            f"{PHASED_SETUP_ALLOWANCE_S:g} s of setup, about {predicted:g} s, past the "
            f"boundary's GPU task timeout of {timeout:g} s; nothing was run")


def abba_plan(benchmark: dict, rounds: int) -> Tuple[dict, list]:
    """A two-side compare's timed rounds in one dispatch -> ``(first, copies)``: the full
    items' benchmark (round 0), and ``[(side, benchmark)]`` timing-only copies for rounds 1..,
    side order alternating (B A, A B, ...). The budget is split, not added: each item times
    ``benchtime / rounds``; a copy warms up ``ceil(warmup / rounds)``. A block carrying
    ``phased`` stays whole in every round, because each round repeats the phased item."""
    if rounds < 2 or abba_one_round_why(benchmark, rounds) is not None:
        return benchmark, []
    sides = [s for r in range(1, rounds) for s in ((0, 1) if r % 2 == 0 else (1, 0))]
    if _PHASED in benchmark:
        # A phased item repeats in full each round: its
        # measured phase's length is phased.measure_ms, and a benchtime beside it is refused.
        return benchmark, [(s, dict(benchmark)) for s in sides]
    per = float(benchmark.get("benchtime", 1.0)) / rounds
    first = dict(benchmark, benchtime=per)
    later = dict(first)
    w = benchmark.get("warmup")
    if isinstance(w, int) and not isinstance(w, bool) and w > 0:
        later["warmup"] = max(1, -(-w // rounds))
    return first, [(s, later) for s in sides]


def with_item_span(benchmark: dict, item: dict) -> dict:
    """``benchmark`` with the keys the built item translated: its own ``span`` (the stamps'
    output by index, mcp_exec._span_param) and ``pre_steps`` (mcp_exec._pre_steps) in place of a
    plan's or a pair's ``span`` (a parameter name) and ``pre`` (a function name)."""
    own = item.get("benchmark") or {}
    out = {k: v for k, v in benchmark.items() if k != "pre"}
    if isinstance(own.get("span"), dict):
        out["span"] = own["span"]
    if isinstance(own.get("pre_steps"), list):
        out["pre_steps"] = own["pre_steps"]
    return out if out != benchmark else benchmark


def round_copy(item: dict, benchmark: dict, *, other: dict) -> dict:
    """A built item as a timing-only round copy: the same experiment as its checked side
    (cubin, launch, seeds, expected outputs and the worker's benchmark verify) with
    ``benchmark`` for timing, no readback and none of ``_ROUND_COPY_DROP``. ``other`` is the
    other side's round-0 item.

    The expected outputs stay so the verify judges the copy against them: against its own
    first launch, an honest float-atomic sum returning to its start state would read as
    skipped work. A small or unstageable expected rides inline again per copy.

    Where the driver loads a module can make a kernel up to 0.5 % slower whatever its code
    (llama1b-mk LEDGER runs 245 to 248, RTX PRO 6000), so each round must load both sides'
    modules anew, in its own run order. A copy therefore never sets
    ``share_identical_cubins`` when the sides run different cubins: a grouped session
    (KernelBox's one_off_run._evaluate_grouped) then starts a fresh session, with a fresh
    worker and CUDA context, at each round's first item, because that item's cubin is
    already in the running group. When both sides run the very same cubin, one module
    serves both and its place cannot favour either, so the copies reuse it."""
    out = {k: v for k, v in item.items() if k not in _ROUND_COPY_DROP}
    # a copy reads nothing back and judges nothing against the other side
    out["outputs"] = [
        dict({k: v for k, v in o.items() if k != "reference"},
             **{"return": {"mode": "none", "hash": False}})
        if isinstance(o, dict) else o
        for o in item.get("outputs") or []]
    out["benchmark"] = with_item_span(benchmark, item)
    out.pop("share_identical_cubins", None)
    mine = _cubin_identities(item)
    if mine is not None and mine == _cubin_identities(other):
        out["share_identical_cubins"] = True
    return out


def _cubin_identities(item: dict) -> Optional[list]:
    """The sha256 of each cubin an item carries, whether inline (base64) or a staged reference
    (``{"sha256": ...}``), so that one cubin in two wire forms reads as one; None when any
    cannot be told, which never shares."""
    import base64
    import hashlib
    out = []
    for c in item.get("cubins") or []:
        if isinstance(c, str):
            try:
                out.append(hashlib.sha256(base64.b64decode(c, validate=True)).hexdigest())
            except ValueError:
                return None
        elif isinstance(c, dict) and isinstance(c.get("sha256"), str):
            out.append(c["sha256"].lower())
        else:
            return None
    return out or None
