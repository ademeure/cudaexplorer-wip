"""Validation of a run_cubin@1 item's benchmark, l2_start and warm_steps, and
the verify-sample and poison rules they imply."""
from __future__ import annotations

import contextlib
import hashlib
import hmac
import os

from kerneltools import phased

from . import _seed_nonfinite
from ._bench_span import normalize_span, refuse_span_combos
from .launch_plan import validate_plan
from ._run_buffers import _apply_output_seeds
from ._run_repeat import (
    _bytes_view, _cuda_sync, _plan_addresses_scratch,
    _plan_with_item_cooperative, _remap_plan,
)


MAX_BENCH_LAUNCHES = 1024


# Phased timing's dev-only lift. The router and the GPU app
# both read it at call time, because each checks a phased item's settings (the GPU app also
# through gpu_state.check_request, for idle_ms), and kernelbox.deploy refuses it for --env main.
#: the server setting (kernelbox.mcp.settings) and its variable
PHASED_DEV_CAPS_SETTING = "phased_dev_caps"
PHASED_DEV_CAPS_ENV = "KBOX_PHASED_DEV_CAPS"
#: the bounds it lifts: the idle kernel to 10 s, the measured phase to 60 s and all four phases
#: to 90 s; the 2000-interval limit stays, because the worker holds no more boundaries
PHASED_DEV_LIMITS = {"idle_ms": 10_000, "measure_ms": 60_000, "max_total_ms": 90_000}
# An owner's cap on every phase of a phased item, for a box whose one GPU many people share
# (docs/design/PHASED_TIMING.md §5.1, "The owner's cap on each phase"). Unset, the bounds above hold.
# Set, every key's max and default drop to at most it (kerneltools.phased.MAX_PHASE_MS), over the
# dev lift too, and the capability carries it, so KernelScope runs a phased Compare in fewer rounds.
#: the server setting (kernelbox.mcp.settings) and its variable
PHASED_MAX_PHASE_SETTING = "phased_max_phase_ms"
PHASED_MAX_PHASE_ENV = "KBOX_PHASED_MAX_PHASE_MS"


#: the dev-only knobs of M3's measurements (§13.2, §13.3), honoured only with phased_dev_caps:
#: the trailing events' spacing, the sampler's poll period, the readings added to the poll, the
#: worker's sampled queries, the marker count, the sampler paused through idle and measured (the
#: driver buffer is drained after them instead), and one more module LOADed and never launched.
#: M5's arms follow (§13.5 and §13.6 as amended for M5): the idle step's kernel (``idle_mode``,
#: the nanosleep kernel or gpu_state's load kernel), a host-side wait in place of the idle kernel
#: (``host_gap_ms``, with idle_ms 0), and the measured phase's boundary timer (``boundary``,
#: timing-enabled events or side-stream %globaltimer markers).
#: Then the test hooks of §13.2's controls, each echoed in the result's ``phased.dev`` so a run
#: that used one never passes for a clean run: a stall of the worker's launching thread
#: (``stall``), a SIGSTOP of the worker by its exact pid (``sigstop``), a worker-pool refill
#: during the measured phase (``force_refill``); and the kit's readouts: an output's bytes after
#: the measured phase (``readback``, the device gap ring) and the pilot's N and M set by hand
#: (``counts``). A reset's length needs no knob: every ERROR with a reset carries it.
#: the benchmark key that holds them
DEV_KEY = "phased_dev"
DEV_KEYS = ("trailing_us", "poll_ms", "poll_extra", "sampled_queries", "markers",
            "pause_sampler", "extra_module", "idle_mode", "host_gap_ms", "boundary", "stall",
            "sigstop", "force_refill", "readback", "counts")
#: ``idle_mode``'s values, kerneltools.gpu_state's modes: the default nanosleep kernel, or the
#: load kernel for the same idle_ms
DEV_IDLE_MODES = ("idle", "load")
#: ``boundary``'s values: the default timing-enabled boundary events, or timing-disabled ones
#: that a high-priority side stream waits on before it writes %globaltimer (§6.2 as built in M5b)
DEV_BOUNDARIES = ("event", "side_marker")
#: the hooks that disturb the measured phase: a run that used one is flagged ``dev_hook``
DEV_HOOKS = ("stall", "sigstop", "force_refill")
#: the longest stall or stop a hook may ask (the worker's WORKER_PHASED_MAX_STALL_NS)
DEV_MAX_STALL_NS = 10_000_000_000
#: the most bytes ``readback`` returns, before compression
DEV_MAX_READBACK_BYTES = 8 << 20
#: the sub-keys of each object-valued hook
DEV_HOOK_KEYS = {
    "stall": ("interval", "at", "ns", "mode", "lead_x", "max_ns", "wait_ns"),
    "sigstop": ("interval", "ns", "lead_x", "max_ns"),
    "force_refill": ("interval",),
    "readback": ("output", "max_bytes"),
    "counts": ("launches_per_interval", "intervals"),
}


def _check_dev_hook(key, v, label) -> dict:
    """One object-valued hook of :data:`DEV_HOOK_KEYS`, checked -> a dict."""
    where = f"{label}.{key}"
    if not isinstance(v, dict):
        raise ValueError(f"{where} must be an object of {list(DEV_HOOK_KEYS[key])}")
    unknown = sorted(str(k) for k in v if k not in DEV_HOOK_KEYS[key])
    if unknown:
        raise ValueError(f"{where} has unknown key(s) {unknown}; it takes "
                         f"{list(DEV_HOOK_KEYS[key])}")

    def integer(name, lo, hi, *, required=False):
        if name not in v:
            if required:
                raise ValueError(f"{where}.{name} is required")
            return
        x = v[name]
        if x is None:
            # an explicit null is no default: the hook would read int(None) after setup,
            # so it is refused here, before any GPU work
            raise ValueError(f"{where}.{name} is null: give an integer from {lo} to {hi}, or "
                             "leave the key out for its default")
        if isinstance(x, bool) or not isinstance(x, int) or not lo <= x <= hi:
            raise ValueError(f"{where}.{name} must be an integer from {lo} to {hi}")
    if key in ("stall", "sigstop"):
        integer("ns", 0, DEV_MAX_STALL_NS, required=True)
        integer("max_ns", 0, DEV_MAX_STALL_NS)
        integer("lead_x", 0, 1000)
        integer("interval", 0 if key == "stall" else 1, 1999)
        if v.get("lead_x") and not v.get("max_ns"):
            raise ValueError(f"{where}.lead_x sizes it from the lead, so it needs max_ns, the "
                             "most it may last")
    if key == "stall":
        integer("wait_ns", 0, DEV_MAX_STALL_NS)
        if v.get("mode", "before") not in ("before", "after_wait"):
            raise ValueError(f"{where}.mode must be \"before\" or \"after_wait\"")
        at = v.get("at", 0.5)
        if isinstance(at, bool) or not isinstance(at, (int, float)) or not 0 < at < 1:
            raise ValueError(f"{where}.at must be a share of the interval between 0 and 1")
    if key == "force_refill":
        integer("interval", 1, 1999)
    if key == "readback":
        integer("output", 0, 1023, required=True)
        integer("max_bytes", 1, DEV_MAX_READBACK_BYTES)
    if key == "counts":
        integer("launches_per_interval", 1, 1 << 30, required=True)
        integer("intervals", 1, 2000, required=True)
    return dict(v)

#: the widest trailing-event spacing the dev knob takes, in us
TRAILING_US_MAX = 100_000


def check_dev(dev, *, allowed: bool, label: str = "benchmark.phased_dev",
              settings=None) -> dict:
    """The dev-only knobs (:data:`DEV_KEYS`) checked -> a dict, empty for None or {}. Refused
    unless this server's phased_dev_caps is on, because they change what is measured. None and
    {} ask for nothing, so both pass on any server: the router turns None into {}, and the GPU
    app must not then refuse what the router let through.
    ``settings``, the validated phased settings when the caller has them, also checks the knobs
    that depend on them: ``host_gap_ms`` stands in for the idle kernel, so it needs idle_ms 0,
    and ``idle_mode`` "load" needs an idle kernel to run, so it needs idle_ms over 0."""
    if dev is None or (isinstance(dev, dict) and not dev):
        return {}
    if not allowed:
        raise ValueError(f"{label} holds a dev deploy's measurement knobs, and this server's "
                         "phased_dev_caps is off (KBOX_PHASED_DEV_CAPS): omit it")
    if not isinstance(dev, dict):
        raise ValueError(f"{label} must be an object of {list(DEV_KEYS)}")
    unknown = sorted(str(k) for k in dev if k not in DEV_KEYS)
    if unknown:
        raise ValueError(f"{label} has unknown key(s) {unknown}; it takes {list(DEV_KEYS)}")
    out = dict(dev)

    def number(key, lo, hi):
        v = out.get(key)
        if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float))
                              or not lo <= v <= hi):
            raise ValueError(f"{label}.{key} must be a number from {lo:g} to {hi:g}")
    # The worker sends a record only at a trailing event (every K launches), and the parent
    # holds each record to its watchdog or the 250 ms record cadence: trailing events further
    # apart than 100 ms would let a healthy run miss that deadline.
    number("trailing_us", 0.1, TRAILING_US_MAX)
    number("poll_ms", 1, 1000)
    number("markers", 0, 32)
    if "markers" in out and not isinstance(out["markers"], int):
        raise ValueError(f"{label}.markers must be an integer from 0 to 32")
    for key in ("sampled_queries", "pause_sampler", "extra_module"):
        if not isinstance(out.get(key, False), bool):
            raise ValueError(f"{label}.{key} must be a bool")
    if out.get("idle_mode", "idle") not in DEV_IDLE_MODES:
        raise ValueError(f"{label}.idle_mode must be one of {list(DEV_IDLE_MODES)}")
    if out.get("boundary", "event") not in DEV_BOUNDARIES:
        raise ValueError(f"{label}.boundary must be one of {list(DEV_BOUNDARIES)}")
    if "host_gap_ms" in out:
        gap = out["host_gap_ms"]
        # the gap stands in for the idle kernel, so it takes the idle kernel's lifted bound, or the
        # owner's cap on each phase when that is lower
        top = PHASED_DEV_LIMITS["idle_ms"]
        cap = phased_max_phase_ms()
        if cap is not None:
            top = min(top, cap)
        if isinstance(gap, bool) or not isinstance(gap, int) or not 1 <= gap <= top:
            raise ValueError(f"{label}.host_gap_ms must be an integer from 1 to {top} (ms)")
    if settings is not None:
        idle_ms = settings.get("idle_ms")
        if "host_gap_ms" in out and idle_ms:
            raise ValueError(
                f"{label}.host_gap_ms goes only with idle_ms 0: the gap stands in for the idle "
                f"kernel, so the GPU idles with no kernel, and this item asks idle_ms {idle_ms}")
        if out.get("idle_mode", "idle") != "idle" and not idle_ms:
            raise ValueError(f"{label}.idle_mode {out['idle_mode']!r} runs that kernel for "
                             "idle_ms, so it needs idle_ms over 0")
    for key in DEV_HOOK_KEYS:
        if key in out:
            out[key] = _check_dev_hook(key, out[key], label)
    from .power_sampler import POLL_EXTRAS
    extra = out.get("poll_extra", [])
    if not isinstance(extra, list) or any(q not in POLL_EXTRAS for q in extra):
        raise ValueError(f"{label}.poll_extra lists readings from {list(POLL_EXTRAS)}")
    return out


#: appended by the router to an older worker's refusal of the key
PHASED_REFUSED_HINT = ("the GPU worker predates benchmark.phased: redeploy it, or omit "
                       "benchmark.phased")
#: what the router writes when a worker sent no phased block for an item that asked for one
PHASED_NOT_HONOURED = ("not honoured: the GPU worker sent no benchmark.phased block, so this "
                       "item's timings are not phased; redeploy the worker")


def phased_dev_caps(env=None) -> bool:
    """Is this server's phased_dev_caps on (KBOX_PHASED_DEV_CAPS=1)?"""
    if env is None:
        raw = os.environ.get("KBOX_PHASED_DEV_CAPS")
    else:
        raw = env.get(PHASED_DEV_CAPS_ENV)
    return (raw or "").strip().lower() in ("1", "true", "yes", "on")


def phased_max_phase_ms(env=None):
    """This server's cap on each phase in ms (KBOX_PHASED_MAX_PHASE_MS), or None when it is unset.
    The settings table refuses a bad value at start, so one met here raises ValueError, naming the
    variable, rather than run uncapped."""
    raw = (os.environ if env is None else env).get(PHASED_MAX_PHASE_ENV)
    if raw is None or not raw.strip():
        return None
    try:
        return int(raw.strip())
    except ValueError:
        raise ValueError(f"{PHASED_MAX_PHASE_ENV}={raw!r:.40} is not a whole number of ms") from None


def phased_spec(*, dev=None) -> dict:
    """The phased settings schema this server enforces: ``kerneltools.phased.schema()``, with
    the dev lift when phased_dev_caps is on (``dev`` overrides the setting) and the owner's cap
    on each phase when phased_max_phase_ms is set. The cap wins over the dev lift."""
    on = phased_dev_caps() if dev is None else bool(dev)
    limits = dict(PHASED_DEV_LIMITS) if on else {}
    cap = phased_max_phase_ms()
    if cap is not None:
        limits[phased.MAX_PHASE_MS] = cap
    return phased.schema(limits or None)


# benchmark.refresh_inputs keeps a pristine device copy of every seeded
# buffer, up to this (KBOX_BENCH_REFRESH_MAX_MIB); past it the item refuses,
# never a slower or partial reset
BENCH_REFRESH_MAX_BYTES_DEFAULT = 4 << 30


BENCH_REFRESH_CAPABILITY = "run_cubin_bench_refresh"


# verify_sample {"seed": hex}: timed samples picked from the seed are checked
# as the check launch is
BENCH_VERIFY_SAMPLE_CAPABILITY = "run_cubin_bench_verify_sample"


_VERIFY_SAMPLE_TAG = b"kbox-bench-verify-sample@2|"


# reservoir slots k: a kernel skipping the work on the last half of the
# samples escapes with about 2^-k
VERIFY_SAMPLE_SLOTS = 8


def _verify_sample_picked(seed: bytes, i: int) -> bool:
    """Is timed sample ``i`` checked? A k-slot reservoir: the first k always,
    sample i with probability k/(i+1) from one HMAC-SHA256(seed, i) draw. The
    draws are independent, so earlier picks tell a kernel nothing of later
    ones, and moving the median escapes with at most 2^-k (0.0034 for n=200)."""
    k = VERIFY_SAMPLE_SLOTS
    if i < k:
        return True
    d = hmac.new(seed, _VERIFY_SAMPLE_TAG + str(int(i)).encode(),
                 hashlib.sha256).digest()
    return int.from_bytes(d[:8], "big") * (i + 1) < k << 64


def _verify_sample_picks(seed: bytes, n: int) -> list:
    return [i for i in range(int(n)) if _verify_sample_picked(seed, i)]


def _verify_sample_seed(bench) -> tuple:
    vs = bench.get("verify_sample") if isinstance(bench, dict) else None
    if not isinstance(vs, dict):
        return None, None
    hx = vs["seed"]
    return bytes.fromhex(hx), hashlib.sha256(hx.encode("ascii")).hexdigest()


def _verify_exact(bench):
    """False, or the output indices left loose (a task's scratch) when
    verify_sample.exact asks every checked launch to reproduce the first
    launch's bytes."""
    vs = bench.get("verify_sample") if isinstance(bench, dict) else None
    if not (isinstance(vs, dict) and vs.get("exact") is True):
        return False
    return frozenset(vs.get("loose") or ())


class BenchLastLaunchRefused(RuntimeError):
    """Refusal: ``bench_verify_last_launch_refused``, nothing timed."""
    kbox_error_code = "bench_verify_last_launch_refused"


class BenchVerifySampleRefused(RuntimeError):
    """Refusal: the error result carries ``bench_verify_sample_refused``, never an unchecked timing."""
    kbox_error_code = "bench_verify_sample_refused"


BENCH_POISON_CAPABILITY = "run_cubin_bench_poison"


class BenchPoisonRefused(RuntimeError):
    """Refusal: ``bench_poison_refused``, nothing timed."""
    kbox_error_code = "bench_poison_refused"


def _poison_seed(key: bytes, fill: int, i: int) -> int:
    """Seeded from the worker's per-item key: the poison never comes from the client."""
    d = hashlib.sha256(key + b"|%d|%d" % (int(fill), int(i))).digest()
    return int.from_bytes(d[:8], "big") >> 1


def _poison_bytes(torch, v, seed: int):
    """Bytes 1..255 (no element all zeros), reproducible from ``seed``."""
    g = torch.Generator(device=v.device)
    g.manual_seed(int(seed))
    t = torch.empty(int(v.numel() * v.element_size()), dtype=torch.uint8,
                    device=v.device)
    t.random_(1, 256, generator=g)
    return t


def _bench_poison_lists(bench, outputs_norm, os_, seeded, clears0) -> tuple:
    """``(poison, unchanged)`` output indices, checked against the item."""
    from ._output_buffers import TORCH_DTYPE_TO_TYPESTR
    po = list(((bench or {}).get("poison_outputs") or {}).get("outputs") or [])
    iu = list(((bench or {}).get("inputs_unchanged") or {}).get("outputs") or [])
    copy_backed = {i for i, (dt, _) in enumerate(os_)
                   if dt not in TORCH_DTYPE_TO_TYPESTR}
    for key, idx in (("poison_outputs", po), ("inputs_unchanged", iu)):
        for i in idx:
            if i >= len(outputs_norm):
                raise BenchPoisonRefused(
                    f"benchmark.{key} names output {i}, and the item has no "
                    f"output {i} ({len(outputs_norm)} outputs): nothing was "
                    "timed")
            if i in copy_backed:
                raise BenchPoisonRefused(
                    f"benchmark.{key}: output {i} is copy-backed (bfloat16; "
                    "no device view to write or read): nothing was timed")
    for i in po:
        o = outputs_norm[i]
        if i in seeded:
            raise BenchPoisonRefused(
                f"benchmark.poison_outputs: output {i} has a seed (its start "
                "bytes are the task's own): only an output that starts from "
                "zeros or unseeded is poisoned; nothing was timed")
        if o.get("role") in ("input", "probe"):
            raise BenchPoisonRefused(
                f"benchmark.poison_outputs: output {i} has role "
                f"{o.get('role')!r}: never poisoned; nothing was timed")
    if po and clears0:
        raise BenchPoisonRefused(
            "benchmark.poison_outputs: a step of the plan clears every "
            "output, so the poison would not reach its kernel; nothing was "
            "timed")
    for i in iu:
        o = outputs_norm[i]
        if not isinstance(o.get("seed"), dict):
            raise BenchPoisonRefused(
                f"benchmark.inputs_unchanged: output {i} has no seed, so "
                "nothing says what it must still hold; nothing was timed")
        if o.get("role") == "probe":
            raise BenchPoisonRefused(
                f"benchmark.inputs_unchanged: output {i} is a probe (written "
                "by design); nothing was timed")
    return po, iu


def _bench_refresh_max_bytes() -> int:
    try:
        mib = float(os.environ.get("KBOX_BENCH_REFRESH_MAX_MIB") or 0)
    except ValueError:
        mib = 0
    return int(mib * (1 << 20)) if mib > 0 else BENCH_REFRESH_MAX_BYTES_DEFAULT


class BenchRefreshRefused(RuntimeError):
    """Refusal: ``bench_refresh_refused``."""
    kbox_error_code = "bench_refresh_refused"


def _fill_arena_slack(session) -> int:
    """Restore every arena byte no buffer covers; a session that cannot refuses, never skips."""
    fill = getattr(session, "fill_arena_slack", None)
    if not callable(fill):
        raise BenchRefreshRefused(
            "benchmark.refresh_inputs fills the arenas' slack (the bytes "
            "past and between the buffers) before every launch, and this "
            "worker session cannot reach it: nothing was timed")
    try:
        return int(fill())
    except RuntimeError as e:
        raise BenchRefreshRefused(
            f"benchmark.refresh_inputs fills the arenas' slack before every "
            f"launch, and it cannot here ({e}): nothing was timed") from e


BENCH_VERIFY_WITHHELD = (
    "the launch after the timed launches, run from the item's start state, "
    "did not reproduce the checked outputs: the timed launches may not have "
    "done the work that was checked (a kernel that keeps __device__ state "
    "and skips work on later launches reads as fast), so the timings are "
    "withheld")


BENCH_SAMPLE_WITHHELD = (
    "a timed sample the worker picked from benchmark.verify_sample's seed "
    "did not reproduce the checked outputs: the timed samples may not have "
    "done the work that was checked (a kernel that tells the checked "
    "launches apart and skips work on the others reads as fast), so the "
    "timings are withheld")


BENCH_POISON_WITHHELD = (
    "a checked launch left elements of an output at the poison the worker "
    "wrote before it, where the first launch wrote values: the launch did "
    "not write its whole output (a kernel relying on a zero start, or "
    "skipping work), so the timings are withheld; a task whose kernel "
    "leaves elements unwritten or accumulates into zeros declares that "
    "output [task.check] inout")


BENCH_INPUTS_WITHHELD = (
    "a launch changed an input buffer (benchmark.inputs_unchanged: it must "
    "still hold its seed after the launch), so the timings are withheld")


# benchmark.verify_last_launch: the outputs the last timed launch left are judged as the check
# launch's are, before the check launch puts the item back to its start state
BENCH_LAST_LAUNCH_CAPABILITY = "run_cubin_bench_verify_last_launch"


BENCH_LAST_LAUNCH_WITHHELD = (
    "the last timed launch (benchmark.verify_last_launch) left outputs unlike the first "
    "launch's: the timed launches did not do the work that was checked (state that the "
    "per-sample reset put back or left behind, or a launch that skipped work), so the "
    "timings are withheld")


# benchmark.readback_last_launch: the item returns the outputs the last timed launch left,
# read before the check launch, instead of the first launch's
BENCH_READBACK_LAST_CAPABILITY = "run_cubin_bench_readback_last_launch"


# what a timed item reads only from its first launch, which readback_last_launch cannot follow
_READBACK_LAST_REFUSED = (
    ("repeat", "repeat judges the first launch's outputs"),
    ("numscope", "numscope reads the first launch's outputs"),
    ("per_gpu_readback", "per_gpu_readback reads every GPU's copy after the first launch"),
)


def refuse_bench_combos(payload, outputs_norm, *, label="payload") -> None:
    """The benchmark keys the rest of an item cannot honour, refused before any launch:
    benchmark.readback_last_launch returns the last timed launch's outputs, so the parts of an
    item that read the first launch's outputs refuse; benchmark.span refuses what
    _bench_span.refuse_span_combos names."""
    bench = payload.get("benchmark") if isinstance(payload, dict) else None
    if isinstance(bench, dict):
        refuse_span_combos(bench, outputs_norm, label=f"{label}.benchmark")
    if not (isinstance(bench, dict) and bench.get("readback_last_launch") is True):
        return
    why = [w for k, w in _READBACK_LAST_REFUSED if payload.get(k) not in (None, False)]
    refs = [i for i, o in enumerate(outputs_norm or ()) if isinstance(o, dict)
            and o.get("reference") is not None]
    if refs:
        why.append(f"outputs {refs} compare with an earlier item's first launch (reference)")
    if why:
        raise ValueError(f"{label}.benchmark.readback_last_launch returns the outputs of the "
                         f"last timed launch, and {'; '.join(why)}: drop one of them; "
                         "nothing was run")


def normalize_run_benchmark(bench, *, label="payload.benchmark"):
    """Validate benchmark options shared by MCP and both raw-run paths; returns a copy.
    Bool controls are never truthiness-coerced."""
    if bench is None:
        return None
    if not isinstance(bench, dict):
        raise ValueError(f"{label} must be a dict")
    unknown = set(bench) - {"benchtime", "warmup", "wall_time", "l2_dirty", "l2_flush",
                            "l2_read_only", "l2_mode", "l2_start", "launches",
                            "launch_window_us", "verify", "samples", "power",
                            "refresh_inputs", "verify_sample",
                            "poison_outputs", "inputs_unchanged", phased.REQUEST_KEY,
                            DEV_KEY, "verify_last_launch", "readback_last_launch", "span",
                            "pre_steps"}
    if unknown:
        raise ValueError(f"{label} has unsupported options: {sorted(map(str, unknown))}")
    if "span" in bench:
        bench = dict(bench, span=normalize_span(bench["span"], label=label))
    if phased.REQUEST_KEY in bench:
        # Checked against the bounds this server enforces, by the one definition KernelScope
        # checks with too; the keys a phased item cannot honour are refused with their reasons.
        bench = dict(bench)
        bench[phased.REQUEST_KEY] = phased.check_bench(bench, spec=phased_spec(), label=label)
    if DEV_KEY in bench:
        if phased.REQUEST_KEY not in bench:
            raise ValueError(f"{label}.{DEV_KEY} goes only with {label}.{phased.REQUEST_KEY}")
        bench[DEV_KEY] = check_dev(bench[DEV_KEY], allowed=phased_dev_caps(),
                                   label=f"{label}.{DEV_KEY}",
                                   settings=bench[phased.REQUEST_KEY])
    for key in ("wall_time", "l2_dirty", "l2_read_only", "samples",
                "refresh_inputs", "verify_last_launch", "readback_last_launch"):
        if not isinstance(bench.get(key, False), bool):
            raise ValueError(f"{label}.{key} must be a bool (true/false)")
    if bench.get("pre_steps") is not None and phased.REQUEST_KEY in bench:
        raise ValueError(f"{label}.pre_steps run before each timed launch, and a phased item "
                         f"({label}.{phased.REQUEST_KEY}) times its launches back to back in the "
                         "worker: drop one of them")
    if bench.get("pre_steps") is not None and bench.get("launches", 1) not in (1, "auto"):
        raise ValueError(f"{label}.pre_steps run before each timed launch, and the launches of one "
                         "sample run back to back with nothing between them: give launches 1 "
                         "(or \"auto\", which then picks 1)")
    for key in ("verify_last_launch", "readback_last_launch"):
        if bench.get(key) is True and phased.REQUEST_KEY in bench:
            raise ValueError(f"{label}.{key} reads the outputs of the last timed launch, and "
                             f"a phased item ({label}.{phased.REQUEST_KEY}) times its launches "
                             "in the worker with none read between them: drop one of them")
    if bench.get("verify_last_launch") is True and bench.get("verify", True) is False:
        raise ValueError(f"{label}.verify_last_launch judges the last timed launch as the "
                         "verify launch is judged: it cannot go with verify false")
    if not isinstance(bench.get("verify", True), bool):
        raise ValueError(f"{label}.verify must be a bool (true/false)")
    if "power" in bench:
        from .power_sampler import check_request
        check_request(bench["power"], f"{label}.power")
    launches = bench.get("launches", 1)
    if launches != "auto" and (isinstance(launches, bool)
                               or not isinstance(launches, int)
                               or not 1 <= launches <= MAX_BENCH_LAUNCHES):
        raise ValueError(f"{label}.launches must be an int 1..{MAX_BENCH_LAUNCHES} "
                         "or \"auto\"")
    if bench.get("refresh_inputs") is True and launches not in (1, "auto"):
        # chained launches of one sample would run on what the previous one left
        raise ValueError(f"{label}.refresh_inputs puts every seeded buffer "
                         "back before each timed sample, and the launches of "
                         "one sample run back to back with no reset: give "
                         "launches 1 (or \"auto\", which then picks 1)")
    if "verify_sample" in bench:
        vs = bench["verify_sample"]
        # the seed is the client's secret: never quoted back
        if not isinstance(vs, dict) or "seed" not in vs \
                or set(vs) - {"seed", "exact", "loose"} \
                or not isinstance(vs.get("exact", False), bool):
            raise ValueError(f"{label}.verify_sample must be {{\"seed\": "
                             "\"<hex>\", \"exact\"?: bool, \"loose\"?: "
                             "[output index]} and nothing else")
        lo = vs.get("loose")
        if lo is not None and (
                vs.get("exact") is not True or not isinstance(lo, list)
                or any(isinstance(i, bool) or not isinstance(i, int) or i < 0
                       for i in lo) or len(set(lo)) != len(lo)):
            raise ValueError(f"{label}.verify_sample.loose lists distinct "
                             "output indices that exact leaves loose; it "
                             "needs exact true")
        hx = vs["seed"]
        if not isinstance(hx, str) or not 32 <= len(hx) <= 128 \
                or len(hx) % 2 or any(c not in "0123456789abcdefABCDEF"
                                      for c in hx):
            raise ValueError(f"{label}.verify_sample.seed must be 32..128 "
                             "hex digits (an even count)")
        if bench.get("refresh_inputs") is not True:
            raise ValueError(f"{label}.verify_sample needs refresh_inputs "
                             "true: a picked sample is checked from the "
                             "start state every sample is reset to")
        if bench.get("verify", True) is False:
            raise ValueError(f"{label}.verify_sample checks samples as the "
                             "verify launch is checked: it cannot go with "
                             "verify false")
    lists = {}
    for key in ("poison_outputs", "inputs_unchanged"):
        if key not in bench:
            continue
        v = bench[key]
        idx = v.get("outputs") if isinstance(v, dict) and set(v) == {
            "outputs"} else None
        if not isinstance(idx, list) or not idx or any(
                isinstance(i, bool) or not isinstance(i, int) or i < 0
                for i in idx) or len(set(idx)) != len(idx):
            raise ValueError(f"{label}.{key} must be {{\"outputs\": [output "
                             "index, ...]}: a non-empty list of distinct "
                             "ints >= 0, and nothing else")
        if bench.get("refresh_inputs") is not True:
            raise ValueError(f"{label}.{key} needs refresh_inputs true: it "
                             "acts on the start state every launch is reset to")
        if bench.get("verify", True) is False:
            raise ValueError(f"{label}.{key} is judged by the verify launch: "
                             "it cannot go with verify false")
        lists[key] = set(idx)
    both = lists.get("poison_outputs", set()) & lists.get("inputs_unchanged",
                                                          set())
    if both:
        raise ValueError(f"{label}: outputs {sorted(both)} are named by both "
                         "poison_outputs and inputs_unchanged")
    if bench.get("refresh_inputs") is True and bench.get("l2_start") is not None:
        from rsi_core.l2_policy import resolve_l2
        if resolve_l2(bench, label=label)[0] == "warm":
            # the warm launch could hand its answer to the timed one, and a
            # reset between them would evict the warm state: no honest middle
            raise ValueError(
                f"{label}.refresh_inputs cannot go with l2_start 'warm': each "
                "timed launch follows an untimed warm launch with no reset "
                "between them, so the warm launch could hand its answer to "
                "the timed one, and a reset between them would evict the warm "
                "L2 state; nothing was timed: use another l2_start "
                "(full-clean is the default)")
    win = bench.get("launch_window_us")
    if win is not None and (isinstance(win, bool)
                            or not isinstance(win, (int, float))
                            or not 10 <= win <= 100000):
        raise ValueError(f"{label}.launch_window_us must be a number in "
                         "[10, 100000] (microseconds)")
    if not isinstance(bench.get("l2_flush", True), bool):
        raise ValueError(f"{label}.l2_flush must be a bool (true/false)")
    from rsi_core.l2_policy import resolve_l2
    resolve_l2(bench, label=label)
    return dict(bench)


def normalize_run_l2_start(payload, *, label="payload"):
    """The item-level ``l2_start``, or None; every ``warm`` of the payload is
    checked against what it cannot put back: worker scratch, and (for the
    item's own) repeat's unprepared relaunches."""
    if not isinstance(payload, dict):
        return None
    from rsi_core.l2_policy import resolve_l2
    scratch = ("does not restore worker scratch: a plan that hands a kernel "
               "scratch ({{'ptr': 'scratch'}} or a tma_desc of kind 'scratch') "
               "would start its {} launch from what the warm launch left there")
    bench = payload.get("benchmark")
    if isinstance(bench, dict) and bench.get("l2_start") is not None \
            and resolve_l2(bench, label=f"{label}.benchmark")[0] == "warm" \
            and _plan_addresses_scratch(payload.get("plan")):
        raise ValueError(f"{label}.benchmark.l2_start 'warm' "
                         + scratch.format("measured"))
    if payload.get("l2_start") is None:
        return None
    spelling = payload["l2_start"]
    state, _mode = resolve_l2({"l2_start": spelling}, label=label)
    if state == "warm":
        if payload.get("repeat") is not None:
            raise ValueError(
                f"{label}.l2_start 'warm' prepares the first launch only; "
                "repeat's relaunches start from whatever the previous run "
                "left, so the two are not combined (drop one)")
        if _plan_addresses_scratch(payload.get("plan")):
            raise ValueError(f"{label}.l2_start 'warm' " + scratch.format("returned"))
    return spelling


def _payload_kernel_count(payload) -> "int | None":
    """How many kernels an item's plan can name, or None when it says none."""
    for key in ("func_names", "cubins_b64", "cubins"):
        v = payload.get(key)
        if isinstance(v, list) and v:
            return len(v)
    src = payload.get("kernel_source")
    if isinstance(src, list):
        return len(src)
    return 1 if isinstance(src, str) else None


def normalize_run_warm_steps(payload, *, label="payload"):
    """``payload.warm_steps``, validated, or None: what the warm launch runs
    instead of the plan (ktime warms L2 with the uninstrumented kernel).
    Validated like plan steps, with no background, no scratch, and kernel
    indices inside the item's own cubins."""
    if not isinstance(payload, dict) or payload.get("warm_steps") is None:
        return None
    from rsi_core.l2_policy import resolve_l2
    start = payload.get("l2_start")
    if start is None or resolve_l2({"l2_start": start}, label=label)[0] != "warm":
        raise ValueError(f"{label}.warm_steps is what the warm launch runs: it "
                         f"needs {label}.l2_start 'warm'")
    steps = payload["warm_steps"]
    if not isinstance(steps, list) or not steps:
        raise ValueError(f"{label}.warm_steps must be a non-empty list of plan steps")
    plan = payload.get("plan") if isinstance(payload.get("plan"), dict) else {}
    warm_plan = {"steps": steps, **({"vars": plan["vars"]}
                                    if plan.get("vars") is not None else {})}
    try:
        validate_plan(warm_plan)
    except ValueError as e:
        raise ValueError(f"{label}.warm_steps: {e}") from e
    n_kernels = _payload_kernel_count(payload)
    for i, st in enumerate(steps):
        if st.get("background"):
            raise ValueError(f"{label}.warm_steps[{i}] is a background step: the "
                             "warm launch runs on the main stream only")
        if n_kernels is not None and not 0 <= int(st["kernel"]) < n_kernels:
            raise ValueError(f"{label}.warm_steps[{i}].kernel {st['kernel']} is out "
                             f"of range: the item has {n_kernels} kernel(s)")
    if _plan_addresses_scratch(warm_plan):
        raise ValueError(f"{label}.warm_steps hand a kernel worker scratch ({{'ptr': "
                         "'scratch'}} or a tma_desc of kind 'scratch'), which "
                         "warm does not restore")
    return steps


# benchmark.pre_steps: plan steps run before every timed launch, outside the timing (a
# pre-phase: another kernel on the same grid, a prefetch hook, the state the launch starts from)
BENCH_PRE_STEPS_CAPABILITY = "run_cubin_bench_pre_steps"
PRE_STEPS_WHEN = ("after each timed sample's L2 preparation and any warm launch, right before "
                  "its start event, and so before the check launch, outside the timing")


def normalize_bench_pre_steps(payload, *, label="payload"):
    """``payload.benchmark.pre_steps``, validated with an explicit ``clear_outputs: false`` on
    every step, or None. Validated like plan steps, with no background, no scratch, no output
    clear (the timed launch's start state is the sample's) and kernel indices inside the item's
    own cubins."""
    bench = payload.get("benchmark") if isinstance(payload, dict) else None
    if not isinstance(bench, dict) or bench.get("pre_steps") is None:
        return None
    where = f"{label}.benchmark.pre_steps"
    steps = bench["pre_steps"]
    if not isinstance(steps, list) or not steps or not all(isinstance(st, dict) for st in steps):
        raise ValueError(f"{where} must be a non-empty list of plan steps")
    plan = payload.get("plan") if isinstance(payload.get("plan"), dict) else {}
    pre_plan = {"steps": steps, **({"vars": plan["vars"]} if plan.get("vars") is not None else {})}
    try:
        validate_plan(pre_plan)
    except ValueError as e:
        raise ValueError(f"{where}: {e}") from e
    n_kernels = _payload_kernel_count(payload)
    for i, st in enumerate(steps):
        if st.get("background"):
            raise ValueError(f"{where}[{i}] is a background step: the pre-steps run on the "
                             "main stream, before the timed launch")
        if st.get("clear_outputs") is True:
            raise ValueError(f"{where}[{i}] clears the outputs, and the timed launch must start "
                             "from the state the sample's reset gave it: drop clear_outputs")
        for key, why in (("globals", "the benchmark's launchers carry no globals ops"),
                         ("when", "every pre-step runs before every launch, and the echo counts "
                                  "them")):
            if st.get(key) is not None:
                raise ValueError(f"{where}[{i}] has {key!r}, and {why}: drop it")
        if n_kernels is not None and not 0 <= int(st["kernel"]) < n_kernels:
            raise ValueError(f"{where}[{i}].kernel {st['kernel']} is out of range: the item has "
                             f"{n_kernels} kernel(s)")
    if _plan_addresses_scratch(pre_plan):
        raise ValueError(f"{where} hand a kernel worker scratch ({{'ptr': 'scratch'}} or a "
                         "tma_desc of kind 'scratch'), which no per-sample reset restores")
    return [dict(st, clear_outputs=False) for st in steps]


def _plan_names(plan) -> dict:
    """The names a plan's steps evaluate with (its ``constants`` and ``vars``), for a plan of
    other steps run beside it (pre-steps lost the constants)."""
    return {k: plan[k] for k in ("constants", "vars") if plan.get(k) is not None}


def _pre_plan_of(payload, plan, entries=None):
    """``benchmark.pre_steps`` as a plan, with the plan's constants and vars and the item's
    cooperative flag, remapped into a shared session (``entries``); None without pre_steps."""
    steps = normalize_bench_pre_steps(payload)
    if steps is None:
        return None
    pre = {"steps": steps, **_plan_names(plan)}
    if entries is not None:
        pre = _remap_plan(pre, entries)
    return _plan_with_item_cooperative(pre, payload)


def _warm_plan_of(payload, plan, entries=None):
    """``warm_steps`` with the plan's constants, vars and cooperative flag, remapped into a
    shared session (``entries``); None without warm_steps."""
    steps = payload.get("warm_steps")
    if steps is None:
        return None
    warm = {"steps": steps, **_plan_names(plan)}
    if entries is not None:
        warm = _remap_plan(warm, entries)
    return _plan_with_item_cooperative(warm, payload)


def _reinit_outputs(torch, views, seeds, *, seed_resolver=None, profile=None) -> None:
    """Zeros, then the seeds (``profile``: their seed profile), then a sync ordering these
    writes before the worker's next launch (another process, another stream)."""
    seeded = {i for i, _ in seeds}
    for i, v in enumerate(views):
        if i not in seeded:
            v.zero_()
    if seeds:
        _apply_output_seeds(torch, views, seeds, profile=profile or {"buffers": []},
                            seed_resolver=seed_resolver)
    _cuda_sync(torch)


def _seeded_outputs(outputs_norm, os_) -> list:
    """The outputs whose start bytes are a seed: any seed but one whose bytes are all zero, a zeros
    fill or the "zero" pattern whose nonfinite edits land on no element of the buffer (none, a
    count of 0, an empty buffer). ``os_`` is the outputs' ``(dtype,
    n)``."""
    return [i for i, o in enumerate(outputs_norm)
            if isinstance(o.get("seed"), dict) and not _all_zero_seed(o["seed"], os_[i][1])]


def _all_zero_seed(seed: dict, n: int) -> bool:
    """Are the start bytes ``seed`` gives an ``n``-element buffer all zero? The forms read in
    ``_run_buffers._seed_raw_bytes``'s order: a fill form wins over a pattern."""
    zeros = seed.get("fill") == "zeros" or (seed.get("fill") is None
                                            and seed.get("pattern") == "zero")
    edits = seed.get("nonfinite")
    return zeros and (edits is None or not _seed_nonfinite.positions(edits, n))


def _keep_seeds(resolved, seeded, *, label="plan", same_steps=True) -> list:
    """Turn off the default clear before the first step so seeded outputs
    keep their seeds; unseeded outputs still start every run at zero. Returns
    warnings for steps that say ``"clear_outputs": true`` anyway.
    ``same_steps``: the resolved steps are the plan's one for one, so a
    warning can give the index."""
    if not seeded or not resolved:
        return []
    if "clear_outputs" not in resolved[0]:
        resolved[0]["clear_outputs"] = False
    warnings = []
    for k, st in enumerate(resolved):
        if st.get("clear_outputs"):
            where = f"{label} step {k}" if same_steps else f"a {label} step"
            warnings.append(
                f"{where} says \"clear_outputs\": true, so it zeroes every "
                f"output before it runs: outputs {seeded} have a seed, and "
                "from that step on the kernel reads zeros there, not the "
                "seed. To keep the seeds, set it false (on the first step, "
                "leaving it out does the same).")
    return warnings


@contextlib.contextmanager
def _step0_clear_off(resolved, off: bool):
    """Launch with step 0's clear off (the L2 prep already cleared), then restore it."""
    if not off or not resolved:
        yield
        return
    step0 = resolved[0]
    had, was = "clear_outputs" in step0, step0.get("clear_outputs")
    step0["clear_outputs"] = False
    try:
        yield
    finally:
        if had:
            step0["clear_outputs"] = was
        else:
            step0.pop("clear_outputs", None)


def _first_launch_from(torch, session, spelling, *, launch, resolved, views,
                       seeds, seed_resolver=None, profile=None,
                       restore_inputs=None, warm_launch=None, warm_resolved=None,
                       out_specs=(), refill_slack=None):
    """The item's first launch from the ``l2_start`` state -> (outputs, state,
    what the warm launch ran: "steps", "plan" or None).

    A step-0 output clear is done inside the L2 preparation, before its sweep,
    so the zero lines are written back rather than left dirty. ``warm``
    launches ``warm_launch`` (or the plan), discards what it computed and puts
    the inputs and outputs back with the writes that staged them, then runs
    the returned launch from the caches that left. Module state the plan does
    not name (a __device__ counter) is not restored."""
    from ._session_bench import _timed
    from rsi_core.l2_policy import resolve_l2
    state, mode = resolve_l2({"l2_start": spelling}, label="payload")
    stepped = state == "warm" and warm_launch is not None
    first = warm_resolved if stepped else resolved
    clears = bool(resolved) and bool(resolved[0].get("clear_outputs", True))
    if state == "warm" and not clears:
        # the restore writes through views; a copy-backed one would never reach the arena
        from ._output_buffers import TORCH_DTYPE_TO_TYPESTR
        copy_backed = [i for i, (dt, _) in enumerate(out_specs)
                       if dt not in TORCH_DTYPE_TO_TYPESTR]
        if copy_backed:
            raise ValueError(
                f"l2_start 'warm' cannot put outputs {copy_backed} back to "
                "their start state: they are copy-backed (bfloat16) and the "
                "plan's first step does not clear them (it says "
                "\"clear_outputs\": false, or an output has a seed, which "
                "turns the default clear off): widen them (int16 for the bytes)")
    moved = (bool(first) and bool(first[0].get("clear_outputs", True))
             and mode in ("read", "memset_read"))
    if mode != "none":
        with _timed(profile, "l2_prep_s"):
            session.l2_flush(
                count=1, mode=mode,
                **({"clear_outputs": True,
                    "poison_outputs": bool(first[0].get("poison_clear"))}
                   if moved else {}))
    if state != "warm":
        with _step0_clear_off(resolved, moved):
            return launch(), state, None
    with _timed(profile, "warm_launch_s"):
        with _step0_clear_off(first, moved):
            (warm_launch if stepped else launch)()
    with _timed(profile, "warm_restore_s"):
        if restore_inputs is not None:
            restore_inputs()
        if not clears:
            _reinit_outputs(torch, views, seeds, seed_resolver=seed_resolver)
        if refill_slack is not None:
            # what the warm launch left past its buffers is gone too
            refill_slack()
    return launch(), state, ("steps" if stepped else "plan")


def _element_rows(torch, t):
    return _bytes_view(torch, t).view(int(t.numel()), int(t.element_size()))
