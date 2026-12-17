"""Predicted scheduling for assembled words, through tools/stall/sass_sched."""
import os
import sys

from rsi_core import sched_presets
from rsi_core.arches import canonical_arch
from rsi_core.sass_text import absolute_targets, scheduler_targets

_TOOLS = os.path.dirname(os.path.abspath(__file__))

#: the presets (rsi_core.sched_presets) assembled bytes can carry, default first: none goes below
#: NVIDIA's spacing, because bytes cannot carry the below_contract label, and none drops the
#: estimate floor (nocap), which the assembler never offered
_SCHED_PRESETS = tuple(s for s in sched_presets.spellings(product=False, lowerings=False)
                       if sched_presets.PRESETS[s].estimates)
#: those and their old names
_SCHED_MODES = _SCHED_PRESETS + tuple(a for a, new in sched_presets.ALIASES.items()
                                      if new in _SCHED_PRESETS)
#: every word that names a preset, lowerings included: a bare --sched takes the next word as its mode
#: when it is one of these, so `--sched hardware` refuses rather than reading "hardware" as a path
_SCHED_WORDS = sched_presets.spellings(product=False) + tuple(sched_presets.ALIASES)
# `nobarriers` is the escape hatch to write stall/yield only, not a mode.
_SCHED_OPTS = ("nobarriers",)


def _stall_on_path() -> None:
    """Put tools/stall, where sass_sched lives, on sys.path, which the CLIs that reach --sched do not do."""
    stall_dir = os.path.join(_TOOLS, "stall")
    if stall_dir not in sys.path:
        sys.path.insert(0, stall_dir)


def _parse_sched_spec(spec):
    """Parse `<mode>[,nobarriers]` into (mode, want_barriers); ValueError
    lists the vocabulary."""
    parts = [p.strip() for p in str(spec).split(",") if p.strip()]
    if not parts:
        raise ValueError("--sched: empty mode")
    mode, opts = parts[0], parts[1:]
    for o in opts:
        if o not in _SCHED_OPTS:
            raise ValueError(f"unknown option {o!r} (one of {_SCHED_OPTS})")
    return _sched_engine(mode), not opts


def _sched_engine(mode):
    """The Scheduler mode a preset spelling runs; ValueError for an unknown one, or for a lowering:
    such words sit below NVIDIA's contract and need a below_contract label (owner ruling,
    KNOWN_DEFECTS D147) that assembled bytes cannot carry."""
    spec = sched_presets.parse(mode, where="--sched")
    if spec.lowerings:
        raise ValueError(f"--sched {mode}: some of its reads sit below NVIDIA's contract, and "
                         "such words need a below_contract label (KNOWN_DEFECTS D147) that "
                         f"assembled bytes cannot carry; use Scheduler(arch, {spec.engine!r}) "
                         "directly")
    if spec.spelling not in _SCHED_PRESETS:
        raise ValueError(f"unknown mode {mode!r} (one of {_SCHED_PRESETS})")
    return spec.engine


def _sched_arch(arch=None):
    """sass_isa arch names ('SM103a') -> sass_sched names ('sm_103a')."""
    a = arch or os.environ.get("SYNTH_ARCH")
    if not a:
        # No SM103a fallback: scheduling writes control bits, and a default
        # arch would ship one arch's tables into another's bytes.
        raise ValueError(
            "sass_assemble --sched: arch required (refusing the historical "
            "SM103a default; pass arch= or set SYNTH_ARCH)")
    return canonical_arch(a) or a


class ScheduleEncodingError(ValueError):
    """A predicted control block cannot be written as a legal schedule."""


def check_sched_invariants(stalls, ylds, texts,
                           wrtdb=None, readb=None, watdb=None):
    """Apply the refill tool's encoding check to canonical assembler text.

    The assembler spells a PC-relative target as a displacement. Give the
    check absolute targets and matching addresses so only a self-branch
    can carry stall zero. A generated scoreboard must fit its fields.
    """
    _stall_on_path()
    from sass_sched.words import InvalidScoreboard, assert_legal_encoding, check_barrier_indices
    if stalls is None or ylds is None:
        raise AssertionError("scheduler did not return both stalls and yields")
    addrs = range(0, len(texts) * 16, 16)
    assert_legal_encoding(absolute_targets(texts, addrs), stalls, ylds, addrs=addrs)
    if (wrtdb is None) != (readb is None) or (wrtdb is None) != (watdb is None):
        raise AssertionError("scheduler returned an incomplete scoreboard")
    if wrtdb is None:
        return
    for name, seq in (("wrtdb", wrtdb), ("readb", readb), ("watdb", watdb)):
        if len(seq) != len(stalls):
            raise AssertionError(
                f"scheduler returned {len(seq)} {name} values for {len(stalls)} instructions")
    try:
        check_barrier_indices(None, wrtdb, readb)
    except InvalidScoreboard as exc:
        raise AssertionError(str(exc)) from exc
    for i, v in enumerate(watdb):
        if not isinstance(v, int) or isinstance(v, bool) or not 0 <= v <= 63:
            raise AssertionError(
                f"scheduler returned out-of-range watdb={v!r} at [{i}] {texts[i]!r} (0..63)")


def kept_fields(ks, want_barriers):
    """True when the caller keeps its own scoreboard fields (`nobarriers` and a schedule that generated none):
    then a barrier hazard only names what those fields miss, and refuses nothing."""
    return not (want_barriers or ks.wrtdb is not None)


def refused(ks, want_barriers):
    """The --sched rule: a hazard, a barrier hazard of a generated plan, or an infeasibility the scheduler
    reported is a refusal, and no bytes are written."""
    return bool(ks.hazards or ks.infeasibilities or (ks.barrier_hazards and not kept_fields(ks, want_barriers)))


def predict_schedule(ics, texts, mode=sched_presets.DEFAULT, arch=None, addrs=None,
                     want_barriers=True, reference_free=None):
    """Replace the static stall/yield of an assembled sequence with
    sass_sched's prediction; returns (new_ics, KernelSchedule).

    `ics` / `texts` are the words and their canonical SASS, where a PC-relative
    literal is a displacement. `scheduler_targets` makes branch targets absolute
    (D152) and disambiguates RET.REL bases. `mode` is a preset
    (rsi_core.sched_presets) without a lowering:
    "nvidia_mimicry" (the default: NVIDIA's spacing, raised only where a floor
    needs it), "conservative" (never under-stalls), "exact" (best-effort
    ptxas match) or "ultraslow", or an old name of one
    (tools/stall/HARDWARE_MODE.md). `addrs`
    default to 16*i. Missing artifacts raise FileNotFoundError naming
    SASS_SCHED_DATA; there is no fallback.

    The words come from `KernelSchedule.packed_his`, so the scheduler's yield
    decision reaches the bytes: a row it leaves at yield 0 drops its reuse
    bits (a reuse row is never forced to yield 1 at stall 12 or more, which
    is illegal). `want_barriers` (default) also writes wrtdb/readb/watdb: a fresh
    word carries none, which would leave variable-latency ops unsynchronized.
    With it False the caller owns the scoreboards and
    `KernelSchedule.barrier_hazards` reports what they miss.

    `reference_free` (None follows SASS_SCHED_REFERENCE_FREE) ignores the
    input's control bits and `.reuse` text; its words come from
    `KernelSchedule.packed_his`, which clears reuse bits (DEPBAR aside), so
    `.reuse` no longer forces yield=1.

    Under SASS_SCHED_RS=1 Rust's scheduler runs first; a schedule it refuses
    (`refused`) is scheduled again whole by Python's, as with the switch off,
    and the rerun is counted and named on stderr (`rs_backend.rerun_in_python`).
    Any other Rust error raises, as does a refusal with a record that is no
    scheduling refusal (`rs_backend.not_scheduling`)."""
    preset = sched_presets.parse(mode, where="--sched").spelling
    mode = _sched_engine(mode)
    if len(ics) != len(texts):
        raise ValueError(f"ics/texts length mismatch: {len(ics)} != {len(texts)}")
    _stall_on_path()
    from sass_sched import ArtifactBundle, Scheduler, loader, rs_backend  # lazy: --sched only
    from sass_sched.api import name_hidden_desc
    from sass_sched.words import InvalidScoreboard

    lo = (1 << 64) - 1
    his = [(ic >> 64) & lo for ic in ics]
    if addrs is None:
        addrs = [16 * i for i in range(len(ics))]
    # on sm_80/86/87/89 each global-memory word reads the descriptor pair in its field, which the
    # text never prints: the scheduler reads it named (sass_sched.api.name_hidden_desc)
    sched_arch = _sched_arch(arch)
    sched_texts = scheduler_targets(texts, addrs)
    sched_texts = name_hidden_desc(sched_arch, sched_texts,
                                   [(ic & lo, h) for ic, h in zip(ics, his)])

    def schedule(python):
        sched = Scheduler(sched_arch, mode=mode, artifacts=ArtifactBundle(),
                          reference_free=reference_free, python=python)
        # the full 128-bit words, which the Rust scheduler (SASS_SCHED_RS=1) reads and Python ignores
        try:
            return sched, sched.schedule_kernel(sched_texts, his, addrs,
                                                want_barriers=want_barriers, words=list(ics))
        except InvalidScoreboard as exc:
            raise ScheduleEncodingError(f"invalid_schedule_encoding: {exc}") from exc

    if rs_backend.enabled():
        # Rust's route says this too late and in another error (loader.Unavailable), after it loads its library
        problem = loader.bundle_problem(want_verify=mode != "exact")
        if problem:
            raise FileNotFoundError(f"sass_sched: {problem}")
    sched, ks = schedule(python=False)
    if rs_backend.enabled() and refused(ks, want_barriers):
        # Rust refused (print_schedule's rule): the whole call reruns on Python's scheduler, as with the
        # switch off, and says so; any other Rust error has already raised
        rs_backend.rerun_in_python("predict_schedule", sched_arch, preset, rs_backend.refusal_classes(
            ks.hazards, ks.barrier_hazards, ks.infeasibilities), ks.not_scheduling)
        sched, ks = schedule(python=True)
    try:
        check_sched_invariants(ks.stalls, ks.yields, texts,
                               ks.wrtdb, ks.readb, ks.watdb)
        # callers report ks's hazards; the plan is regenerated even under `nobarriers`
        words = ks.packed_his(his, allow_hazards=True)
    except (AssertionError, ValueError) as exc:
        raise ScheduleEncodingError(f"invalid_schedule_encoding: {exc}") from exc
    scheduled = [(ic & lo) | (h << 64) for ic, h in zip(ics, words)]
    if ks.wrtdb is None and sched.mode != "conservative":
        # Only conservative mode scans kept fields by default, and verify=True
        # would also turn on exact mode's floor check, so the caller who owns
        # the scoreboards gets the report from the words as written (D83).
        ks.barrier_hazards = sched.verify_barriers(sched_texts, words, addrs, words=scheduled)
    return scheduled, ks


def scheduled_texts(texts, ks):
    """The SASS the words `predict_schedule` returned really encode. A
    reference-free schedule clears reuse bits, and every schedule clears them
    on a row it leaves at yield 0, so those rows drop `.reuse` too;
    reassembling them gives back the same bytes."""
    clear = getattr(ks, "clear_reuse_rows", None)
    if not getattr(ks, "reference_free", False) and not (clear and any(clear)):
        return list(texts)
    _stall_on_path()
    from sass_sched.api import reference_free_text  # lazy: --sched only
    if getattr(ks, "reference_free", False):
        return [reference_free_text(t) for t in texts]
    return [reference_free_text(t) if c else t for t, c in zip(texts, clear)]


def _print_uncovered(texts, barrier_hazards) -> None:
    """The escape hatch is not quiet: name each dependency the kept scoreboard
    fields fail to cover."""
    print(f"--sched=,nobarriers WARNING: {len(barrier_hazards)} dependency/ies need a scoreboard that these "
          f"bytes do NOT carry — you own them:", file=sys.stderr)
    for h in barrier_hazards[:16]:
        cons = texts[h.i] if 0 <= h.i < len(texts) else "?"
        if 0 <= h.j < len(texts):
            print(f"   - [{h.i}] {cons!r} needs {h.kind} coverage of "
                  f"[{h.j}] {texts[h.j]!r} on {h.reg} ({h.rule})", file=sys.stderr)
        else:   # a record of the row alone (S6's guarded DEPBAR)
            on = f" on {h.reg}" if h.reg else ""
            print(f"   - [{h.i}] {cons!r}: {h.kind}{on} ({h.rule})", file=sys.stderr)
    if len(barrier_hazards) > 16:
        print(f"   … {len(barrier_hazards) - 16} more", file=sys.stderr)


def print_schedule(words, texts, mode, want_barriers, arch, vks=None):
    """The --sched listing of both CLIs: predict the control fields of a whole
    assembled sequence and print one row per word (`vks` adds a variant column).
    Returns the scheduled words, or None when the artifact bundle is missing or
    the schedule fails closed: a hazard, an uncovered generated barrier, or an
    infeasibility the scheduler reported."""
    _stall_on_path()
    from sass_sched import loader  # lazy: --sched only
    try:
        words, ks = predict_schedule(words, texts, mode=mode, arch=arch,
                                     want_barriers=want_barriers)
    except (FileNotFoundError, loader.Unavailable, ScheduleEncodingError) as e:
        print(f"--sched: {e}", file=sys.stderr)
        return None
    # Rust's schedule carries its barrier fields even where it kept the caller's
    generated = ks.wrtdb is not None and (want_barriers or ks.reference_free)
    if generated and not want_barriers:
        # a reference-free schedule regenerates its plan and verifies it (D94)
        print("--sched: nobarriers ignored: a reference-free schedule "
              "generates every barrier field", file=sys.stderr)
    # kept scoreboard fields: name what they miss, before any hard-hazard refusal too
    kept = kept_fields(ks, want_barriers)
    if kept and ks.barrier_hazards:
        _print_uncovered(texts, ks.barrier_hazards)
    # a generated plan that does not verify fails closed, as fill_cubin does
    hazards = ks.hazards or ([] if kept else ks.barrier_hazards)
    if hazards:
        print(f"--sched: fail-closed, {len(hazards)} hazard(s), not writing bytes "
              f"(first: {hazards[0]})", file=sys.stderr)
        return None
    # a schedule the scheduler refused (an ordering a kept scoreboard wait held that the plan
    # cannot keep) is no schedule, kept scoreboard fields or not, as fill_cubin refuses it
    if ks.infeasibilities:
        print(f"--sched: fail-closed, the scheduler refused this schedule "
              f"({len(ks.infeasibilities)} infeasibility(ies)), not writing bytes "
              f"(first: {ks.infeasibilities[0]})", file=sys.stderr)
        return None
    # A caller may pipe stdout into another tool. Only list words a caller
    # could also write to the binary output.
    shown = scheduled_texts(texts, ks)
    for i, (ic, st, y) in enumerate(zip(words, ks.stalls, ks.yields)):
        vk = f"  {vks[i]:32s}" if vks else ""
        bars = f" wrtdb={ks.wrtdb[i]} readb={ks.readb[i]} watdb={ks.watdb[i]:#04x}" if generated else ""
        print(f"{ic:032x}{vk}  {shown[i]}  ;; stall={st} yield={y}{bars}")
    return words
