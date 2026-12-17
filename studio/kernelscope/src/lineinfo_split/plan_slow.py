"""The slow-plan guard: a fill whose bytes a CPU draws slowly is refused before any GPU work.

A recipe fill that no GPU route serves is drawn on a CPU: the KernelBox worker's CPU makes it for a Run
while the worker holds the GPU, and KernelScope (the serve or the command line) builds some fills itself
and ships them as data
(docs/LAUNCH_PLAN.md "Where a fill's bytes are made"). Its cost is its size over the draw rate of its
form. One buffer that costs BUDGET_S or more, in a form whose faster one is at least MIN_SPEEDUP times
faster at its size, matches a pattern:

- a quantized fill drawn in full (its default), whose faster form is its tile (``fast = true``);
- a quantized fill drawn as that tile and still slow, whose faster form is ``fill = "randbytes"``;
- ``randn``, ``rand`` or ``randbytes`` drawn in full (``fast = false``, or no ``fast`` in a ``[task]``
  plan), whose faster form is the mix fill.

A match refuses the plan with code ``slow_plan``: two sentences per buffer, what is slow and from
which size this check refuses, then the faster form and the allow key. ``allow_slow = true`` turns the
refusal into a warning: the same sentences go on the evaluation's notes, and the plan's other checks
still run, so one of them can still refuse it. A ``[task]`` plan is never refused, only
warned, because its recorded results were earned on its bytes. A fill that carries a digest is left
alone for the same reason, and so is every fill, form and element type the rate table below lacks: the
guard is an allow-list of measured patterns, and a plan that matches none evaluates as before.
"""
from __future__ import annotations

import math
from typing import NamedTuple, Optional

ALLOW_KEY = "allow_slow"
CODE = "slow_plan"
#: the most CPU time one buffer's draw may cost before the plan is refused (the maintainer, 2026-11-25: "If
#: anything takes more than a few seconds, it must be optimized, not brute forced through")
BUDGET_S = 2.0
#: a faster form must be at least this many times faster to be offered
MIN_SPEEDUP = 2.0
_MIB = 1 << 20
_GIB = 1 << 30

_MB_S = 1e6 / _MIB              # one MB/s (10^6 bytes a second) in MiB/s
#: (fill, element type, form): (the best rate of job fillrate a1, the rate the docs gave before it, or
#: None), both in MB/s. The job drew 64 MiB of each through kerneltools.seed_patterns.iter_pattern_bytes
#: on the host's CPU on 2026-11-25 (lane PLAN-SLOW-GUARD-GB; docs/SLOW_PLANS.md §6 names the docs' rates).
_MEASURED_MB_S = {
    ("e4m3_randn", "u8", "full"): (83.3, 50.0), ("e4m3_randn", "u8", "tile"): (5275.7, None),
    ("e2m1_randn", "u8", "full"): (20.0, None), ("e2m1_randn", "u8", "tile"): (3986.8, None),
    ("q2_randn", "u8", "full"): (5.2, 5.0), ("q2_randn", "u8", "tile"): (2385.9, None),
    ("nvfp4_randn", "u8", "full"): (18.5, None), ("nvfp4_randn", "u8", "tile"): (3005.1, None),
    ("e4m3_f32_randn", "u8", "full"): (61.7, None), ("e4m3_f32_randn", "u8", "tile"): (6342.2, None),
    ("e4m3_uniform", "u8", "full"): (330.6, None), ("e4m3_uniform", "u8", "tile"): (3604.4, None),
    ("randn", "bf16", "full"): (155.3, 300.0), ("randn", "bf16", "mix"): (2611.7, 10000.0),
    ("randn", "f32", "full"): (333.8, 300.0), ("randn", "f32", "mix"): (3768.1, 10000.0),
    ("rand", "f32", "full"): (631.2, 300.0), ("rand", "f32", "mix"): (3631.6, 10000.0),
    ("randbytes", "u8", "full"): (270.9, 300.0), ("randbytes", "u8", "mix"): (2969.1, 10000.0),
}
#: Draw rates in MiB/s by (fill, element type, form): each the higher of the two above, so a busy
#: machine never makes the check refuse a smaller buffer than it should. A form missing here has no
#: rate, so no pattern matches it.
RATES_MIB_S = {k: max(job, docs or 0.0) * _MB_S for k, (job, docs) in _MEASURED_MB_S.items()}
#: The job's own rates, in MiB/s: a speed-up a sentence names, and the size from which the faster form
#: is MIN_SPEEDUP times faster, come from these alone, so no one is promised more than the job saw
#:.
JOB_RATES_MIB_S = {k: job * _MB_S for k, (job, _docs) in _MEASURED_MB_S.items()}

#: the quantized fills whose tile the job timed, and the fills whose mix fill it timed
_TILED = frozenset(name for name, _elem, form in _MEASURED_MB_S if form == "tile")
_MIXED = frozenset(name for name, _elem, form in _MEASURED_MB_S if form == "mix")


class Finding(NamedTuple):
    """One slow buffer: the two sentences of its refusal, or of its warning."""
    what: str
    sentences: str


def _seed_patterns(what: str):
    """kerneltools.seed_patterns as the evaluator loads it (plan_eval._seed_patterns_mod), never a copy
    beside the plan."""
    from .plan_eval import _seed_patterns_mod
    return _seed_patterns_mod(what)


def _form(fast, what: str) -> Optional[str]:
    """The form a fill's resolved ``fast`` draws: "full", "mix", "tile" (fast = true, or the default
    tile's size), or None for a tile of another size, whose rate is not measured."""
    if fast is None or fast is False:
        return "full"
    if fast == "mix":
        return "mix"
    if fast is True or (isinstance(fast, int) and fast == _seed_patterns(what).FAST_TILE_BYTES):
        return "tile"
    return None


def _size_text(nbytes: float) -> str:
    """A size as a person reads it: KiB below 1 MiB, MiB with one decimal below 10 MiB, whole MiB below
    1,024 MiB and GiB with one decimal from there, each unit chosen by the rounded value it shows."""
    kib = round(nbytes / 1024)
    if kib < 1024:
        return f"{kib:,} KiB"
    mib = nbytes / _MIB
    if round(mib, 1) < 10:
        return f"{mib:,.1f} MiB"
    if round(mib) < 1024:
        return f"{round(mib):,} MiB"
    return f"{mib / 1024:,.1f} GiB"


def _rate_text(mib_s: float) -> str:
    if round(mib_s, 1) < 10:
        return f"{mib_s:,.1f} MiB/s"
    if round(mib_s) < 1024:
        return f"{round(mib_s):,} MiB/s"
    return f"{mib_s / 1024:,.1f} GiB/s"


def _secs_text(s: float) -> str:
    return f"{s:.1f} s" if round(s, 1) < 10 else f"{round(s):,} s"


def _rounded_up(nbytes: float) -> tuple:
    """``(bytes, text)``: ``nbytes`` rounded up to what the text shows exactly, a whole MiB below
    1,024 MiB and a tenth of a GiB from there."""
    whole = math.ceil(nbytes / _MIB)
    if whole < 1024:
        return whole * _MIB, f"{whole:,} MiB"
    tenths = math.ceil(nbytes / _GIB * 10)
    return math.ceil(tenths * _GIB / 10), f"{tenths / 10:,.1f} GiB"


def threshold(rate_mib_s: float) -> tuple:
    """``(bytes, text)``: BUDGET_S of drawing at this rate, rounded up as _rounded_up does, so a buffer
    of a fill whose faster form is a fixed number of times faster is refused exactly when it holds at
    least the size the sentence names."""
    return _rounded_up(BUDGET_S * rate_mib_s * _MIB)


def quant_tile(name: str, count: int, params: Optional[dict], what: Optional[str] = None) -> Optional[tuple]:
    """``(bytes, rows)``: what ``fast = true`` draws in full before it fills the rest of the buffer
    with rotated copies, as kerneltools.seed_patterns draws it. A code/scale fill (a pair) draws whole
    chunks of rows, a block-row of an e4m3 fill and ROW_CHUNK rows of the others, as many as reach
    FAST_TILE_BYTES; another quantized fill draws one tile of FAST_TILE_BYTES elements (``rows``
    False). Never more than the buffer. None when the generator refuses the layout, which the fill's
    own check then refuses in its words. ``what`` names the argument in the refusal of a host without the
    generator."""
    sp = _seed_patterns(what or name)
    try:
        q = sp.quant_params(name, int(count), params=params or None, label=name)
    except ValueError:
        return None
    if "format" not in q:
        return min(sp.FAST_TILE_BYTES, int(count)), False
    fmt, cols = q["format"], q["cols"]
    chunk = q["block"] * cols if fmt == "e4m3" else sp.ROW_CHUNK * (cols // sp.ROW_GROUP_FORMATS[fmt][0])
    tiles = min(q["chunks"], max(1, -(-sp.FAST_TILE_BYTES // chunk)))
    return min(tiles * chunk, int(count)), True


def _tile_speedup(nbytes: int, tile: int, full: float, rotated: float) -> float:
    """How many times faster the tile form is at least: drawing ``tile`` bytes at the full draw's rate,
    then the whole buffer at the tile form's measured rate, which already holds a tile drawn in full,
    bounds its time from above."""
    return 1.0 / (tile / nbytes + full / rotated)


def _tile_gate(tile: int, full: float, rotated: float) -> float:
    """The smallest buffer whose tile form is MIN_SPEEDUP times faster by _tile_speedup, or infinity
    when no buffer's is: a wide row makes a big tile, which only a big buffer repays."""
    room = 1.0 / MIN_SPEEDUP - full / rotated
    return tile / room if room > 0 else math.inf


def _fix(name: str, form: str, task: bool, speedup: float, tile: Optional[tuple]) -> Optional[str]:
    """The faster form, as the start of the second sentence, or None when there is none. The codes of a
    code/scale pair and its scales must both say fast = true, or the rotated code rows decode with the
    scales of other rows, so a fill tiled in whole rows names its scales fill too; which buffer pairs
    with it (a pair key, or the default pair) is plan_resolve._check_quant_pairs's to know, not this
    per-buffer check's, so the sentence says "if there is one"."""
    k = f"about {round(speedup):,} times faster because"
    if form == "full" and name in _TILED:
        rows = " of whole rows" if tile[1] else ""
        where = (f"its fill (and in the {name}_scales fill paired with it, if there is one)" if tile[1]
                 else "its fill")
        return (f"Set fast = true in {where}, which is at least {math.floor(speedup):,} times faster because it "
                f"draws only its first {_size_text(tile[0])} in full, as one tile{rows}, and fills the rest of "
                f"the buffer with rotated copies of it, so its bytes change and its values repeat with the tile")
    if form == "tile" and name in _TILED:
        return (f"Use fill = \"randbytes\" with fast = \"mix\" in place of {name}, which is {k} it draws "
                f"full-range random bytes as the mix fill, so its bytes change and any byte value can appear")
    if form == "full" and name in _MIXED:
        if task:
            return f"Set fast = \"mix\" in its fill, which is {k} it draws the mix fill, so its bytes change"
        return (f"Drop fast = false from its fill, which is {k} the fill then draws the mix fill, so its bytes "
                f"change")
    return None


def _faster_key(name: str, elem: str, form: str) -> Optional[tuple]:
    """The rate table's key of the faster form, or None when the form has none."""
    if name in _TILED and form == "full":
        return (name, elem, "tile")
    if name in _TILED and form == "tile":
        return ("randbytes", "u8", "mix") if elem == "u8" else None
    if name in _MIXED and form == "full":
        return (name, elem, "mix")
    return None


def refused_sizes() -> list:
    """``(fill, element type, form, size)`` for each form this check refuses, with the size it refuses
    that form from at the table's rates, as the sentences give it (a quantized fill of very wide rows,
    whose tile is big, is refused only from a larger size)."""
    out = []
    for (name, elem, form), rate in RATES_MIB_S.items():
        slow = JOB_RATES_MIB_S.get((name, elem, form))
        fast = JOB_RATES_MIB_S.get(_faster_key(name, elem, form))
        if slow and fast and fast >= MIN_SPEEDUP * slow:
            out.append((name, elem, form, threshold(rate)[1]))
    return out


#: Who draws the bytes, as the first sentence says it: a recipe is drawn by the KernelBox worker,
#: which expands it on its CPU into buffers already on the GPU (kernelbox/_run_buffers.py
#: _apply_output_seeds), and a fill KernelScope builds as data (the serve, or the command line) is
#: drawn before the dispatch.
_WHO = {"worker": ("the GPU worker's CPU draws", " while the worker holds the GPU"),
        "kernelscope": ("CUDA Explorer draws", " before the dispatch")}


def check_fill(what: str, name: str, elem: str, count: int, elem_bytes: int, fast, *,
               task: bool, drawn_by: str, params: Optional[dict] = None) -> Optional[Finding]:
    """The finding for one fill, or None when it matches no pattern: ``name`` is the plan's fill,
    ``fast`` its resolved form (after plan_resolve._with_fast_choice), ``params`` a quantized fill's
    layout keys, ``task`` whether the plan has a ``[task]`` table, and ``drawn_by`` "worker" for a recipe
    the KernelBox worker makes or "kernelscope" for bytes KernelScope (the serve or the command line)
    builds and ships as data. A plan with ``allow_slow = true`` gets these same sentences as its notes
    (the maintainer, 2026-11-25: "the same sentence as a warning")."""
    form = _form(fast, what)
    # the threshold and the first sentence take the table's rate; the speed-up takes the job's own rates
    key = (name, elem, form) if form else None
    fkey = _faster_key(name, elem, form) if key else None
    rate = RATES_MIB_S.get(key) if key else None
    slow_job, fast_job = JOB_RATES_MIB_S.get(key), JOB_RATES_MIB_S.get(fkey)
    if not rate or not slow_job or not fast_job:
        return None
    nbytes = int(count) * int(elem_bytes)
    limit, limit_text = threshold(rate)
    if nbytes < limit:
        return None
    tile = quant_tile(name, count, params, what) if name in _TILED else None
    if name in _TILED and tile is None:
        return None
    if form == "full" and name in _TILED:
        # the tile's speed-up grows with the buffer, so the size refused from is where it reaches
        # MIN_SPEEDUP when that is past the threshold: a buffer of this fill and layout is refused exactly
        # when it holds at least the size named, whether or not that size is a whole number of its rows
        gate = _tile_gate(tile[0], slow_job, fast_job)
        if gate == math.inf:
            return None
        limit, limit_text = max((limit, limit_text), _rounded_up(gate))
        if nbytes < limit:
            return None
        speedup = _tile_speedup(nbytes, tile[0], slow_job, fast_job)
    else:
        speedup = fast_job / slow_job
    if speedup < MIN_SPEEDUP:
        return None
    fix = _fix(name, form, task, speedup, tile)
    if fix is None:
        return None
    drawn = "in full" if form == "full" else f"as a {_size_text(tile[0])} tile"
    secs = nbytes / _MIB / rate
    where = "outside a [task] plan this check refuses" if task else "this check refuses"
    who, when = _WHO[drawn_by]
    first = (f"{what}: {who} its {_size_text(nbytes)} of {name} {drawn} at about {_rate_text(rate)}{when}, "
             f"which takes about {_secs_text(secs)}, and {where} such a buffer from {limit_text}.")
    if task:
        end = ", and any expected value recorded before stops matching; a [task] plan is never refused for this."
    else:
        end = ", or set allow_slow = true in the plan, which turns this refusal into a warning."
    return Finding(what, f"{first} {fix}{end}")


def allowed(state: dict) -> bool:
    """Whether the plan sets ``allow_slow = true``; a value other than true or false is refused."""
    v = state.get(ALLOW_KEY, False)
    if not isinstance(v, bool):
        from .plan_eval import PlanError
        raise PlanError("contract", f"'{ALLOW_KEY}' must be true or false, not a value of type "
                                    f"{type(v).__name__}: true turns this check's refusal into a warning, which "
                                    "puts the same sentences on the plan's notes")
    return v
