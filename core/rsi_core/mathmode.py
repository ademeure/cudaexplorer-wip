"""The floating-point math of a CUDA build. ``with_default_math`` is the one
default for compiles of user kernels on every surface (owner ruling 10-14: fast
math unless the user or agent turns it off); ``math_mode`` is the ``math``
record every build reply carries; ``flushes_denormals`` says whether its FP32
math flushes denormals and ``flush_switch`` which switch decides it;
``math_mismatch_warning`` is the sentence
every A/B of two builds leads with when the sides differ.

nvcc and NVRTC share these spellings. Checked on CUDA 13.4 nvcc: an explicit
``--ftz``/``--prec-div``/``--prec-sqrt``/``--fmad`` overrides the value
``--use_fast_math`` implies, in either order; values are ``true``/``false`` only.
"""
from __future__ import annotations

from typing import Optional

# nvcc's defaults. --use_fast_math sets the FAST row and also maps sinf, expf,
# ... to their __ intrinsics, which no single switch does.
IEEE = {"ftz": False, "prec_div": True, "prec_sqrt": True, "fmad": True,
        "fast_intrinsics": False}
FAST = {"ftz": True, "prec_div": False, "prec_sqrt": False, "fmad": True,
        "fast_intrinsics": True}
_SWITCHES = {"ftz": "ftz", "prec-div": "prec_div", "prec-sqrt": "prec_sqrt",
             "fmad": "fmad"}
_FAST_MATH = ("-use_fast_math", "--use_fast_math")
_LABEL = {"fast": "fast-math", "ieee": "IEEE", "mixed": "mixed-math"}

#: how the A/B warning starts, so a reply that merges warnings can keep it first
MISMATCH_HEAD = "math mode differs"
#: the opt-out every surface takes in its flag list; never reaches the compiler
NO_FAST_MATH = "--no-fast-math"
#: what the opt-out becomes: nvcc's defaults spelled out (byte-identical cubins
#: to no switch, CUDA 13.4), so the list names its math and the default is idempotent
IEEE_FLAGS = ("--ftz=false", "--prec-div=true", "--prec-sqrt=true")


# options whose next argument belongs to another tool (ptxas, the host compiler,
# ...): a --fmad=false after -Xptxas is ptxas's, not an nvcc math switch
_FORWARDS = ("-Xptxas", "--ptxas-options", "-Xcompiler", "--compiler-options",
             "-Xlinker", "--linker-options", "-Xnvlink", "--nvlink-options",
             "-Xarchive", "--archive-options")
#: the switches that say a build's whole math with no --use_fast_math
_WHOLE = frozenset({"ftz", "prec_div", "prec_sqrt"})


def _math_tokens(flags) -> Optional[list]:
    """``[(flag, setting, value)]`` in order, or None when ``flags`` is not
    a list of strings. A two-token ``--ftz true`` reads as one."""
    found = _written_tokens(flags)
    return None if found is None else [t[2:] for t in found]


def _written_tokens(flags) -> Optional[list]:
    """``[(index, as written, flag, setting, value)]``: :func:`_math_tokens`
    with each switch's place in ``flags`` and its spelling there."""
    if not isinstance(flags, (list, tuple)) or not all(
            isinstance(f, str) for f in flags):
        return None
    out = []
    for i, flag in enumerate(flags):
        if i and flags[i - 1] in _FORWARDS:
            continue
        if flag in _FAST_MATH:
            out.append((i, flag, "--use_fast_math", None, None))
            continue
        name, eq, value = flag.lstrip("-").partition("=")
        key = _SWITCHES.get(name) if flag.startswith("-") else None
        if key is None:
            continue
        written = flag
        if not eq and i + 1 < len(flags):
            value = flags[i + 1]
            written = f"{flag} {value}"
        if value in ("true", "false"):
            out.append((i, written, f"--{name}={value}", key, value == "true"))
    return out


def _effective(flags) -> Optional[tuple]:
    """``(settings, math flags as given)`` or None when the flags are unknown."""
    tokens = _math_tokens(flags)
    if tokens is None:
        return None
    eff = dict(IEEE)
    if any(key is None for _flag, key, _value in tokens):
        eff.update(FAST)
    for _flag, key, value in tokens:
        if key is not None:
            eff[key] = value
    return eff, [flag for flag, _key, _value in tokens]


def with_default_math(flags) -> list:
    """The flags a compile of a user kernel runs with: ``--use_fast_math`` leads
    unless the list already has it or spells ftz, prec-div and prec-sqrt all out;
    a single precision switch is kept and overrides only its own setting (nvcc
    honours it after --use_fast_math). ``--no-fast-math`` becomes ``IEEE_FLAGS``
    (with the caller's own switches kept). ValueError when it meets fast math."""
    flags = list(flags or ())
    if NO_FAST_MATH in flags:
        rest = [f for f in flags if f != NO_FAST_MATH]
        named = {key for _f, key, _v in _math_tokens(rest)}
        if None in named:
            raise ValueError(f"{NO_FAST_MATH} contradicts --use_fast_math in "
                             "the same flags: keep one")
        # a switch the caller set stays theirs
        return rest + [f for f in IEEE_FLAGS
                       if _math_tokens([f])[0][1] not in named]
    named = {key for _f, key, _v in _math_tokens(flags)}
    if None in named or _WHOLE <= named:
        return flags
    return ["--use_fast_math"] + flags


def without_spelled_defaults(flags) -> list:
    """``flags`` without the IEEE_FLAGS tokens when no other token sets ftz, prec-div or
    prec-sqrt (they then only restate nvcc's defaults); else unchanged: there a token's
    position decides what nvcc does."""
    flags = list(flags)
    rest = [f for f in flags if f not in IEEE_FLAGS]
    named = {key for _f, key, _v in _math_tokens(rest)}
    return rest if not named & _WHOLE else flags


def math_mode(flags, opt_out: str = NO_FAST_MATH) -> Optional[dict]:
    """``{"mode": "fast"|"ieee"|"mixed", "flags": [...]}`` for the nvcc/NVRTC
    argv a build used, or None when the flags are unknown. ``flags`` lists the
    math switches as given (``--ftz true`` becomes ``--ftz=true``); ieee is
    nvcc's defaults (multiply-add contraction allowed or not). A fast record
    also names ``opt_out``, the surface's own way to turn fast math off."""
    found = _effective(flags)
    if found is None:
        return None
    eff, shown = found
    if eff == FAST:
        mode = "fast"
    elif all(eff[k] == IEEE[k] for k in IEEE if k != "fmad"):
        mode = "ieee"
    else:
        mode = "mixed"
    rec = {"mode": mode, "flags": shown}
    if mode == "fast":
        rec["opt_out"] = opt_out
    return rec


def flushes_denormals(flags) -> Optional[bool]:
    """Whether a build with ``flags`` flushes FP32 denormals to zero
    (``--ftz=true``, which ``--use_fast_math`` sets), or None when the flags
    are unknown."""
    found = _effective(flags)
    return None if found is None else found[0]["ftz"]


def flush_switch(flags) -> Optional[tuple]:
    """``(index, the switch as written)`` that decides whether ``flags``
    flush FP32 denormals: the last ``--ftz`` switch, else the first fast-math
    switch; None when neither is there or the flags are unknown. An argument
    forwarded to another tool (``-Xptxas --ftz=true``) never counts."""
    tokens = _written_tokens(flags) or []
    ftz = [t for t in tokens if t[3] == "ftz"]
    fast = [t for t in tokens if t[3] is None]
    pick = ftz[-1] if ftz else (fast[0] if fast else None)
    return None if pick is None else (pick[0], pick[1])


def math_mismatch_warning(flags_a, flags_b,
                          labels=("A", "B")) -> Optional[str]:
    """The sentence an A/B reply leads with when its two builds select
    different math, else None (same math, or either side's flags unknown:
    no guess)."""
    ea, eb = _effective(flags_a), _effective(flags_b)
    if ea is None or eb is None or ea[0] == eb[0]:
        return None

    def side(label, flags):
        rec = math_mode(flags)
        shown = " ".join(rec["flags"]) or "no math flags"
        return f"{label} {_LABEL[rec['mode']]} ({shown})"

    return (f"{MISMATCH_HEAD}: {side(labels[0], flags_a)}, "
            f"{side(labels[1], flags_b)}: outputs and timings are not "
            "comparable as an edit; rebuild both sides with the same math flags")
