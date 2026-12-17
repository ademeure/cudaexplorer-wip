"""Operator policy for user nvcc flags at the live HTTP boundary. No shell runs,
but nvcc switches can name host paths, forward options to host tools or load
plugins, so public serves accept only a few code-generation controls unless the
operator opts into arbitrary argv.
"""
from __future__ import annotations

import os
import re
from typing import Optional, Tuple


ENV_VAR = "KSCOPE_NVCC_FLAGS_POLICY"
POLICIES = ("safe", "arbitrary")
DEFAULT_POLICY = "safe"

# Device-codegen options naming no files, programs, plugins, include roots or
# host/linker arguments; the status description and validator derive from this table.
SAFE_FLAG_SPECS = (
    ("use_fast_math", "--use_fast_math", "fast math bundle"),
    ("ftz_true", "--ftz=true", "flush denormals to zero"),
    ("ftz_false", "--ftz=false", "preserve denormals"),
    ("prec_div_true", "--prec-div=true", "precise division"),
    ("prec_div_false", "--prec-div=false", "approximate division"),
    ("prec_sqrt_true", "--prec-sqrt=true", "precise square root"),
    ("prec_sqrt_false", "--prec-sqrt=false", "approximate square root"),
    ("fmad_true", "--fmad=true", "permit multiply-add contraction"),
    ("fmad_false", "--fmad=false", "disable multiply-add contraction"),
    ("restrict", "--restrict", "assert restricted pointer aliases"),
    ("device_vectorization", "--extra-device-vectorization",
     "enable extra device vectorization"),
    # a front-end relaxation with no path or forwarding: host constexpr functions
    # (std::min in a template constant) become device-callable, as CUTLASS expects
    ("expt_relaxed_constexpr", "--expt-relaxed-constexpr",
     "allow host constexpr functions in device code"),
)
_SAFE_EXACT = {flag for _id, flag, _description in SAFE_FLAG_SPECS}
_OPT_RE = re.compile(r"-O[0-3]")
_MAXREG_RE = re.compile(
    r"(?:-maxrregcount|--maxrregcount)=([1-9][0-9]{0,2})")
# the register cap with any value: out of range (1..255) refuses by name, not as unknown
_MAXREG_ANY_RE = re.compile(r"(?:-maxrregcount|--maxrregcount)=\S*")

# even arbitrary mode keeps the server-owned input, output and compilation mode
_SERVER_OWNED = {
    "-o", "--output-file", "-E", "--preprocess", "-run", "--run",
    "-c", "--compile", "-dc", "--device-c", "-dw", "--device-w",
    "-cubin", "--cubin", "-ptx", "--ptx", "-fatbin", "--fatbin",
    "-dlink", "--device-link", "-lib", "--lib", "--link",
}


# ptxas -v in every forwarded spelling: a successful build keeps no compiler
# output, and the reply's ``kernels`` rows carry its numbers
_PTXAS_OPT_RE = re.compile(r"(?:-Xptxas|--ptxas-options)=(.*)")
_VERBOSE = {"-v", "--verbose"}
PTXAS_VERBOSE_WHY = (
    "ptxas -v output is not kept: a build that succeeds returns no compiler "
    "output. The build reply's kernels rows have its numbers for each kernel "
    "(registers, shared_bytes, local_bytes: spills or local arrays, "
    "stack_bytes), read from the built cubin; drop the flag.")


# A raw -D reaching nvcc alone makes the splitter describe a #if branch nvcc
# never compiled: refused, pointing at ``defines``, which feeds both channels.
def _is_raw_define(flag: str) -> bool:
    return (flag in ("-D", "--define", "--define-macro")
            or flag.startswith("-D")
            or flag.startswith("--define=")
            or flag.startswith("--define-macro="))


def _asks_ptxas_verbose(flags: list) -> bool:
    for i, flag in enumerate(flags):
        m = _PTXAS_OPT_RE.fullmatch(flag)
        if m and set(m.group(1).split(",")) & _VERBOSE:
            return True
        if flag in ("-Xptxas", "--ptxas-options") and i + 1 < len(flags) \
                and set(flags[i + 1].split(",")) & _VERBOSE:
            return True
    return False


def resolve_policy(value: Optional[str] = None) -> str:
    """Resolve ``safe|arbitrary``; invalid operator configuration fails shut."""
    raw = value if value is not None else os.environ.get(ENV_VAR)
    policy = (raw or DEFAULT_POLICY).strip().lower()
    if policy not in POLICIES:
        raise ValueError(f"{ENV_VAR}={policy!r} is invalid; expected "
                         f"{'|'.join(POLICIES)}")
    return policy


def policy_status(policy: Optional[str] = None) -> dict:
    p = resolve_policy(policy)
    return {
        "policy": p,
        "arbitrary": p == "arbitrary",
        "env": ENV_VAR,
        "safe_flags": [
            {"id": flag_id, "flag": flag, "description": description}
            for flag_id, flag, description in SAFE_FLAG_SPECS
        ],
        "safe_patterns": ["-O0..-O3", "-maxrregcount=1..255"],
    }


def validate_flags(flags, *, policy: Optional[str] = None,
                   label: str = "'nvcc_flags'") -> Tuple[Optional[list],
                                                        Optional[str]]:
    """``(clean, error)`` for a request's argv tokens; ``None`` is preserved
    (layer-specific meaning, e.g. the fast-math default). Nothing is shell-expanded."""
    if flags is None:
        return None, None
    if (not isinstance(flags, list) or len(flags) > 16
            or not all(isinstance(x, str) and 0 < len(x) <= 64
                       for x in flags)):
        return None, (f"{label} must be a list of <=16 argv flag strings "
                      "(each <=64 chars)")
    try:
        p = resolve_policy(policy)
    except ValueError as exc:
        return None, str(exc)
    clean = list(flags)
    if _asks_ptxas_verbose(clean):
        return None, f"{label}: {PTXAS_VERBOSE_WHY}"
    if p == "safe":
        raw_d = [flag for flag in clean if _is_raw_define(flag)]
        if raw_d:
            return None, (
                f"{label} may not carry a raw preprocessor define {raw_d}; "
                "use the 'defines' field ({NAME: value}) instead — it is "
                "validated and threaded into BOTH NVCC and the line-splitting "
                "parse, which a bare -D is not")

        def safe_flag(flag: str) -> bool:
            if flag in _SAFE_EXACT or _OPT_RE.fullmatch(flag):
                return True
            match = _MAXREG_RE.fullmatch(flag)
            return bool(match and int(match.group(1)) <= 255)

        bad = [flag for flag in clean if not safe_flag(flag)]
        if bad:
            # name the control the user set: an out-of-range cap is the Max registers field
            regs = [flag for flag in bad if _MAXREG_ANY_RE.fullmatch(flag)]
            other = [flag for flag in bad if flag not in regs]
            parts = []
            if regs:
                parts.append(f"{' '.join(regs)}: max registers "
                             "(-maxrregcount) takes 1..255")
            if other:
                # a public or personal serve refuses the arbitrary policy at startup and says so
                # to its op workers (server.py), so there no operator can allow any flag
                offer = ("" if os.environ.get("KSCOPE_NVCC_ARBITRARY_REFUSED") else
                         f"; the operator may set {ENV_VAR}=arbitrary to allow any flag")
                parts.append(
                    f"{' '.join(other)} "
                    f"{'is' if len(other) == 1 else 'are'} not allowed by "
                    "the server's safe NVCC policy (it takes fast math, "
                    "-O0..-O3, -maxrregcount=1..255 and the named codegen "
                    f"switches{offer})")
            return None, f"{label}: " + "; ".join(parts)
        return clean, None

    bad_owned = [flag for flag in clean
                 if flag in _SERVER_OWNED
                 or flag.startswith("--output-file=")]
    if bad_owned:
        return None, (f"{label} may not override server-owned input/output/"
                      f"compile-mode switches: {bad_owned}")
    non_switch = [flag for flag in clean if not flag.startswith("-")]
    if non_switch:
        return None, (f"{label} arbitrary mode still requires each argv token "
                      f"to be a switch (use combined or --key=value forms): "
                      f"{non_switch}")
    return clean, None
