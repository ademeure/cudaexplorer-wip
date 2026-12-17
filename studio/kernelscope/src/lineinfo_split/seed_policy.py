"""KernelScope seed defaults, resolved before sending worker recipes."""
from numbers import Integral

#: The fill-rule generation applied, stamped into ``<stem>.resolved.json`` as ``fill_rules`` so
#: a rule change can tell old evaluations (docs/LAUNCH_PLAN.md "Stale evaluations"):
#: 1 (before 2026-09-10, unstamped): every fill salted by its parameter index, absent seed 0;
#: 2: an explicit ``salt`` wins, seeds 0 and 1 salt by index, others salt 0 (equal seeds give
#:    equal buffers), absent seed 1;
#: 3: randn / rand / randbytes draw the mix fast fill when ``fast`` is absent or true,
#:    except in a plan with a ``[task]`` table or a row with an eval digest, which keep rules 2's
#:    ``fast`` (``plan_resolve._with_fast_choice``).
FILL_RULES = 3

MIX_DEFAULT_FILLS = frozenset({"randn", "rand", "randbytes"})


def default_fast(pattern: str, fast):
    """The ``fast`` a fill draws with under rules 3: on :data:`MIX_DEFAULT_FILLS` absent or true
    is ``"mix"``, ``false`` stays stated; anything else as given."""
    if pattern in MIX_DEFAULT_FILLS and (fast is None or fast is True):
        return "mix"
    return fast

_INDEX_SALTED = frozenset({"zero", "zeros", "lis", "seq", "linspace",
                           "constant", "bits", "offsets"})
#: random patterns whose bytes follow the salt (tests/test_plan_eval_freshness.py pins the sets)
SALT_STREAM_PATTERNS = frozenset({
    "randn", "randbytes", "rand", "perm", "randint", "e4m3_uniform",
    "e2m1_uniform", "q2_uniform", "ue8m0", "e5m2"})
#: paired quantized fills: the salt only defaults ``pair``
PAIR_DEFAULT_PATTERNS = frozenset({
    "e4m3_randn", "e4m3_randn_scales", "e2m1_randn", "e2m1_randn_scales",
    "q2_randn", "q2_randn_scales",
    # NVFP4 and fp8-with-f32-scale pairs, keyed by `pair` (seed_patterns.PAIRED)
    "nvfp4_randn", "nvfp4_randn_scales", "e4m3_f32_randn", "e4m3_f32_randn_scales",
    "u4_awq", "u4_awq_scales", "u4_awq_zeros"})
#: exponent fills writing one repeated byte when lo == hi (no salt changes them): ue8m0 defaults
#: to 127..127, the e4m3/e2m1 scale halves to std's natural exponent
_SINGLE_EXPONENT_DEFAULT = {"ue8m0": 127, "e4m3_randn_scales": None,
                            "e2m1_randn_scales": None}


def _one_repeated_byte(pattern: str, spec: dict) -> bool:
    """This exponent fill writes one repeated byte, known from the recipe (``lo``/``hi`` default
    as seed_patterns.quant_params; a half-stated scale range may span two exponents)."""
    if pattern not in _SINGLE_EXPONENT_DEFAULT:
        return False
    lo, hi = spec.get("lo"), spec.get("hi")
    dflt = _SINGLE_EXPONENT_DEFAULT[pattern]
    if dflt is not None:
        lo = dflt if lo is None else lo
        hi = dflt if hi is None else hi
    elif lo is None and hi is None:
        return True                   # both ends at the natural exponent
    return lo is not None and lo == hi


#: patterns whose bytes no salt changes, so a stated salt is refused for them
SALT_FREE_PATTERNS = frozenset({"zero", "zeros", "seq", "linspace", "const", "constant", "bits",
                                "ones", "offsets"})


def fill_salt(pattern: str, spec: dict, argument_index: int) -> int:
    """An explicit salt wins; otherwise retain the default stream policy."""
    if "salt" in spec:
        salt = spec["salt"]
        if (isinstance(salt, bool) or not isinstance(salt, Integral)
                or not 0 <= salt <= (1 << 31) - 1):
            raise ValueError("salt must be an int 0..2147483647")
        if pattern in SALT_FREE_PATTERNS:
            raise ValueError(f"'salt' has no meaning for pattern {pattern!r}")
        return int(salt)
    if pattern in {"zero", "zeros", "lis", "seq", "linspace", "constant", "bits", "offsets"}:
        return argument_index
    return argument_index if int(spec.get("seed", 1)) in (0, 1) else 0


def drawn_differently_before_rules_2(pattern: str, spec: dict,
                                     argument_index: int) -> bool:
    """Fill rules 1 would have drawn other bytes for this resolved recipe: exactly when the seed
    is stated and not 0 or 1, the pattern streams from the salt, the index is not 0, no salt is
    stated, no ``pair`` is stated (paired fills), and an exponent range is not a single value
    (tests/test_plan_eval_freshness.py checks against the generator)."""
    if "salt" in spec or not argument_index:
        return False
    seed = spec.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, Integral) \
            or int(seed) in (0, 1):
        return False
    if pattern in _INDEX_SALTED:
        return False
    if _one_repeated_byte(pattern, spec):
        return False
    if pattern in PAIR_DEFAULT_PATTERNS:
        return "pair" not in spec
    return pattern in SALT_STREAM_PATTERNS


#: patterns whose bytes the index reaches through their salt (lis mixes it in)
_INDEX_IN_BYTES = frozenset({"lis"})


def position_dependent(pattern: str, spec: dict) -> bool:
    """The fill's bytes depend on its parameter position: ``lis``, and random fills with seed 0
    or 1 (absent means 1) and no ``salt`` (tests/test_run_digests.py); a resolved buffer's
    ``pair``/``lo``/``hi`` are read under ``fill_params`` too."""
    fp = spec.get("fill_params")
    if isinstance(fp, dict):
        spec = {**fp, **spec}
    if "salt" in spec:
        return False
    if pattern in _INDEX_IN_BYTES:
        return True
    if pattern in _INDEX_SALTED:
        return False
    seed = spec.get("seed", 1)
    if isinstance(seed, bool) or not isinstance(seed, Integral) \
            or int(seed) not in (0, 1):
        return False
    if _one_repeated_byte(pattern, spec):
        return False
    if pattern in PAIR_DEFAULT_PATTERNS:
        return "pair" not in spec
    return pattern in SALT_STREAM_PATTERNS
