"""A plan's preprocessor defines (docs/PLAN_DEFINES.md §2).

``[defines]`` are C++ defines: each reaches nvcc as one ``-D`` through ``clang_setup.defines_to_flags``,
one value for the whole file, and inline SASS may read one as ``#NAME``. ``[sass_defines]`` are read only
by inline SASS, as ``#NAME``, and never reach nvcc, so a sweep may vary one with no compile.

Both tables go through the public ``defines`` check (``clang_setup.validate_defines``): the same name
rules, value forms and entry cap as a request's ``defines``. A ``[sass_defines]`` value must also be a
number that C++ and the assembler read alike (``clang_setup.define_value_is_number``), because it
becomes an immediate. A plan's own keys are closed (``plan_eval.PLAN_KEYS``), so the
two names are refused anywhere else in a plan only by the existing contract.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Mapping, Optional

from .plan_eval import PlanError

# clang_setup (clang, rsi_core) is imported where a defines table is read, never at import: the plan
# evaluator imports this module, and a module it loads early shadows a plan header of the same name
# (tests/test_plan_eval_sandbox_imports.py)

DEFINES_KEY = "defines"
SASS_DEFINES_KEY = "sass_defines"

#: The refusal codes this module raises.
PLAN_DEFINES_BAD = "plan_defines_bad"
SASS_DEFINE_NOT_NUMBER = "sass_define_not_number"
PLAN_DEFINE_TWICE = "plan_define_twice"
SASS_DEFINE_RESERVED = "sass_define_reserved"

#: the values ``define_value_is_number`` takes, in a person's words
NUMBER_FORMS = ("a number C++ and the assembler read alike: an integer such as 4 or -4 with no leading "
                "zero, a hex integer such as 0x10, or a decimal float such as 1.5 or 2.0e-3, with no "
                "suffix and no + sign")

#: the values ``define_value_is_number`` takes, in a person's words
NUMBER_FORMS = ("a number C++ and the assembler read alike: an integer such as 4 or -4 with no leading "
                "zero, a hex integer such as 0x10, or a decimal float such as 1.5 or 2.0e-3, with no "
                "suffix and no + sign")


@dataclass(frozen=True)
class PlanDefines:
    """One plan's two tables, name -> value text (``None`` for a bare C++ define), in the plan's order."""
    cpp: Dict[str, Optional[str]] = field(default_factory=dict)
    sass: Dict[str, str] = field(default_factory=dict)
    # whether the plan has a [sass_defines] table, empty or not: a run's plan is then held to the values the
    # inline SASS patch it launches bound (serve/plan_build_defines.sass_bound_mismatch)
    sass_table: bool = False


def token_pairs(tokens) -> Dict[str, Optional[str]]:
    """``["X=2", "Y"] -> {"X": "2", "Y": None}``: the ``-D`` tokens ``validate_defines`` makes, as a table."""
    out: Dict[str, Optional[str]] = {}
    for tok in tokens or []:
        name, eq, value = tok.partition("=")
        out[name] = value if eq else None
    return out


def pair_tokens(pairs: Mapping[str, Optional[str]]) -> list:
    """The inverse of :func:`token_pairs`."""
    return [n if v is None else f"{n}={v}" for n, v in pairs.items()]


def float_text(value: float) -> str:
    """A TOML float as plain decimal text with no exponent, the same double: ``1e-05`` -> ``0.00001``,
    ``1e20`` -> ``100000000000000000000.0``. An infinity or a NaN keeps Python's spelling."""
    import decimal
    import math
    if not math.isfinite(value):
        return repr(value)
    text = format(decimal.Decimal(repr(value)), "f")
    return text if "." in text else text + ".0"


def _table(state: Mapping, key: str) -> Dict[str, Optional[str]]:
    """One table checked as the public ``defines`` sugar is: ``{name: value text or None}``."""
    raw = state.get(key)
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise PlanError("contract", f"'{key}' must be a table {{NAME = value}}", code=PLAN_DEFINES_BAD)
    # TOML reads 1.5 as a float, which the request sugar does not take; its text is the same literal
    raw = {k: (float_text(v) if isinstance(v, float) else v) for k, v in raw.items()}
    from .clang_setup import validate_defines
    tokens, why = validate_defines(raw)
    if why is not None:
        raise PlanError("contract", f"[{key}]: {why}", code=PLAN_DEFINES_BAD)
    return token_pairs(tokens)


def sass_name_reserved(name: str) -> bool:
    """Whether a ``[sass_defines]`` name is one a shape table or a ``[sweep]`` key never sets as a define: a key
    the launch reads (plan_task.launch_key) or ``num_sms``, the GPU's SM count."""
    from .plan_task import launch_key           # it imports this module where it reads a plan
    return name == "num_sms" or launch_key(name)


def sass_reserved_error(name: str) -> PlanError:
    return PlanError("contract",
                     f"[{SASS_DEFINES_KEY}] {name} has the name of a plan or shape key, so a shape table or a "
                     f"[sweep] key named {name} would set the launch's {name}, never the define: rename it (in "
                     f"[{SASS_DEFINES_KEY}] and the #{name} rows)", code=SASS_DEFINE_RESERVED)


def read_plan_defines(state: Mapping) -> PlanDefines:
    """The plan's ``[defines]`` and ``[sass_defines]``, checked. Raises :class:`PlanError` (stage
    ``contract``) with a code from this module."""
    cpp = _table(state, DEFINES_KEY)
    sass_raw = _table(state, SASS_DEFINES_KEY)
    sass: Dict[str, str] = {}
    for name, value in sass_raw.items():
        if sass_name_reserved(name):
            raise sass_reserved_error(name)
        from .clang_setup import define_value_is_number
        if value is None or not define_value_is_number(value):
            raise PlanError("contract",
                            f"[{SASS_DEFINES_KEY}] {name} = {value!r}: a SASS define becomes an immediate, so "
                            f"its value is {NUMBER_FORMS}; a C++ define that is not one of these goes in "
                            f"[{DEFINES_KEY}]", code=SASS_DEFINE_NOT_NUMBER)
        sass[name] = value
    both = sorted(set(cpp) & set(sass))
    if both:
        raise PlanError("contract",
                        f"{', '.join(both)} {'is' if len(both) == 1 else 'are'} in both [{DEFINES_KEY}] and "
                        f"[{SASS_DEFINES_KEY}]; keep each name in one table: [{DEFINES_KEY}] if C++ reads it, "
                        f"else [{SASS_DEFINES_KEY}]", code=PLAN_DEFINE_TWICE)
    return PlanDefines(cpp=cpp, sass=sass, sass_table=state.get(SASS_DEFINES_KEY) is not None)


# ---------------------------------------------------------------------------------------------
# The file's one -D set (docs/PLAN_DEFINES.md §2 and §7.3)

PLAN_DEFINES_CONFLICT = "plan_defines_conflict"

#: ``defines_from`` and a define's ``source``: the request's whole set, else the stored launch and
#: build record's, both as before plans had defines; ``plan`` when only plans gave the set. A define's
#: ``source`` is ``infile`` when only in-file ``#plan`` blocks gave the name (docs/PLAN_DEFINES.md §3).
FROM_REQUEST, FROM_RECORD, FROM_PLAN, FROM_DEFAULT = "request", "launch_spec", "plan", "default"
PLAN_DEFINES_TOO_MANY = "plan_defines_too_many"
FROM_INFILE = "infile"
#: the sources a rebuild reads again from the plans and the source, rather than replaying
PLAN_SOURCES = (FROM_PLAN, FROM_INFILE)


@dataclass(frozen=True)
class DefineLayer:
    """One plan's defines as a build reads them: ``where`` names the plan to a person (a plan file,
    or a #plan block's file and line), and ``source`` is ``plan`` for a plan file and ``infile`` for an
    in-file ``#plan`` block. Only ``cpp`` reaches nvcc; ``sass`` is read to check that no C++ reads a
    SASS define."""
    where: str
    cpp: Dict[str, Optional[str]]
    source: str = FROM_PLAN
    sass: Dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class BuildDefines:
    """A build's resolved define set: the ``-D`` tokens in order, ``defines_from`` as before, and the
    layer each name came from."""
    tokens: list
    defines_from: str
    sources: Dict[str, str]


def _value_text(value: Optional[str]) -> str:
    return "a bare define" if value is None else repr(value)


def file_plan_defines(layers: list, settled=()) -> Dict[str, Optional[str]]:
    """``{name: value}`` that every plan layer agrees on, in first-seen order. Two layers that give one
    name two values raise :class:`PlanError` with code ``plan_defines_conflict``, naming both, unless the
    name is in ``settled``: the top set (the request's or the record's) gives it for the whole file."""
    out: Dict[str, Optional[str]] = {}
    seen: Dict[str, DefineLayer] = {}
    for layer in layers:
        for name, value in layer.cpp.items():
            if name in out and out[name] != value and name not in settled:
                first = seen[name]
                raise PlanError(
                    "contract",
                    f"{name} is {_value_text(out[name])} in {first.where} and {_value_text(value)} in "
                    f"{layer.where}, but a C++ define has one value for the whole file, because nvcc "
                    f"compiles the file once. Give {name} one value, or pass the value to the shared "
                    "code as a template argument in each kernel, or set it in the build request's "
                    "defines, which wins for the whole file", code=PLAN_DEFINES_CONFLICT)
            if name not in out:
                out[name], seen[name] = value, layer
    return out


def layer_sources(layers: list) -> Dict[str, str]:
    """``{name: plan | infile}``: ``infile`` for a name only in-file blocks gave."""
    out: Dict[str, str] = {}
    for layer in layers:
        for name in layer.cpp:
            if out.get(name) != FROM_PLAN:
                out[name] = layer.source
    return out


def resolve_build_defines(top_tokens: Optional[list], top_from: str,
                          plan: Mapping[str, Optional[str]],
                          plan_sources: Optional[Mapping[str, str]] = None) -> BuildDefines:
    """The build's define set: ``plan`` (from :func:`file_plan_defines`) with the top set on it, name
    by name, at most ``DEFINES_MAX_ENTRIES`` in all (else :class:`PlanError`). The top set is the request's whole set, else the stored record's, else None, exactly as a
    build chose it before plans had defines, so with no plan defines the tokens, their order and
    ``defines_from`` are what they were. A name both set keeps the plan's place in the order.
    ``plan_sources`` (:func:`layer_sources`) names each plan name's layer; absent, every one is ``plan``."""
    top = token_pairs(top_tokens)
    if not plan:
        # no plan defines: the set a build chose before plans had defines, token for token
        return BuildDefines(tokens=None if top_tokens is None else list(top_tokens),
                            defines_from=top_from, sources=dict.fromkeys(top, top_from))
    merged: Dict[str, Optional[str]] = dict(plan)
    sources: Dict[str, str] = {n: (plan_sources or {}).get(n, FROM_PLAN) for n in plan}
    for name, value in top.items():
        merged[name], sources[name] = value, top_from
    from .clang_setup import DEFINES_MAX_ENTRIES
    if len(merged) > DEFINES_MAX_ENTRIES:
        raise PlanError("contract", f"the build's defines from its plans and its request number {len(merged)}; "
                                    f"one build takes at most {DEFINES_MAX_ENTRIES}", code=PLAN_DEFINES_TOO_MANY)
    return BuildDefines(tokens=pair_tokens(merged),
                        defines_from=top_from if top_tokens is not None else FROM_PLAN,
                        sources=sources)


PLAN_DEFINES_MISMATCH = "plan_defines_mismatch"


def defines_mismatch(plan_cpp: Mapping[str, Optional[str]], build_tokens, build_sources) -> Optional[str]:
    """Why a run under a plan whose ``[defines]`` are ``plan_cpp`` would launch a build compiled with
    other values, or None. A name the build took from its request or its record (``build_sources`` says
    which; a build that records no sources took every name from one of them) was set over the plans on
    purpose, so it never refuses."""
    built = token_pairs(build_tokens)
    sources = build_sources if isinstance(build_sources, dict) else {}
    for name, value in plan_cpp.items():
        if name in built and (built[name] == value or sources.get(name) not in PLAN_SOURCES):
            continue
        compiled = (f"compiled it as {_value_text(built[name])}" if name in built
                    else "compiled without it")
        return (f"this plan sets {name} = {_value_text(value)}, but the build in force {compiled}: a "
                "plan's defines reach nvcc only when the kernel builds. Build the kernel again so its "
                "plans' defines apply; a named or project plan must give the same values as the main "
                "plan, or the build request's defines must give them")
    return None
