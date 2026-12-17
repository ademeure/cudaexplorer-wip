"""Evaluate one KernelScope plan file (docs/LAUNCH_PLAN.md): a TOML plan in-process, a Python plan
in the `python -m lineinfo_split.plan_eval` sandbox (a JSON job on stdin, a JSON result on stdout).
Both formats resolve through the one resolve_state; plan_task, plan_resolve and plan_launch hold the
[task], resolver and launch stages, re-exported here."""
from __future__ import annotations

MADE_UP_FILE = "made_up.json"
MADE_UP_SCHEMA = "lineinfo-split/made-up@1"

from .seed_policy import FILL_RULES, fill_salt
from .plan_infile import INFILE_PLAN_SYNTAX, STACKING_WORDS, block_chain, merge_plan_states, stack_paths

# base64 and hmac are imported where used: the sandbox runs in the artifact directory, and a
# local hmac.py must not execute before the trust check and RLIMIT_FSIZE (or shadow a HEADER name).
import ast
import collections
import contextlib
import contextvars
import copy
import hashlib
import importlib.util
import inspect  # noqa: F401 - with itertools, the stage modules' imports load at startup as before
import io
import itertools  # noqa: F401
import json
import math
import os
import re
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field
from typing import Callable, Dict, Optional, Tuple

import numpy as np

from rsi_core import digest as _dg

SCHEMA = "lineinfo-split/plan@1"
_PARTS = ("plan_task", "plan_resolve", "plan_launch")


def __getattr__(name: str):
    # plan_eval.<name> still finds what moved to the stage modules
    for mod in () if name.startswith("__") else _PARTS:     # the import system probes __path__
        found = vars(importlib.import_module("." + mod, __package__))
        if name in found:
            return found[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def resolve_gpu_count(plan, **kw):
    """How many GPUs a launch asks for (1, a count up to the worker's cap, or "auto"), by the
    rule KernelBox applies too. KernelScope's one reach of kerneltools.launch_limits for it.
    plan_launch calls it for every plan with the plan's directory on sys.path, so it loads the
    evaluator's own module (_own_import), never a kerneltools beside the plan."""
    return _own_import("kerneltools.launch_limits").resolve_gpu_count(plan, **kw)

#: The key of the first p<i> placeholder row that holds why the kernel's names are unknown: its
#: source listing raised, or listed no such kernel past a fatal diagnostic
#: (launch/entry.py:resolve_entry_args). No row of a listing that parsed carries it.
NAME_UNKNOWN = "name_unknown"


def unknown_names_words(cause) -> str:
    """The words a refusal that looks a parameter up by name appends when ``cause`` is set."""
    if not cause:
        return ""
    return f" (the source could not be parsed, so its names are unknown: {cause})"


def names_unknown_note(rows) -> str:
    """:func:`unknown_names_words` for parameter rows, from the row that carries a cause."""
    return unknown_names_words(next((r[NAME_UNKNOWN] for r in rows or ()
                                     if isinstance(r, dict) and r.get(NAME_UNKNOWN)), None))


DEFAULT_TOL = 1e-5

# What `bench: true` means, one definition: the webui sends it, a plan's `bench = true` and
# serve/run.py's request `"bench": true` expand to it.
DEFAULT_BENCH = {"benchtime": 0.25, "warmup": 10}

# kerneltools.phased.REQUEST_KEY and kerneltools.power.REQUEST_KEY, spelled out here because loading
# the evaluator must import no kerneltools (test_plan_ops runs an ordinary plan to prove it).
# test_phased_timing_parity holds both names to kerneltools.
_PHASED_KEY, _POWER_KEY = "phased", "power"
# kerneltools.power.RAW_VALUE: the power value that returns the raw series
_POWER_RAW = "raw"
# what a timed run reads from its last timed launch (KernelBox's run_cubin_bench_verify_last_launch
# and run_cubin_bench_readback_last_launch): the check of it, and its outputs for the .h5
LAST_LAUNCH_KEYS = ("verify_last_launch", "readback_last_launch")
# why KernelBox refuses a true last-launch key beside phased (kernelbox/_run_bench_spec.py)
LAST_LAUNCH_PHASED_WHY = ("a phased run times its launches back to back in the worker and reads "
                          "none of them, so it has no timed launch to check, save or read stamps "
                          "from")
# the kernel's own time, from the %globaltimer stamps each CTA writes into the buffer parameter it
# names (KernelBox's benchmark.span and run_cubin_bench_span; docs/LAUNCH_PLAN.md "Span timing")
SPAN_KEY = "span"
SPAN_CAPABILITY = "run_cubin_bench_span"
#: a span record's 64-bit words per CTA (KernelBox's _bench_span.RECORD_WORDS)
SPAN_RECORD_WORDS = 4
# a pre-phase: another function of the same build launched before every timed launch, outside the
# timing, on the kernel's parameters (KernelBox's benchmark.pre_steps; docs/LAUNCH_PLAN.md
# "A pre-phase")
PRE_KEY = "pre"
PRE_STEPS_CAPABILITY = "run_cubin_bench_pre_steps"
_PRE_TABLE_KEYS = ("function", "grid", "block", "smem")
BENCH_KEYS = ("benchtime", "warmup", "wall_time", "launches", "launch_window_us",
              "l2_start", "l2_mode", "l2_flush", "l2_dirty", "l2_read_only",
              _PHASED_KEY, _POWER_KEY, "launch_times", SPAN_KEY, PRE_KEY) + LAST_LAUNCH_KEYS
# A plan's bench table also says whether a plain run (a run request that names no bench of its own)
# is timed: `timed = false` keeps the settings for timed runs and leaves plain runs untimed, and a
# table without it (or with `timed = true`) times them. It is KernelScope's own switch, not a
# benchmark key, so a run request's bench refuses it and it never reaches KernelBox (bench_timed
# takes it out before bench_wire judges the rest).
TIMED_KEY = "timed"
PLAN_BENCH_KEYS = BENCH_KEYS + (TIMED_KEY,)
# launch_times on the wire: run_cubin@1's benchmark.samples, KernelBox's name for it, which a
# request that sends a wired table back carries
LAUNCH_TIMES_WIRE = "samples"
BENCH_MAX_LAUNCHES = 1024
# Perf times a kernel for at most 1000 ms
BENCH_MAX_BENCHTIME_S = 1.0
# the bench keys only an unphased run honours (kerneltools.phased.REFUSED says why a phased run
# cannot), and the one l2_start a phased run gives (kerneltools.phased.L2_STARTS);
# test_phased_timing_parity holds both to kerneltools
UNPHASED_KEYS = ("benchtime", "launches", "launch_window_us", "wall_time",
                 "l2_mode", "l2_flush", "l2_dirty", "l2_read_only", "launch_times",
                 LAUNCH_TIMES_WIRE)
PHASED_L2_STARTS = ("warm",)


def unphased_keys(bench: dict) -> list:
    """The keys of ``bench`` that only an unphased run honours: Perf's settings."""
    out = [k for k in UNPHASED_KEYS if k in bench]
    if "l2_start" in bench and bench["l2_start"] not in PHASED_L2_STARTS:
        out.append("l2_start")
    return out


def phased_last_launch(bench) -> list:
    """The keys that read the timed launches (the last-launch keys set true, and ``span``) that
    ``bench`` names beside ``phased``, which KernelBox refuses together
    (:data:`LAST_LAUNCH_PHASED_WHY`). The one test every route asks: a run that a phased_timing
    choice or the plan's phases made phased drops them with a note
    (:func:`resolve_phased_timing`), and a table that names both itself is refused
    (:func:`bench_wire`)."""
    if not isinstance(bench, dict) or _PHASED_KEY not in bench:
        return []
    return [k for k in LAST_LAUNCH_KEYS if bench.get(k) is True] + [
        k for k in (SPAN_KEY, PRE_KEY) if bench.get(k) is not None]


def phased_last_launch_refusal(hits) -> str:
    """The refusal of a bench that names ``hits`` (:func:`phased_last_launch`) beside phased."""
    named = " and ".join(f"bench.{k}" for k in hits)
    return (f"{named} cannot go with bench.phased: {LAST_LAUNCH_PHASED_WHY}; leave "
            f"{'it' if len(hits) == 1 else 'them'} out, or time the run unphased (no bench.phased, "
            f'or {PHASED_TIMING_KEY} "off")')


def bench_timed(bench: dict) -> Tuple[bool, dict]:
    """A plan's bench table -> (whether a plain run is timed, the table without the switch).
    Raises ValueError, naming the key, for a value other than true or false."""
    if TIMED_KEY not in bench:
        return True, bench
    timed = bench[TIMED_KEY]
    if not isinstance(timed, bool):
        raise ValueError(f"bench.timed must be true or false (false keeps these settings for timed "
                         f"runs and leaves a plain run untimed); it is {timed!r:.40}")
    return timed, {k: v for k, v in bench.items() if k != TIMED_KEY}


def split_bench(bench: dict) -> Tuple[dict, object]:
    """Keep Perf settings and Power phases separately, so either measurement can use its own
    settings. Implicit plan measurements use these phases regardless of the Perf keys."""
    phased = bench.get(_PHASED_KEY)
    if phased in (None, False):
        return bench, None
    return {k: v for k, v in bench.items() if k != _PHASED_KEY}, phased


# the directories a plan or a header put on sys.path (_load_module, _cwd_on_path in evaluate)
_PLAN_PATHS: list = []


def _own_path() -> list:
    """sys.path without the entries the plans and headers put there. Each went in at the front,
    so the first ones of its directory go, and the evaluator's own entry for the same directory
    stays: a plan in the evaluator's own import root shadows
    nothing."""
    left: dict = {}
    for d in _PLAN_PATHS:
        a = os.path.abspath(d)
        left[a] = left.get(a, 0) + 1
    out = []
    for d in sys.path:
        a = os.path.abspath(d or os.curdir)
        if left.get(a):
            left[a] -= 1
            continue
        out.append(d)
    return out


class _OwnSpec:
    """A meta path finder that answers one name with one spec, so the import system loads the
    evaluator's own copy under its own module lock, as any import of that name waits for."""

    def __init__(self, name: str, spec):
        self.name, self.spec = name, spec

    def find_spec(self, fullname, path=None, target=None):
        return self.spec if fullname == self.name else None


def _own_spec(top: str):
    """The spec the import system would find for ``top`` with the plans' and headers' entries
    left off sys.path: each meta path finder in turn, the path finder searching only
    :func:`_own_path`, so an editable install's hook still
    answers."""
    import importlib.machinery
    own = _own_path()
    for finder in list(sys.meta_path):
        if finder is importlib.machinery.PathFinder:
            spec = importlib.machinery.PathFinder.find_spec(top, own)
        elif callable(getattr(finder, "find_spec", None)):
            spec = finder.find_spec(top, None)
        else:
            continue
        if spec is not None:
            return spec
    return None


def _own_import(modname: str):
    """Import one of this evaluator's own modules (kerneltools.*, h5py) as the evaluator's own
    path finds it, never from a directory a plan or a header put on sys.path: a module beside a
    trusted plan is no part of its grant, so it never runs in place of the evaluator's.
    The top package loads from that spec through the import system and its module
    lock, so a concurrent import waits for it whole, with
    sys.path untouched, so another thread's edit to it survives. A copy the
    plan imported first is refused before any of its submodules runs,
    and a module the evaluator lacks raises ModuleNotFoundError, which its callers
    word."""
    import importlib
    if not _PLAN_PATHS:
        return importlib.import_module(modname)
    top = modname.split(".")[0]
    spec = _own_spec(top)
    if spec is None or not spec.origin or spec.loader is None:
        raise ModuleNotFoundError(f"{top} is not on this evaluator's own path", name=top)
    want = os.path.realpath(spec.origin)
    have = sys.modules.get(top)
    if have is None:
        finder = _OwnSpec(top, spec)
        sys.meta_path.insert(0, finder)
        try:
            importlib.import_module(top)
        finally:
            try:
                sys.meta_path.remove(finder)
            except ValueError:
                pass
        # another thread may have imported the name first, from wherever it found it
        have = sys.modules.get(top)
    if os.path.realpath(getattr(have, "__file__", None) or os.curdir) != want:
        raise ImportError(f"{top} resolved to {getattr(have, '__file__', None)}, not to this "
                          f"evaluator's own {want}: a {top} beside the plan or its header; "
                          "rename it", name=top)
    return importlib.import_module(modname)


def _load_own_lazy_imports() -> None:
    """Load what the evaluator imports lazily for a plan before a Python plan's directory joins
    sys.path, so none of it is found beside the plan: sasspatch and its imports, which
    plan_launch's checks reach for every plan; the blake3 that rsi_core.digest loads on first use;
    the secrets (with its hmac and random) that numpy.random's bit generator imports when a seeded
    fill first draws; the tomllib that an in-file
    #plan block's parse loads (load_toml_state); and toolbox, with the concurrent.futures, logging
    and tempfile it imports, which an h5 binding's path check reaches (_resolve_h5). Beyond its
    imports and definitions, toolbox's module only registers two fork hooks, which find no lock
    held and no descriptor to close in an evaluator. sasspatch loads in every plan's evaluation
    anyway, as toolbox does in every evaluator a sandboxed worker starts (lineinfo_split's
    __init__), and the rest are small standard and compiled modules, so this mostly moves work
    earlier. A plan that imports a helper module beside it named like one of these standard modules
    (secrets, hmac, random, tomllib, tempfile, logging, concurrent, or another module sasspatch or
    toolbox imports, base64 among them) now gets the standard module instead.

    kerneltools (launch_limits for every plan, seed_patterns for most fills), h5py and torch stay
    lazy, the last two because most plans need neither, and load through _own_import, which takes
    the top package from the evaluator's own path. The modules these packages import in turn
    (torch's opt_einsum among them) still search the plan's directory, and the resolved plan names
    any found there in ``modules_beside`` (:func:`evaluate`)."""
    import hmac  # noqa: F401
    import random  # noqa: F401
    import secrets  # noqa: F401
    import tomllib  # noqa: F401
    from . import sasspatch, toolbox  # noqa: F401
    _dg.blake3_module()


def _load_phased():
    return _own_import("kerneltools.phased")


def _load_power():
    return _own_import("kerneltools.power")


# the bench keys kerneltools judges, each with its one module (the two definitions KernelBox
# judges them with); any other key is no kerneltools question
_BENCH_JUDGES = {_PHASED_KEY: ("kerneltools.phased", _load_phased),
                 _POWER_KEY: ("kerneltools.power", _load_power)}
# Where kerneltools must be importable: the serve's own path, or the plan evaluator's sandbox,
# whose PYTHONPATH serve/plan_subproc.py builds (lineinfo_split, kerneltools, rsi_core).
_KERNELTOOLS_PATHS = ("this process's PYTHONPATH (the serve's own, or the plan evaluator's, "
                      "which serve/plan_subproc.py builds)")


def _kerneltools_missing(e: ModuleNotFoundError, module: str) -> bool:
    """Whether ``e`` says ``module`` (or kerneltools itself) is missing, rather than that a
    present kerneltools failed on one of its own imports, which must surface as itself."""
    return e.name in ("kerneltools", module)


def _bench_judge(key: str):
    """The kerneltools module that judges ``bench.<key>``, the one definition KernelBox judges it
    with: kerneltools.phased for phased and kerneltools.power for power, and no other key.
    bench_wire asks only for a table that carries the key, so an ordinary plan's eval imports
    neither."""
    if key not in _BENCH_JUDGES:
        raise KeyError(f"no kerneltools module judges bench.{key}; only "
                       f"{sorted(_BENCH_JUDGES)} are judged there")
    module, load = _BENCH_JUDGES[key]
    try:
        return load()
    except ModuleNotFoundError as e:
        if not _kerneltools_missing(e, module):
            raise
        raise ValueError(f"bench.{key} is judged by {module}, which is not on "
                         f"{_KERNELTOOLS_PATHS}: {e}") from e


# a max no phased setting reaches, so the permissive spec bounds nothing and only floors
_PERMISSIVE_MAX = 10 ** 9


def permissive_phased_spec() -> dict:
    """kerneltools.phased's schema with every key's max and every limit raised out of reach:
    the key set, types, floors and refused keys stay, and no bound refuses. The plan evaluator
    judges with it, because the server that will run the plan enforces its own bounds
    (mcp_exec._check_phased judges them before anything is staged), and a dev server may lift
    them (design section 4.3)."""
    judge = _bench_judge(_PHASED_KEY)
    return judge.schema(limits={**{k: _PERMISSIVE_MAX for k in judge.KEY_NAMES},
                                **{k: _PERMISSIVE_MAX for k in judge.LIMITS}})


# what a refusal under the permissive spec says in place of the out-of-reach max it quotes
_SERVER_BOUND = " ms up (the KernelBox server's own bound applies at dispatch)"


def _phased_check(bench: dict, spec: Optional[dict]):
    """kerneltools.phased.check_bench on ``bench`` against ``spec``, or against the permissive
    spec, whose refusals of a value under a floor name the floor and leave the ceiling to the
    server rather than quote an out-of-reach max."""
    judge = _bench_judge(_PHASED_KEY)
    if spec is not None:
        return judge.check_bench(bench, spec=spec, label="bench")
    try:
        return judge.check_bench(bench, spec=permissive_phased_spec(), label="bench")
    except judge.PhasedError as e:
        raise judge.PhasedError(str(e).replace(f" to {_PERMISSIVE_MAX} ms", _SERVER_BOUND)) \
            from None


def bench_wire(bench: dict, *, spec: Optional[dict] = None,
               implied: Optional[list] = None) -> dict:
    """A plan's or a request's bench table as the run_cubin@1 ``benchmark`` block, validated. With
    ``phased``, kerneltools.phased judges the settings against ``spec`` (a server's advertised
    schema; default :func:`permissive_phased_spec`, which leaves bounds to the server) and
    refuses the keys a phased item cannot honour, the measured phase's length replaces the
    default benchtime, and ``power`` defaults to "raw", because the interval table is drawn
    from the raw series (design sections 10.1 and 11). ``implied``, when given, gains each key
    this added that the table did not name."""
    # `samples` is launch_times as the evaluated bench spells it, so an evaluated table checks again as itself
    if unknown := sorted(str(k) for k in bench if k not in BENCH_KEYS and k != LAUNCH_TIMES_WIRE):
        raise ValueError(f"bench: unknown key(s) {unknown}; bench takes {list(BENCH_KEYS)}")
    phased = _PHASED_KEY in bench and _phased_check(bench, spec) is not None
    bt = bench.get("benchtime", DEFAULT_BENCH["benchtime"])
    if not phased and (isinstance(bt, bool) or not isinstance(bt, (int, float))
                       or not 0 < float(bt) <= BENCH_MAX_BENCHTIME_S):
        raise ValueError(f"bench.benchtime is the perf target time in seconds: more than 0 and "
                         f"at most {BENCH_MAX_BENCHTIME_S:g} s (1000 ms); it is {bt!r:.40}")
    wu = bench.get("warmup", DEFAULT_BENCH["warmup"])
    if isinstance(wu, bool) or not isinstance(wu, int) or not 0 <= wu <= 200:
        raise ValueError("bench.warmup must be an int 0..200")
    wt = bench.get("wall_time", False)
    if not isinstance(wt, bool):
        raise ValueError("bench.wall_time must be a boolean (true to add "
                         "wall-clock stats beside the GPU-event stats) or absent")
    # off unless asked: with it off nothing is recorded and the run costs what it always did
    lt = bench.get("launch_times", bench.get(LAUNCH_TIMES_WIRE, False))
    if not isinstance(lt, bool):
        raise ValueError("bench.launch_times must be true or false (true records the time of "
                         "every launch, warm-ups included, for a graph and a CSV)")
    out = {"warmup": wu} if phased else {"benchtime": float(bt), "warmup": wu}
    if phased:
        # as asked: true means the defaults of the server that runs it
        value = bench[_PHASED_KEY]
        out[_PHASED_KEY] = value if value is True else dict(value)
    if _POWER_KEY in bench:
        _bench_judge(_POWER_KEY).check_power(bench[_POWER_KEY], "bench.power")
        out[_POWER_KEY] = bench[_POWER_KEY]
    elif phased:
        # kerneltools.power.RAW_VALUE, spelled out so a phased table loads no kerneltools.power
        # (test_phased_timing_parity holds the two equal); power = false still wins
        out[_POWER_KEY] = _POWER_RAW
        if implied is not None:
            implied.append(_POWER_KEY)
    if "launches" in bench:
        n = bench["launches"]
        if n != "auto" and (isinstance(n, bool) or not isinstance(n, int)
                            or not 1 <= n <= BENCH_MAX_LAUNCHES):
            raise ValueError(f"bench.launches must be an int 1..{BENCH_MAX_LAUNCHES} or \"auto\" (launches "
                             f"per timed sample; every time is per launch)")
        out["launches"] = n
    if "launch_window_us" in bench:
        w = bench["launch_window_us"]
        if isinstance(w, bool) or not isinstance(w, (int, float)) or not 10 <= w <= 100000:
            raise ValueError("bench.launch_window_us must be a number in [10, 100000] (microseconds; "
                             "launches \"auto\" fits a sample to it)")
        out["launch_window_us"] = w
    from rsi_core.l2_policy import wire_l2_keys
    out.update(wire_l2_keys(bench))
    if wt:
        out["wall_time"] = True
    if lt:
        out[LAUNCH_TIMES_WIRE] = True
    if phased and (hits := phased_last_launch(bench)):
        raise ValueError(phased_last_launch_refusal(hits))
    if SPAN_KEY in bench:
        out[SPAN_KEY] = _span_name(bench)
    if PRE_KEY in bench:
        out[PRE_KEY] = _pre_table(bench[PRE_KEY])
        if bench.get("launches", 1) not in (1, "auto"):
            raise ValueError("bench.pre runs before each timed launch, and the launches of one "
                             "sample run back to back with nothing between them: give launches 1 "
                             "(or \"auto\", which then picks 1)")
    for key in LAST_LAUNCH_KEYS:
        v = bench.get(key, False)
        if not isinstance(v, bool):
            raise ValueError(f"bench.{key} must be true or false (true reads the last timed "
                             "launch: verify_last_launch checks its outputs, "
                             "readback_last_launch saves them to the .h5)")
        if v:
            out[key] = True
    return out


def _span_name(bench: dict) -> str:
    """``bench.span``: the buffer parameter each CTA writes its stamps into, by name. The plan
    check judges the parameter (plan_launch._span_param); KernelBox refuses what a span cannot
    go with, and this (with :func:`phased_last_launch`) says so first."""
    name = bench[SPAN_KEY]
    if not isinstance(name, str) or not name.isidentifier():
        raise ValueError(f"bench.span must name the buffer parameter each CTA writes its "
                         f"%globaltimer stamps into, as a string such as \"stamps\"; it is "
                         f"{name!r:.40}")
    if bench.get("launches", 1) not in (1, "auto"):
        raise ValueError("bench.span reads the stamps after each timed sample, and the launches "
                         "of one sample write over each other's records: give launches 1 (or "
                         "\"auto\", which then picks 1)")
    return name


def _pre_table(pre) -> dict:
    """``bench.pre``: a function name, or ``{function, grid?, block?, smem?}`` -> the table. The run
    resolves the function in the build and checks its parameters (serve/run/plan_layers.py:
    _apply_bench_pre); grid, block and smem default to the kernel's."""
    table = {"function": pre} if isinstance(pre, str) else pre
    if not isinstance(table, dict) or set(table) - set(_PRE_TABLE_KEYS) \
            or not isinstance(table.get("function"), str) or not table["function"].strip():
        raise ValueError(f"bench.pre must name the function run before each timed launch, as "
                         f"\"warm_entry\" or a table of {list(_PRE_TABLE_KEYS)} with function; "
                         f"it is {pre!r:.60}")
    out = {"function": table["function"]}
    for key, most in (("grid", 3), ("block", 3)):
        if key in table:
            v = table[key]
            dims = [v] if isinstance(v, int) and not isinstance(v, bool) else v
            if not isinstance(dims, list) or not 1 <= len(dims) <= most or any(
                    isinstance(d, bool) or not isinstance(d, int) or d < 1 for d in dims):
                raise ValueError(f"bench.pre.{key} must be an int or a list of 1 to 3 ints >= 1, "
                                 f"got {v!r:.40}")
            out[key] = list(dims) + [1] * (3 - len(dims))
    if "smem" in table:
        v = table["smem"]
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            raise ValueError(f"bench.pre.smem must be an int >= 0 bytes, got {v!r:.40}")
        out["smem"] = v
    return out


# ── the Timing tab's phased-timing choice (design section 10.1) ─────────

#: the request key a UI timed request carries: "plan", "off" or an object of custom settings
PHASED_TIMING_KEY = "phased_timing"
PHASED_TIMING_MODES = ("plan", "off")
# the bench keys the measured phase replaces when the choice makes a run phased: its settings say
# how long and how many launches; every other key phased timing cannot honour stays, so
# kerneltools refuses it in its own words, naming the choice that made the run phased
_PHASED_REPLACES = ("benchtime", "launches", "launch_window_us")


def check_phased_timing(value) -> Optional[str]:
    """Why ``value`` is no phased-timing choice, or None. An object's numbers are judged later,
    as ``bench.phased``, against the bounds of the server that runs it."""
    if value is None or value in PHASED_TIMING_MODES or isinstance(value, dict):
        return None
    return (f"'{PHASED_TIMING_KEY}' must be \"plan\" (the plan's phased table, else the "
            "KernelBox server's default phases), \"off\" (timed unphased) or an object of "
            f"phased settings (as bench.phased takes), got {value!r:.60}")


def _phased_words(value) -> str:
    if value is True:
        return "(the server's defaults)"
    return json.dumps(value, sort_keys=True, separators=(", ", ": "), default=str)[:200]


def _choice_words(value) -> str:
    return f'{PHASED_TIMING_KEY} "{value if isinstance(value, str) else "custom"}"'


def resolve_phased_timing(bench: dict, value, *, capable: bool = True,
                          why_not: Optional[str] = None, implied=(), plan_phased=None
                          ) -> Tuple[dict, Optional[str], bool]:
    """:func:`_resolve_choice`, then, for a run that the choice or the plan's phases made
    phased, the bench's last-launch keys (:func:`phased_last_launch`) left out and named in the
    note: the phases were chosen over Perf's settings, and KernelBox refuses the two together.
    A request whose own table names phased and a last-launch key asked for both, whatever the
    choice, so :func:`bench_wire` refuses it."""
    table, note, by_choice = _resolve_choice(bench, value, capable=capable, why_not=why_not,
                                             implied=implied, plan_phased=plan_phased)
    hits = phased_last_launch(table) if by_choice else []
    if not hits:
        return table, note, by_choice
    table = {k: v for k, v in table.items() if k not in hits}
    said = (f"{_choice_words('plan' if value is None else value)}: the run is phased, so the "
            f"bench's {' and '.join(hits)} did not apply ({LAST_LAUNCH_PHASED_WHY}); a run "
            f'with {PHASED_TIMING_KEY} "off" (the Perf press) does them')
    return table, (f"{note}; {said}" if note else said), by_choice


def _resolve_choice(bench: dict, value, *, capable: bool = True,
                    why_not: Optional[str] = None, implied=(), plan_phased=None
                    ) -> Tuple[dict, Optional[str], bool]:
    """The bench table that the Timing tab's choice ``value`` makes of ``bench``, the table a
    timed request resolves to (its own object, the plan's table for ``bench: true``, or
    DEFAULT_BENCH) -> ``(table, bench_note or None, phased by the choice)``. The table is still
    unwired: :func:`bench_wire` judges it next.

    - None (the key absent): use the plan's Power phases when present, independently of Perf's
      settings; otherwise use ``bench``.
    - "off": ``bench`` without ``phased``, so the default benchtime comes back as for any
      unphased table; a ``power`` "raw" that bench_wire implied for the phased table (named in
      ``implied``, the plan wire's ``bench_implied``) goes too, and one the plan wrote stays.
    - "plan": a table with its own ``phased`` stays as it is; otherwise ``phased: true`` (the
      defaults of the server that runs it) when the server can (``capable``), else the table
      as it is with a note saying why (``why_not``): the UI's default never becomes a refusal.
    - an object: the UI's custom settings, sent as ``phased``.

    When the choice makes the run phased, the keys the measured phase replaces (benchtime,
    launches, launch_window_us) leave the table and the note names them.

    ``plan_phased``: the phases of a plan whose bench holds Perf's settings beside them
    (:func:`split_bench`), given when ``bench`` is that plan's table. "plan" then runs those
    phases, and every Perf setting leaves the table, named in the note."""
    if value is None and plan_phased is None:
        return dict(bench), None, False
    if value is None:
        value = "plan"
    if why := check_phased_timing(value):
        raise ValueError(why)
    if value == "off":
        if _PHASED_KEY not in bench:
            return dict(bench), None, False
        out = {k: v for k, v in bench.items() if k != _PHASED_KEY}
        kept = ""
        if _POWER_KEY in implied and out.get(_POWER_KEY) == _POWER_RAW:
            del out[_POWER_KEY]
        elif _POWER_KEY in out:
            kept = f", and its power {json.dumps(out[_POWER_KEY])} stays"
        return out, (f'{_choice_words("off")}: the run is timed unphased, so the plan\'s phased '
                     f"table {_phased_words(bench[_PHASED_KEY])} was left out{kept}"), False
    if value == "plan":
        if _PHASED_KEY in bench:
            return dict(bench), None, False
        if not capable:
            cap = _bench_judge(_PHASED_KEY).CAPABILITY
            return dict(bench), (f'{_choice_words("plan")}: the KernelBox server has no phased '
                                 f"timing (it does not advertise {cap}"
                                 + (f"; {why_not}" if why_not else "")
                                 + "), so the run is timed unphased"), False
        asked = True if plan_phased is None else plan_phased
    else:
        asked = dict(value)
    own = value == "plan" and plan_phased is not None
    replaced = {k: bench[k] for k in (unphased_keys(bench) if own else _PHASED_REPLACES)
                if k in bench}
    out = {k: v for k, v in bench.items() if k not in replaced}
    out[_PHASED_KEY] = asked
    # a default bench_wire filled in is no choice the plan made, so the note names only the
    # others (every UI run named "benchtime 0.25")
    said = ", ".join(f"{k} {json.dumps(v)}" for k, v in replaced.items()
                     if not (k in DEFAULT_BENCH and v == DEFAULT_BENCH[k]))
    if own:
        return out, (f"{_choice_words(value)}: the run is phased with the plan's phases "
                     f"{_phased_words(asked)}"
                     + (f", and the plan's Perf settings {said} do not apply" if said else "")), True
    return out, (f"{_choice_words(value)}: the run is phased with "
                 + ("the KernelBox server's default phases" if asked is True
                    else f"phases {_phased_words(asked)}")
                 + (f", which replace the bench's {said}" if said else "")), True


def wire_phased_timing(bench: dict, value, *, capable: bool = True,
                       why_not: Optional[str] = None, spec: Optional[dict] = None,
                       implied=(), plan_phased=None) -> Tuple[dict, Optional[str]]:
    """:func:`resolve_phased_timing`, then :func:`bench_wire` -> ``(benchmark block,
    bench_note or None)``. Raises ValueError; a refusal of a run the choice made phased (an L2
    key, wall_time or a non-warm l2_start in the bench, design section 5.3) names the choice."""
    table, note, by_choice = resolve_phased_timing(bench, value, capable=capable,
                                                   why_not=why_not, implied=implied,
                                                   plan_phased=plan_phased)
    try:
        return bench_wire(table, spec=spec), note
    except ValueError as e:
        if not by_choice:
            raise
        raise ValueError(f"{e} ({_choice_words(value)} made this run phased: take those keys out "
                         f'of the bench, or set {PHASED_TIMING_KEY} "off")') from e

_NP_OF_ELEM = {"f32": np.float32, "f64": np.float64, "f16": np.float16, "bf16": np.float32, "i32": np.int32,
               "u32": np.uint32, "i64": np.int64, "u64": np.uint64, "i16": np.int16, "u16": np.uint16,
               "i8": np.int8, "u8": np.uint8}
_ELEM_OF_SPEC = {"float32": "f32", "float64": "f64", "float16": "f16", "bfloat16": "bf16", "int32": "i32",
                 "uint32": "u32", "int64": "i64", "uint64": "u64", "int16": "i16", "uint16": "u16",
                 "int8": "i8", "uint8": "u8", "bool": "u8"}
_QUANT_FILLS = ("e4m3_randn", "e4m3_randn_scales", "e4m3_uniform", "e2m1_randn", "e2m1_randn_scales",
                "e2m1_uniform", "q2_randn", "q2_randn_scales", "q2_uniform", "ue8m0", "e5m2", "nvfp4_randn",
                "nvfp4_randn_scales", "e4m3_f32_randn", "e4m3_f32_randn_scales", "u4_awq", "u4_awq_scales",
                "u4_awq_zeros")
_QUANT_FILL_ELEM = {"e4m3_f32_randn_scales": "f32", "u4_awq_scales": "bf16", "u4_awq_zeros": "bf16"}
_QUANT_FILL_KEYS = ("std", "lo", "hi", "cols", "block", "group", "pair", "signed", "frac")
_VALUE_FILLS = ("constant", "bits")
_FAST_FILLS = ("randn", "rand", "randbytes") + tuple(p for p in _QUANT_FILLS if not p.startswith("u4_awq"))
_WRAP_FILLS = ("seq", "linspace")
_FILL_TUNING_KEYS = ("fast", "wrap")


def _tuned(d: dict) -> bool:
    return d.get("fast") not in (None, False) or d.get("wrap") is not None
_U8_ONLY_FILLS = ("randbytes",) + tuple(p for p in _QUANT_FILLS if p not in _QUANT_FILL_ELEM)
_SEEDED_FILLS = ("randn", "randbytes") + _QUANT_FILLS
_FILLS = ("randn", "lis", "zero", "seq", "const", "linspace", "constant", "zeros", "ones", "rand",
          "randbytes", "bits", "perm", "randint", "offsets") + _QUANT_FILLS
_PERM_FILL_KEYS = ("pool", "group")
_RANDINT_FILL_KEYS = ("lo", "hi")
_OFFSETS_FILL_KEYS = ("total",)

FILLS_HELP = 'help {topic: "fills"} lists every fill and its keys'
FILL_DOCS = {"zero": "zeros", "zeros": "zeros (as zero)", "ones": "ones",
             "const": "every element = value (default 0)", "constant": "every element = value (as const)",
             "bits": "the 32-bit word value (an integer) repeated over the buffer's bytes, little-endian (a "
                     "u8 buffer of value 1 is 1, 0, 0, 0, ...)", "seq": "the index: 0, 1, 2, ...",
             "linspace": "floats i / (n - 1), evenly 0..1 (integers: the index)",
             "lis": "a short repeating pattern: floats 0.5..6.5 in steps of 0.5, integers the index + salt",
             "rand": "uniform floats in [0, 1); float buffers only, no range keys",
             "randn": "normal floats z * std + mean (default N(0, 1)); std and mean need a float buffer, and "
                      "plain randn on an integer buffer truncates. Same bytes as KernelBox's seed pattern "
                      "\"randn\" with the same fast, not run_cubin's distribution \"randn\" (torch): share "
                      "bytes by sha256 or data, not by seed",
             "randint": "uniform integers in [lo, hi], both ends included (lo and hi required)",
             "perm": "distinct random integers from [0, pool), group per draw",
             "offsets": "balanced segment offsets: n = parts + 1, offsets[parts] = total (integer buffers)",
             "randbytes": "full-range random bytes (u8 only)"}
_QUANT_FILL_DOC = ("random quantized codes and their scales, one storage element each (u8; f32 for "
                   "e4m3_f32_randn_scales, bf16 for u4_awq_scales and u4_awq_zeros); each format reads only "
                   "some of the layout keys and refuses the others")


def _fill_keys(name: str) -> list:
    from .seed_policy import SALT_STREAM_PATTERNS
    rp = _RECIPE_FILLS.get(name, name)
    keys = []
    if name in SALT_STREAM_PATTERNS or name in _QUANT_FILLS:
        keys += ["seed", "salt"]
    elif name == "lis":
        keys.append("salt")
    if rp in _VALUE_FILLS:
        keys.append("value")
    keys += list({"randn": _RANDN_FILL_KEYS, "randint": _RANDINT_FILL_KEYS, "perm": _PERM_FILL_KEYS,
                  "offsets": _OFFSETS_FILL_KEYS}.get(name, _QUANT_FILL_KEYS if name in _QUANT_FILLS else ()))
    keys += [k for k, fills in (("fast", _FAST_FILLS), ("wrap", _WRAP_FILLS)) if rp in fills]
    return keys


def fill_reference() -> list:
    rows = []
    for name in _FILLS:
        what = _QUANT_FILL_DOC if name in _QUANT_FILLS else FILL_DOCS.get(name)
        if what is None:
            raise KeyError(f"fill {name!r} has no FILL_DOCS line")
        rows.append({"fill": name, "keys": _fill_keys(name), "what": what})
    return rows


def _vector_count_notes(params: list, res: list) -> list:
    from .abi import parse_param_type
    out = []
    for pi, p in enumerate(params):
        lanes = p.get("lanes") or 1
        cnt = res[pi].get("count") if pi < len(res) else None
        if p.get("kind") != "buffer" or lanes <= 1 or not isinstance(cnt, int):
            continue
        info = parse_param_type(p.get("type") or "") or {}
        vec = info.get("base") or f"{lanes}-lane vector"
        line = (f"{p['name']} ({p.get('type')}): n counts {p.get('elem')} "
                f"elements, {lanes} per {vec}: n = {cnt} is ")
        line += (f"not a whole number of {vec} ({cnt / lanes:g}); a count of {vec} is n = {lanes} x that "
                 f"count" if cnt % lanes else f"{cnt // lanes} {vec}")
        out.append(line)
    return out


def _stray_fill_keys_text(stray, fill_name: str) -> str:
    keys = sorted(stray)
    owners = [f"{name} ({', '.join(k for k in own if k in stray)})" for name,
              own in (("randint", _RANDINT_FILL_KEYS), ("randn", _RANDN_FILL_KEYS), ("perm", _PERM_FILL_KEYS))
              if any(k in stray for k in own)]
    why = (f"{keys} only mean something on " + "".join(f"{o}, " for o in owners)
           + f"or a quantized fill ({list(_QUANT_FILLS)})")
    if fill_name == "rand":
        why += ("; 'rand' draws floats uniform in [0, 1) and takes no range: scale it in the kernel, or use "
                "randint for integers in [lo, hi]")
    return f"{why}; {FILLS_HELP}"


class PlanError(Exception):
    def __init__(self, stage: str, msg: str, code: Optional[str] = None):
        super().__init__(msg)
        self.stage, self.code = stage, code


HEADER_KEY = "HEADER"
HEADER_NAME_RE = re.compile(r"\A[a-z][a-z0-9_]{0,63}\Z")


def header_name(src: str):
    try:
        tree = ast.parse(src)
    except (SyntaxError, ValueError):
        return None
    found = [node.value for node in tree.body if isinstance(node, (ast.Assign, ast.AnnAssign))
             for t in (node.targets if isinstance(node, ast.Assign) else [node.target])
             if isinstance(t, ast.Name) and t.id == HEADER_KEY]
    if not found:
        return None
    if len(found) > 1:
        raise PlanError("contract",
                        f"the plan sets {HEADER_KEY} {len(found)} times — a plan uses ONE header module")
    v = found[0]
    if not isinstance(v, ast.Constant) or not isinstance(v.value, str):
        raise PlanError("contract",
                        f'{HEADER_KEY} must be a plain string, as in {HEADER_KEY} = "dsv4_common"')
    name = v.value
    if not HEADER_NAME_RE.match(name):
        raise PlanError("contract", f"{HEADER_KEY} = {name!r} is not a header name — use a lower-case letter "
                                    f"first, then lower-case letters, digits or '_' (64 characters at most)")
    return name


def check_header(name: str, dirs, expected_sha256: Optional[str] = None,
                 digest: Optional[dict] = None) -> Tuple[str, bytes]:
    """The header ``name`` names, found and checked but not run -> ``(path, bytes)``: the first
    ``<dir>/<name>.py`` in ``dirs``, a plain file whose sha256 is ``expected_sha256`` when a
    grant names one. ``digest`` gains its ``sha256``. Raises PlanError."""
    dirs = [str(d) for d in (dirs or []) if d]
    if not dirs:
        raise PlanError("contract", f"the plan declares {HEADER_KEY} = {name!r}, but this evaluation has no "
                                    f"header search path — evaluate the plan through the serve")
    if name in sys.modules:
        raise PlanError("contract", f"{HEADER_KEY} = {name!r} is the name of a module this evaluator already "
                                    f"loaded — running the header would replace it; rename the header")
    tried = []
    for d in dirs:
        path = os.path.join(d, name + ".py")
        tried.append(path)
        if not os.path.lexists(path):
            continue
        if os.path.islink(path) or not os.path.isfile(path):
            raise PlanError("contract",
                            f"the header {path} is a symlink or not a plain file — refusing to run it")
        try:
            with open(path, "rb") as f:
                data = f.read()
        except OSError as e:
            raise PlanError("contract", f"the header {path} cannot be read: {e}")
        data_sha = hashlib.sha256(data).hexdigest()
        if expected_sha256 is not None and data_sha != expected_sha256:
            raise PlanError("trust", f"the header {name}.py ({path}) is not the file that was authorized — "
                                     f"its content changed after the grant; re-run (and re-grant) the plan")
        if digest is not None:
            digest["sha256"] = data_sha
        return path, data
    raise PlanError("contract",
                    f"the plan declares {HEADER_KEY} = {name!r} but no {name}.py exists — searched "
                    + ", ".join(tried) + " (save the header in the Plan tab, or POST /api/plan_header)")


def run_header(name: str, path: str, data: bytes) -> str:
    """Run a header :func:`check_header` passed, as the module ``name`` -> its path."""
    mod = importlib.util.module_from_spec(importlib.util.spec_from_file_location(name, path))
    sys.modules[name] = mod
    try:
        exec(compile(data, path, "exec"), mod.__dict__)
    except BaseException as e:
        sys.modules.pop(name, None)
        raise PlanError("import", f"the header {name}.py ({path}) failed: {type(e).__name__}: {e}")
    return path


def load_header(name: str, dirs, expected_sha256: Optional[str] = None, digest: Optional[dict] = None,
                before_run=None) -> str:
    """:func:`check_header`, then ``before_run()`` when given, then :func:`run_header`."""
    path, data = check_header(name, dirs, expected_sha256, digest)
    if before_run is not None:
        before_run()
    return run_header(name, path, data)


def _to_numpy(v, what: str) -> np.ndarray:
    if (torch := sys.modules.get("torch")) is not None and isinstance(v, torch.Tensor):
        if v.is_cuda:
            raise PlanError("contract", f"{what} is a CUDA tensor — the plan runs on the serve host (no GPU "
                                        f"here); build CPU tensors")
        t = v.detach().contiguous().cpu()
        if t.dtype == torch.bfloat16:
            t = t.to(torch.float32)
        return np.ascontiguousarray(t.numpy())
    arr = np.asarray(v)
    if isinstance(v, (list, tuple)) and arr.dtype.kind == "f":
        literals = np.asarray(v, dtype=object)
        if all(isinstance(x, (int, np.integer)) for x in literals.flat):
            if any(not 0 <= int(x) < (1 << 64) for x in literals.flat):
                raise PlanError("contract", f"{what}: integer literals cannot "
                                "share a lossless 64-bit storage type")
            arr = literals.astype(np.uint64)
    if arr.dtype == object:
        raise PlanError("contract", f"{what} is not tensor-like")
    if arr.dtype == np.bool_:
        arr = arr.astype(np.uint8)
    return np.ascontiguousarray(arr)


def _dims3(v, what: str, allow_symbol: bool = False):
    from . import gridsym
    if v is None:
        return None
    if isinstance(v, (bool, np.bool_)):
        raise PlanError("contract", f"{what} must be an int or 1-3 ints")
    if isinstance(v, (int, np.integer)):
        if v < 1:
            raise PlanError("contract", f"{what} must be a positive int (got {v!r})")
        return [int(v), 1, 1]
    if isinstance(v, (str, list, tuple)):
        try:
            mult, rest = gridsym.split(v)
        except gridsym.GridSymbolError as e:
            raise PlanError("contract", f"{what}: {e}")
        if mult is not None:
            if not allow_symbol:
                raise PlanError("contract",
                                f"{what} must be literal — only 'grid' may name {gridsym.SYMBOL!r}")
            return [gridsym.wire(mult), int(rest[0]), int(rest[1])]
    if isinstance(v, str):
        return v
    if not isinstance(v, (list, tuple)) or any(isinstance(x, (bool, np.bool_)) or not isinstance(
            x, (int, np.integer)) for x in v):
        # a list of expressions is refused on purpose (a list holds ints), so it names the form that works
        hint = (" To compute it from dims, write one string such as \"(ceil_div(n, 256), 1, 1)\" instead of "
                "a list" if isinstance(v, (list, tuple)) and any(isinstance(x, str) for x in v) else "")
        raise PlanError("contract", f"{what} must be an int or 1-3 ints.{hint}")
    t = [int(x) for x in v]
    if not 1 <= len(t) <= 3 or any(x < 1 for x in t):
        raise PlanError("contract", f"{what} must be an int or 1-3 ints (got {v!r})")
    return t + [1] * (3 - len(t))


def _prod(dims) -> int:
    return math.prod(int(x) for x in dims)


def _spec_shape(v, what: str):
    if v is None:
        return None
    if isinstance(v, bool):
        raise PlanError("contract", f"{what}: 'shape' must be a list of positive ints (got {v!r})")
    if isinstance(v, (int, np.integer)):
        parts = [int(v)]
    elif isinstance(v, str):
        parts = [x.strip() for x in v.split(",") if x.strip()]
    else:
        try:
            parts = list(v)
        except TypeError:
            raise PlanError("contract", f"{what}: 'shape' must be a list of positive ints (got {v!r})")
    t = []
    for x in parts:
        if isinstance(x, str):
            try:
                x = int(x.strip())
            except (TypeError, ValueError):
                raise PlanError("contract", f"{what}: 'shape' must be a list of positive ints (got {v!r})")
        elif isinstance(x, bool) or not isinstance(x, (int, np.integer)):
            raise PlanError("contract", f"{what}: 'shape' must be a list of positive ints (got {v!r})")
        t.append(int(x))
    if not t or any(x < 1 for x in t):
        raise PlanError("contract", f"{what}: 'shape' must be a list of positive ints (got {v!r})")
    if len(t) > 4:
        raise PlanError("contract", f"{what}: 'shape' has {len(t)} dimensions; 1 to 4 are supported")
    return t


def _nd(shape):
    return list(shape) if shape and len(shape) >= 2 else None


def _parse_spec(s: str, what: str, dims_res: dict = None):
    parts = [p.strip() for p in str(s).split(";") if p.strip()]
    if not parts:
        raise PlanError("contract", f"{what}: empty spec string")
    elem = _ELEM_OF_SPEC.get(parts[0])
    if elem is None:
        raise PlanError("contract", f"{what}: unknown dtype {parts[0]!r} in "
                        f"spec {s!r} (one of {sorted(_ELEM_OF_SPEC)})")
    n = shape = None
    for p in parts[1:]:
        if p.startswith("n="):
            raw = p[2:].strip()
            try:
                n = int(raw)
            except ValueError:
                n = _count_of(raw, f"{what}: spec {s!r}", dims_res or {})
        elif p.startswith("shape="):
            shape = _spec_shape(p[len("shape="):], f"{what}: spec {s!r}")
    if shape is not None:
        prod = _prod(shape)
        if n is None:
            n = prod
        elif n != prod:
            raise PlanError("contract", f"{what}: spec {s!r} says n={n} but shape {shape} holds {prod} "
                                        f"elements — make them agree")
    if n is None or n < 1:
        raise PlanError("contract", f"{what}: spec {s!r} needs 'n=<count>' or 'shape=<dims>'")
    return elem, n, _nd(shape)


_RECIPE_FILLS = {"zero": "zero", "zeros": "zero", "lis": "lis", "linspace": "linspace", "seq": "seq",
                 "const": "constant", "constant": "constant", "randn": "randn", "randbytes": "randbytes",
                 "bits": "bits"}
_RECIPE_FILLS.update({p: p for p in _QUANT_FILLS})


def _seed_patterns_mod(what: str):
    try:
        seed_patterns = _own_import("kerneltools.seed_patterns")
    except ModuleNotFoundError as e:
        if not _kerneltools_missing(e, "kerneltools.seed_patterns"):
            raise
        raise PlanError("contract",
                        f"{what}: this fill (a quantized, tuned, mix or bf16 fill) needs kerneltools.seed_patterns "
                        f"(the worker's own generator) on {_KERNELTOOLS_PATHS} — {e}")
    return seed_patterns


def _quant_fill_params(d: dict) -> dict:
    return {k: d[k] for k in _QUANT_FILL_KEYS if k in d}


_RANDN_FILL_KEYS = ("std", "mean")


def _randn_params(d: dict) -> Optional[dict]:
    return {k: d[k] for k in _RANDN_FILL_KEYS if d.get(k) is not None} or None


def _fill_tuning(d: dict, rp: Optional[str], what: str) -> dict:
    out = {}
    for k, allowed in (("fast", _FAST_FILLS), ("wrap", _WRAP_FILLS)):
        if d.get(k) is None:
            continue
        if rp not in allowed:
            raise PlanError("contract", f"{what}: {k!r} has no meaning for fill {str(d.get('fill'))!r} "
                                        f"(fills that take it: {list(allowed)}); {FILLS_HELP}")
        out[k] = d[k]
    if not out:
        return out
    sp = _seed_patterns_mod(what)
    try:
        if "fast" in out:
            sp.check_fast(rp, out["fast"], what)
        if "wrap" in out:
            sp.wrap_period(rp, out["wrap"], what)
    except ValueError as e:
        raise PlanError("contract", f"{e}; {FILLS_HELP}")
    return out


def _storage_bytes(arr: np.ndarray, elem: str) -> bytes:
    if elem == "bf16":
        # the worker's own rounding (nearest even, NaN -> 0x7FC0), so a bf16 fill's digest is the
        # digest of the bytes the worker writes
        sp = _seed_patterns_mod("a bf16 buffer")
        return sp.bf16_bits_from_f32(np.asarray(arr, np.float32)).tobytes()
    return np.ascontiguousarray(arr).tobytes()


def _recipe_array(pat: str, elem: str, n: int, what: str, copy: bool = False, **kw) -> np.ndarray:
    sp = _seed_patterns_mod(what)
    try:
        raw = sp.pattern_bytes(pat, elem, n, label=what, **kw)
    except ValueError as e:
        raise PlanError("contract", f"{e}; {FILLS_HELP}")
    return _array_of_storage(raw, elem, pat, what, copy)


def _array_of_storage(raw: bytes, elem: str, pat: str, what: str, copy: bool = False) -> np.ndarray:
    if elem != "bf16":
        a = np.frombuffer(raw, dtype=_NP_OF_ELEM[elem])
        return a.copy() if copy else a
    bits = np.frombuffer(raw, dtype="<u2")
    nan = (bits & np.uint16(0x7FFF)) > np.uint16(0x7F80)
    if nan.any() and not np.all(bits[nan] == np.uint16(0x7FC0)):
        raise PlanError("contract",
                        f"{what}: fill {pat!r} on a bf16 buffer cannot carry a NaN payload other than 0x7FC0 "
                        f"— the host holds bf16 widened as f32 and narrows it back with the hardware's "
                        f"canonicalizing rule, so the two sides would disagree. Use 0x7FC0 for a quiet NaN, "
                        f"or declare the buffer u16/u8 for an exact pattern.")
    return (bits.astype(np.uint32) << np.uint32(16)).view(np.float32).copy()


def _all_zero_recipe(recipe: dict) -> bool:
    if recipe.get("pattern") == "zero":
        return True
    if recipe.get("pattern") != "constant":
        return False
    v = recipe.get("value", 0)
    return not v and not (isinstance(v, float) and math.copysign(1.0, v) < 0)


def _fill_count(d: dict, what: str):
    n = d.get("n")
    shape = _spec_shape(d.get("shape"), what)
    if shape is not None:
        prod = _prod(shape)
        if n is None:
            n = prod
        elif isinstance(n, bool) or not isinstance(n, int) or n != prod:
            raise PlanError("contract", f"{what}: 'n' is {n!r} but 'shape' {shape} holds {prod} elements — "
                                        f"make them agree")
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise PlanError("contract", f"{what}: fill needs 'n' (a positive int) or 'shape'")
    return n, _nd(shape)


def _legacy_fill_chunks(d: dict, elem: str, n: int, salt: int,
                        chunk_elems: int, deadline=None, what: str = "fill"):
    pat = str(d.get("fill", "zero"))
    dt = _NP_OF_ELEM[elem]
    is_float = elem in ("f32", "f64", "f16", "bf16")
    rng = None
    if pat in ("randn", "randbytes", "rand"):
        rng = np.random.default_rng((int(d.get("seed", 1)) & 0xFFFFFFFF) * 1000003 + salt)
    for lo in range(0, n, chunk_elems):
        _past(deadline, what)
        c = min(chunk_elems, n - lo)
        if pat == "randbytes":
            yield rng.integers(0, 256, size=c).astype(np.uint8)
            continue
        vals = _legacy_values(pat, d, elem, lo, c, n, salt, rng)
        yield (np.asarray(vals) if is_float else np.asarray(vals, np.int64)).astype(dt)


def _legacy_values(pat: str, d: dict, elem: str, lo: int, c: int, n: int, salt: int, rng):
    is_float = elem in ("f32", "f64", "f16", "bf16")
    ftype = np.float32 if elem in ("f16", "bf16") else np.float64
    i = np.arange(lo, lo + c, dtype=np.int64) if pat in ("lis", "seq", "linspace") else None
    if pat in ("zero", "zeros"):
        return np.zeros(c)
    if pat == "ones":
        return np.ones(c)
    if pat == "lis":
        return ((i + salt * 5) % 13).astype(ftype) * ftype(0.5) + ftype(0.5) if is_float else i + salt
    if pat in ("seq", "linspace") and not is_float:
        return i
    if pat == "seq":
        return i.astype(ftype)
    if pat == "linspace":
        return i.astype(ftype) * ftype(1.0 / (n - 1) if n > 1 else 0.0)
    if pat in ("const", "constant"):
        v = d.get("value", 0)
        return np.full(c, float(v) if is_float else int(v), dtype=ftype if is_float else np.int64)
    if pat == "randn":
        vals = rng.standard_normal(c)
        return vals.astype(np.int64) if not is_float else vals.astype(np.float32) if elem == "bf16" else vals
    if pat == "rand":
        return rng.random(c)
    raise PlanError("contract", f"no legacy array for fill {pat!r}")


def _fill_array(d: dict, elem: str, what: str, pi: int) -> np.ndarray:
    _past(None, what)
    pat = str(d.get("fill", "zero"))
    salt = fill_salt(pat, d, pi)
    n = d.get("n")
    if isinstance(n, np.integer):
        n = int(n)
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise PlanError("contract", f"{what}: fill needs 'n' (a positive int)")
    is_float = elem in ("f32", "f64", "f16", "bf16")
    if pat in _QUANT_FILLS:
        want = _QUANT_FILL_ELEM.get(pat, "u8")
        if elem != want:
            raise PlanError("contract", f"{what}: fill {pat!r} is {want} only (this buffer is {elem}) — a "
                                        f"quantized format has one storage element")
        return _recipe_array(pat, want, n, what, seed=int(d.get("seed", 1)), salt=salt,
                             params=_quant_fill_params(d), fast=d.get("fast"))
    if pat in ("perm", "randint", "offsets"):
        keys = {"perm": _PERM_FILL_KEYS, "randint": _RANDINT_FILL_KEYS, "offsets": _OFFSETS_FILL_KEYS}[pat]
        return _recipe_array(pat, elem, n, what, seed=int(d.get("seed", 1)), salt=salt,
                             params={k: d[k] for k in keys if d.get(k) is not None})
    if _tuned(d) or (pat == "randn" and _randn_params(d)):
        return _recipe_array(_RECIPE_FILLS.get(pat, pat), elem, n, what, seed=int(d.get("seed", 1)),
                             salt=salt, value=d.get("value", 0), fast=d.get("fast"), wrap=d.get("wrap"),
                             params=_randn_params(d) if pat == "randn" else None)
    if pat == "bits":
        return _recipe_array("bits", elem, n, what, copy=True, value=d.get("value", 0))
    if pat == "rand" and not is_float:
        raise PlanError("contract", f"{what}: fill 'rand' is float only (this buffer is {elem}) — a "
                                    f"uniform [0, 1) stream has no integer meaning; for bounded random "
                                    f"integers use 'randint' (or 'perm' for distinct ones)")
    if pat == "randbytes" and elem != "u8":
        raise PlanError("contract", f"{what}: fill 'randbytes' is u8 only (this buffer is {elem}) — a "
                                    f"full-range byte pattern has no meaning in a wider element; use 'randn' "
                                    f"for a numeric fill")
    if pat not in _RECIPE_FILLS and pat not in ("ones", "rand"):
        raise PlanError("contract", f"{what}: unknown fill {pat!r} (one of {list(_FILLS)}); {FILLS_HELP}")
    return next(_legacy_fill_chunks(d, elem, n, salt, n))


# keeps the widest transient (randn's f64 stream) near 32 MB, and a GiB fill to a few hundred chunks
_SHA_CHUNK_ELEMS = 1 << 22


class FillHashTimeout(Exception):
    pass


#: the deadline (time.monotonic) of the evaluation running in this context, or None: a ktime check's in-process TOML
#: evaluation (serve/plan_subproc._evaluate_declarative), which must end inside the check's own time
_EVAL_DEADLINE = contextvars.ContextVar("plan_eval_deadline", default=None)


@contextlib.contextmanager
def evaluation_deadline(deadline: Optional[float]):
    """Evaluate under ``deadline`` (time.monotonic, None for none): the evaluation raises FillHashTimeout at the
    next check past it, which comes before each fill is made and at each chunk of a fill digest, before the chunk
    is made or after it is hashed (:func:`_past`)."""
    token = _EVAL_DEADLINE.set(deadline)
    try:
        yield
    finally:
        _EVAL_DEADLINE.reset(token)


class EvaluationGaveWay(Exception):
    """The evaluation stopped at a checkpoint to give way to another op (:func:`evaluation_gives_way`)."""


#: what the evaluation running in this context asks at each checkpoint, or None: a ktime check's probe for an op that
#: waits for the plan's evaluation lock (serve/plan_files._evaluate_declarative_kept)
_EVAL_GIVE_WAY = contextvars.ContextVar("plan_eval_give_way", default=None)


@contextlib.contextmanager
def evaluation_gives_way(asked):
    """Evaluate so that each checkpoint (:func:`_past`) calls ``asked()``, and a True stops the evaluation there with
    EvaluationGaveWay."""
    token = _EVAL_GIVE_WAY.set(asked)
    try:
        yield
    finally:
        _EVAL_GIVE_WAY.reset(token)


def _past(deadline, what: str) -> None:
    """Raise FillHashTimeout once ``deadline`` has passed, or, when it is None, the evaluation's own
    (:func:`evaluation_deadline`), and EvaluationGaveWay when the evaluation is asked to give way
    (:func:`evaluation_gives_way`)."""
    if deadline is None:
        deadline = _EVAL_DEADLINE.get()
    if deadline is not None and time.monotonic() > deadline:
        raise FillHashTimeout(f"{what}: the fill digest ran past its deadline")
    asked = _EVAL_GIVE_WAY.get()
    if asked is not None and asked():
        raise EvaluationGaveWay(f"{what}: another op waits for the plan's evaluation lock")


def _carried_digest(val: dict, what: str) -> str:
    try:
        if "digest" in val and "sha256" in val:
            d = _dg.recipe_digest({"digest": val["digest"]})
            s = _dg.recipe_digest({"sha256": val["sha256"]})
            if d != s:
                raise ValueError(f"'digest' {d[:23]}… and 'sha256' {s[:23]}… disagree")
            return d
        return _dg.recipe_digest({k: val[k] for k in ("digest", "sha256") if k in val})
    except ValueError as e:
        raise PlanError("contract", f"{what}: the carried fill digest is not usable: {e}") from None


def _carried_alg(carried: str, what: str) -> str:
    alg = _dg.parse(carried)[0]
    if alg not in _dg.available():
        raise PlanError("contract", f"{what}: the fill carries a {alg} digest this host cannot check "
                                    f"({_dg.unavailable_words(alg)}); it is not used unchecked")
    return alg


def _check_carried(carried: str, got: str, what: str) -> None:
    if got != carried:
        raise PlanError("contract",
                        f"{what}: the fill carries digest {carried[:23]}…, and its recipe draws {got[:23]}… "
                        f"here: the plan was converted from an evaluation under other fill rules or another "
                        f"generator; drop the digest to re-evaluate, or restore the recipe")


def fill_digest_alg() -> str:
    """BLAKE3 where this host has it, else sha256: the algorithm a recipe fill is hashed with."""
    return _dg.preferred() or "sha256"


def row_fill_digest(row: dict, salt=None, deadline=None, alg: Optional[str] = None) -> str:
    f = dict(row.get("fill") or {})
    pattern = f.pop("pattern", None)
    if pattern not in _RECIPE_FILLS:
        raise PlanError("contract", f"{row.get('name')}: not a recipe fill ({pattern!r})")
    if alg is None:
        try:
            had = _dg.row_digest(row)
        except ValueError:
            had = None
        alg = _dg.parse(had)[0] if had else fill_digest_alg()
    f.pop("sha256", None)
    f.pop("digest", None)
    d = {"fill": pattern, "n": int(row["count"]), **f}
    if salt is not None:
        d["salt"] = int(salt)
    return _fill_digest(d, row["elem"], str(row.get("name") or "fill"),
                        int(row["param"]), deadline=deadline, alg=alg)


def row_fill_sha256(row: dict, salt=None, deadline=None) -> str:
    return _dg.parse(row_fill_digest(row, salt=salt, deadline=deadline, alg="sha256"))[1]


# Fill digests already computed here, keyed by all that decides the bytes: seven plans sharing one
# 512 MiB randn input hashed it seven times, ~4.4 s each.  Small fills are recomputed, never kept.
_FILL_SHA_MEMO: "collections.OrderedDict[str, str]" = collections.OrderedDict()
_FILL_SHA_MEMO_MAX = 64
_FILL_SHA_LOCK = threading.Lock()
_FILL_SHA_MEMO_MIN_BYTES = 16 << 20


def _fill_digest(d: dict, elem: str, what: str, pi: int, deadline=None, alg: Optional[str] = None) -> str:
    alg = alg or fill_digest_alg()
    try:
        big = int(d["n"]) * int(np.dtype(_NP_OF_ELEM[elem]).itemsize) >= _FILL_SHA_MEMO_MIN_BYTES
        key = (json.dumps([d, elem, fill_salt(str(d.get("fill", "zero")), d, pi), FILL_RULES, alg],
                          sort_keys=True) if big else None)
    except Exception:
        key = None
    if key is not None:
        with _FILL_SHA_LOCK:
            if (hit := _FILL_SHA_MEMO.get(key)) is not None:
                _FILL_SHA_MEMO.move_to_end(key)
                return hit
    got = _fill_digest_compute(d, elem, what, pi, deadline=deadline, alg=alg)
    if key is not None:
        with _FILL_SHA_LOCK:
            _FILL_SHA_MEMO[key] = got
            while len(_FILL_SHA_MEMO) > _FILL_SHA_MEMO_MAX:
                _FILL_SHA_MEMO.popitem(last=False)
    return got


def _fill_sha256(d: dict, elem: str, what: str, pi: int, deadline=None) -> str:
    return _dg.parse(_fill_digest(d, elem, what, pi, deadline=deadline, alg="sha256"))[1]


def _fill_digest_compute(d: dict, elem: str, what: str, pi: int, deadline=None, alg: str = "sha256") -> str:
    try:
        h = _dg.hasher(alg)
    except ValueError as e:
        raise PlanError("contract", f"{what}: {e}")
    pat = str(d.get("fill", "zero"))
    salt = fill_salt(pat, d, pi)
    n = int(d["n"])
    if pat in _QUANT_FILLS or _tuned(d) or (pat == "randn" and _randn_params(d)):
        quant = pat in _QUANT_FILLS
        sp = _seed_patterns_mod(what)
        return _digest_stream(h, lambda: sp.iter_pattern_bytes(
            pat if quant else _RECIPE_FILLS.get(pat, pat),
            _QUANT_FILL_ELEM.get(pat, "u8") if quant else elem, n, seed=int(d.get("seed", 1)), salt=salt,
            value=d.get("value", 0),
            params=_quant_fill_params(d) if quant else _randn_params(d) if pat == "randn" else None,
            fast=d.get("fast"), wrap=None if quant else d.get("wrap"), label=what), deadline, what)
    if pat == "bits":
        if elem == "bf16":     # refuses a NaN payload the bf16 round trip would rewrite
            _recipe_array("bits", elem, min(n, 1 << 20), what, copy=True, value=d.get("value", 0))
        sp = _seed_patterns_mod(what)
        return _digest_stream(h, lambda: sp.iter_pattern_bytes("bits", elem, n, value=d.get("value", 0),
                                                               label=what), deadline, what)
    if pat not in _RECIPE_FILLS:
        raise PlanError("contract", f"{what}: no storage sha for fill {pat!r}")
    rp = _RECIPE_FILLS[pat]
    sp = _uniform_stream_mod(rp, elem, n, what)
    if sp is not None:
        return _digest_stream(h, lambda: sp.iter_pattern_bytes(rp, elem, n, value=d.get("value", 0),
                                                               label=what), deadline, what)
    for arr in _legacy_fill_chunks(d, elem, n, salt, _SHA_CHUNK_ELEMS, deadline=deadline, what=what):
        h.update(_storage_bytes(arr, elem))
    return h.digest()


def _uniform_stream_mod(rp: str, elem: str, n: int, what: str):
    """kerneltools.seed_patterns when it streams this zero or constant fill as one element repeated
    (``UNIFORM_PATTERNS``, the worker's own generator), so its digest costs the hash alone: the
    legacy chunks built an int64 or f64 array per 4 Mi elements and narrowed it, 109 s for a 2 GiB
    u8 constant on the host under load. None keeps those chunks: another fill, a host without
    kerneltools or with one older than that stream, or a fill past the stream's cap (the worker's
    buffer cap), which plan evaluation never refused."""
    if rp not in ("zero", "constant"):
        return None
    try:
        sp = _seed_patterns_mod(what)
    except PlanError:
        return None
    if rp not in getattr(sp, "UNIFORM_PATTERNS", ()) \
            or n * sp.ELEM_BYTES[elem] > sp.MAX_EXPAND_BYTES:
        return None
    return sp


def _digest_stream(h, chunks, deadline, what: str) -> str:
    try:
        for chunk in chunks():
            h.update(chunk)
            _past(deadline, what)
    except ValueError as e:
        raise PlanError("contract", f"{e}; {FILLS_HELP}")
    return h.digest()


def _load_module(path: str, src: Optional[str] = None):
    spec = importlib.util.spec_from_file_location(
        "_kscope_plan_" + hashlib.sha1(path.encode()).hexdigest()[:10], path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, os.path.dirname(os.path.abspath(path)))
    _PLAN_PATHS.append(os.path.dirname(os.path.abspath(path)))
    if src is None:
        spec.loader.exec_module(mod)
    else:
        exec(compile(src, path, "exec"), mod.__dict__)
    return mod


PLAN_KEYS = frozenset({"args", "outputs", "expected", "inputs", "params", "extra_params", "n", "grid",
                       "block", "smem", "shmem", "dims", "gpu", "gpu_type", "allowed_arches", "atol", "rtol", "tol", "bench",
                       "benchmark", "trace", "readback", "saved", "capture", "save_h5", "ktime_compare",
                       "timeout",
                       "packs", "places", "probes", "buffers", "cooperative", "kernel", "kernel_source",
                       "triton_kernel", "h5_suite", "suite", "kernel_mode", "scratch_ptr", "name",
                       "description", "notes", "seed", "iters", "warmup", "reference", "check", "compare",
                       "param_bytes", "cluster", "gpu_count", "multi_gpu", "h5_every_gpu", "exec", "shapes", "default_shape", "task", "sweep",
                       "ref", "ref_launch", "preferred_cluster", "cluster_policy",
                       "portable_cluster_size", "l2_window", "l2_persist_bytes", "smem_carveout",
                       # docs/SLOW_PLANS.md: read by plan_slow.allowed
                       "allow_slow",
                       # docs/PLAN_DEFINES.md: read by plan_defines.read_plan_defines
                       "defines", "sass_defines"})
#: the key of a kernel's merged plan state (:func:`stacked_plan`) that lists the ``[sass_defines]`` names only a
#: ``#plan`` block above the kernel's own gave it: such a name gives ``#NAME`` rows their value and never makes a
#: shape or ``[sweep]`` key a SASS point (plan_task.sass_point_key, docs/PLAN_DEFINES.md §3). The serve's own
#: mark, never a key a person writes: load_toml_state refuses it.
INHERITED_SASS_KEY = "_sass_defines_inherited"

_BUFFER_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}")
_MAX_HIDDEN_BUFFERS = 15


def _arg_dtype(p: dict, val: dict, what: str, notes: list) -> dict:
    dt = val.get("dtype")
    elem = _ELEM_OF_SPEC.get(dt) if isinstance(dt, str) else None
    if elem is None and isinstance(dt, str) and dt in _NP_OF_ELEM:
        elem = dt
    if elem is None:
        raise PlanError("contract", f"{what}: unknown dtype {dt!r} (one of {sorted(_ELEM_OF_SPEC)}); help "
                                    f"{{topic: \"fills\"}} lists what a fill table takes")
    if "pack" in val:
        raise PlanError("contract", f"{what}: a pack member takes no dtype (its bytes are the pack group's); "
                                    f"help {{topic: \"fills\"}} lists what a fill table takes")
    p.setdefault("sig_elem", p["elem"])
    if elem != p["elem"]:
        notes.append(f"{what}: dtype {dt} binds this {p.get('type') or p['elem']} buffer as {elem} elements "
                     f"(the signature's type is {p['elem']})")
        from .abi import ELEM_BYTES as eb
        pbytes = (p.get("lanes") or 1) * eb.get(p["elem"], 8)
        p["lanes"] = (pbytes // eb[elem] if elem in eb
                      and pbytes % eb[elem] == 0 and pbytes >= eb[elem] else 1)
        p["elem"] = elem
    p["elem_override"] = True
    return {k: v for k, v in val.items() if k != "dtype"}


def _hidden_binding(val, what: str):
    if isinstance(val, str):
        elem = _ELEM_OF_SPEC.get(val.split(";", 1)[0].strip())
        if elem is None:
            raise PlanError("contract", f"{what}: unknown dtype in spec "
                            f"{val!r} (one of {sorted(_ELEM_OF_SPEC)})")
        return elem, val
    if not isinstance(val, dict):
        raise PlanError("contract",
                        f"{what}: a [buffers] entry is a spec string (\"uint8;n=4096\") or a table with "
                        f"'dtype' and a fill, an h5 binding or 'n' — a bare list has no element type")
    dt = val.get("dtype")
    if not isinstance(dt, str):
        raise PlanError("contract", f"{what}: needs 'dtype' (one of {sorted(_ELEM_OF_SPEC)}) — no parameter "
                                    f"type states it")
    elem = _ELEM_OF_SPEC.get(dt) or (dt if dt in _NP_OF_ELEM else None)
    if elem is None:
        raise PlanError("contract", f"{what}: unknown dtype {dt!r} (one of {sorted(_ELEM_OF_SPEC)})")
    bind = {k: v for k, v in val.items() if k != "dtype"}
    if not any(k in bind for k in ("fill", "h5", "pack")):
        if any(k in bind for k in ("seed", "salt", "value")):
            raise PlanError("contract", f"{what}: 'seed'/'salt'/'value' only mean something with 'fill'")
        if not any(k in bind for k in ("n", "count", "shape")):
            raise PlanError("contract", f"{what}: needs its content: a fill "
                            "table, an h5 binding, or 'n' (zeroed)")
        bind = dict(bind, fill="zero")
    return elem, bind


def _tolerance(v, label: str) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise PlanError("contract", f"{label} must be a number")
    if not math.isfinite(f) or f < 0:
        raise PlanError("contract", f"{label} must be a finite number >= 0")
    return f


def _tol(state, key):
    # the top-level atol/rtol take a bool as 0 or 1; a per-output tolerance refuses it
    return DEFAULT_TOL if state.get(key) is None else _tolerance(state[key], f"'{key}'")


def _tol_num(d: dict, key: str, what: str) -> float:
    if isinstance(d[key], bool):
        raise PlanError("contract", f"{what}.{key} must be a number")
    return _tolerance(d[key], f"{what}.{key}")


# kernelbox's placement vocabulary, restated because a python plan runs locked down (a test pins the
# copy).  "both" is not accepted: the worker echoes it back as "stripe", so a plan would never match.
PLACES = ("side0", "side1", "any", "stripe")

# The SM -> die-side map: measured on the GPU that runs the kernel, so it resolves like an h5 binding,
# a marker here and bytes at run time.  Not a recipe fill: neither side can regenerate it.
SM_SIDE_FILL = "sm_side"
# The supplemental-SM map (1 for a supplemental SM by %smid, 0 for a guaranteed one), read from the
# locality registers on the same GPU: the same marker, the same 256 bytes and the same per-chip cache.
SM_SUPPLEMENTAL_FILL = "sm_supplemental"
SM_MAP_FILLS = (SM_SIDE_FILL, SM_SUPPLEMENTAL_FILL)

# Fixed 256 bytes, never num_sms: 256 is the format's ceiling (0xFF tail marks "no such SM"), a
# request may override the plan's GPU, and the host's num_sms is the catalog's (B300 said 160, is 148).
SM_SIDE_BYTES = 256

from .page_side import FILLS as PAGE_SIDE_FILLS  # noqa: E402


def _places_map(v, by_name, params):
    if v is None:
        return {}
    if not isinstance(v, dict):
        raise PlanError("contract", f"'places' must be a dict of buffer name -> one of {list(PLACES)}")
    out = {}
    for nm, val in v.items():
        what = f"places[{nm!r}]"
        if nm not in by_name or params[by_name[nm]]["kind"] != "buffer":
            bufs = [p["name"] for p in params if p["kind"] == "buffer"]
            raise PlanError("contract", f"{what}: not a buffer parameter of this kernel (buffers: {bufs})")
        if not isinstance(val, str) or val not in PLACES:
            raise PlanError("contract",
                            f"{what}: unknown placement {val!r} — pick from {list(PLACES)}. A placement is "
                            f"never silently ignored, so a typo is refused here rather than running unplaced")
        out[nm] = val
    return out


def _probes_set(v, by_name, params, roles, *, positional: bool = False,
                named_outputs: bool = False) -> set:
    if v is None:
        return set()
    if not isinstance(v, (list, tuple)) or not all(isinstance(x, str) for x in v):
        raise PlanError("contract", "'probes' must be a list of output "
                        "buffer names, e.g. probes = [\"stamps\"] (§1.11)")
    out = set()
    for nm in v:
        what = f"probes: {nm!r}"
        if nm not in by_name or params[by_name[nm]]["kind"] != "buffer":
            bufs = [p["name"] for p in params if p["kind"] == "buffer"]
            raise PlanError("contract", f"{what} is not a buffer parameter of this kernel (buffers: {bufs})")
        pi = by_name[nm]
        if roles.get(pi) != "output":
            # a pointer to const is a probe's output already (const_probes), unless buffers bind by
            # position; what is left is one of these, told apart by what the signature says
            const = params[pi].get("role") == "input"
            if params[pi].get("hidden"):
                why, fix = ("a [buffers] row, which the kernel only reads",
                            "probe a buffer parameter the kernel writes")
            elif const and positional and not named_outputs:
                why, fix = ("a pointer to const in a plan that binds 'inputs' or 'outputs' by "
                            "position, whose order the roles decide",
                            "bind every buffer by name in 'args' instead of by position in "
                            f"'inputs' or 'outputs'; or name the outputs, {nm!r} among them, in "
                            f"outputs = [names], and move the tensor of {nm!r} out of 'inputs' "
                            "into 'args'")
            else:
                why, fix = ("left out of 'outputs'",
                            f"add {nm!r} to 'outputs' too" + ((
                                f", and if 'inputs' binds {nm!r} by position, move its tensor out "
                                "of 'inputs' into 'args'") if positional else (
                                ", or drop 'outputs' (a probe on a pointer to const is an output "
                                "then)" if const else ", or drop 'outputs'")))
            raise PlanError("contract",
                            f"{what} is an input ({why}): a probe is a buffer the kernel WRITES with "
                            f"values that change every launch, or writes on its first launch only "
                            f"(probe_on_input). What works: {fix}",
                            code="probe_on_input")
        out.add(pi)
    return out


def const_probes(v, by_name, params) -> list:
    """The parameter indices of the plan's ``probes`` that the kernel declares const (role input,
    not a [buffers] row): the probe says the kernel writes them, so they are outputs."""
    if not isinstance(v, (list, tuple)):
        return []
    return [by_name[nm] for nm in v if isinstance(nm, str) and nm in by_name
            and params[by_name[nm]]["kind"] == "buffer" and not params[by_name[nm]].get("hidden")
            and params[by_name[nm]].get("role") == "input"]


def _tol_map(v, by_name, params, roles, out_idx, atol, rtol):
    named = {}
    if v is not None:
        if not isinstance(v, dict):
            raise PlanError("contract", "'tol' must be a dict {output name: {'atol': a, 'rtol': r}}")
        for nm, ent in v.items():
            what = f"tol[{nm!r}]"
            if nm not in by_name or params[by_name[nm]]["kind"] != "buffer":
                raise PlanError("contract", f"{what}: not a buffer parameter of this kernel (outputs: "
                                            f"{[params[i]['name'] for i in out_idx]})")
            pi = by_name[nm]
            if roles.get(pi) != "output":
                raise PlanError("contract", f"{what}: {nm!r} is an input (const*) buffer; a tolerance judges "
                                            f"an output — list 'outputs' to change its role")
            if not isinstance(ent, dict):
                raise PlanError("contract", f"{what} must be {{'atol': a, 'rtol': r}}")
            if unknown := sorted(set(ent) - {"atol", "rtol"}):
                raise PlanError("contract", f"{what}: unknown key(s) " + ", ".join(repr(k) for k in unknown)
                                + " — a tolerance takes 'atol' and 'rtol'")
            named[nm] = {"atol": _tol_num(ent, "atol", what) if "atol" in ent else atol,
                         "rtol": _tol_num(ent, "rtol", what) if "rtol" in ent else rtol}
    return {params[pi]["name"]: named.get(params[pi]["name"], {"atol": atol, "rtol": rtol}) for pi in out_idx}


def _resolve_h5(job: dict, path: str) -> Optional[str]:
    roots = [str(r) for r in (job.get("h5_roots") or [])]
    plan_dir = str(job.get("plan_dir") or "")
    from .launch.roots import pinned_h5_path
    path = pinned_h5_path(plan_dir, path) or path
    bases = ([os.path.dirname(path)] if os.path.isabs(path)
             else [plan_dir] + roots if plan_dir and os.sep not in path else roots)
    from .toolbox import visible_path
    for r in bases:
        # visible_path never raises, so another person's live /proc/<pid>/root reads as a dead pid's does
        rp = visible_path(path if os.path.isabs(path) else os.path.join(r, path))
        if rp is not None and any(rp == root or rp.startswith(root.rstrip(os.sep) + os.sep)
                                  for root in roots) and os.path.isfile(rp):
            return rp
    return None


H5_COUNT_MISMATCH = "h5_count_mismatch"
H5_COUNT_UNSTATED = "h5_count_unstated"


def _check_h5_count(job: dict, path: str, ds_name: str, count, what: str, shape: Optional[str]) -> None:
    if not count and shape:
        raise PlanError("contract",
                        f"{what}: an h5 binding in a plan with [shapes] must say its count (n = \"<dim "
                        f"expr>\", or the output's own args entry for an expected reference): without one it "
                        f"is not sized by the point (shape {shape!r})", code=H5_COUNT_UNSTATED)
    if not count or not job.get("h5_roots"):
        return
    cand = _resolve_h5(job, path)
    if cand is None:
        return
    try:
        # after the plan ran, so never an h5py beside it; one refused, as one missing, checks nothing
        h5py = _own_import("h5py")
        from .h5x import NotFound, Refused, find_h5_dataset
        with h5py.File(cand, "r") as f:
            try:
                n = int(find_h5_dataset(f, ds_name).size)
            except (Refused, NotFound):
                return
    except (ImportError, OSError):
        return
    if n != int(count):
        where = f" at shape {shape!r}" if shape else ""
        raise PlanError("contract",
                        f"{what}: dataset {ds_name!r} of {path} holds {n} elements and the buffer holds "
                        f"{int(count)}{where} — an h5 binding must hold exactly the point's count (never "
                        f"padded or cut): bind a dataset per point ({{n}} or {{shape}} in 'dataset' or 'h5') "
                        f"or size the buffer to it", code=H5_COUNT_MISMATCH)


def _load_h5_input(job: dict, fill: dict, p: dict):
    roots = [str(r) for r in (job.get("h5_roots") or [])]
    path, ds_name = str(fill.get("path")), str(fill.get("dataset"))
    what = f"args[{p.get('name')!r}]"
    if not roots:
        raise PlanError("run", f"{what}: h5 inputs need the serve's H5 read roots (evaluate via the serve)")
    cand = _resolve_h5(job, path)
    if cand is None:
        raise PlanError("run", f"{what}: h5 path {path!r} is not a file under the serve's H5 read roots "
                               f"(data dir, workdir, KSCOPE_H5_ROOTS)")
    try:
        # after the plan ran, so never an h5py beside it
        h5py = _own_import("h5py")
    except ModuleNotFoundError:
        raise PlanError("run", f"{what}: h5py is not installed {job.get('h5py_where') or 'on the serve'}")
    except ImportError as e:
        # an h5py beside the plan, refused as plan_launch._write_inputs_h5 refuses it
        raise PlanError("run", f"{what}: {e}")
    from .h5x import NotFound, Refused, find_h5_dataset
    cap = int(job.get("h5_max_elems") or 0)
    try:
        with h5py.File(cand, "r") as f:
            try:
                ds = find_h5_dataset(f, ds_name)
            except (Refused, NotFound) as e:
                raise PlanError("run", f"{what}: {e}")
            n = int(ds.size)
            if cap and n > cap:
                raise PlanError("run", f"{what}: dataset {ds_name!r} has {n} "
                                f"elements, above the run cap {cap}")
            if (cnt := p.get("count")) and n > int(cnt):
                raise PlanError("run", f"{what}: dataset {ds_name!r} has {n} "
                                f"elements but the buffer holds {cnt}")
            arr = np.asarray(ds[()]).reshape(-1)
    except OSError as e:
        raise PlanError("run", f"{what}: cannot read {path!r}: {e}")
    if (npd := _NP_OF_ELEM.get(p.get("elem") or "f32")) is not None and arr.dtype != npd:
        arr = arr.astype(npd)
    if cnt and arr.size != int(cnt):
        raise PlanError("run",
                        f"{what}: dataset {ds_name!r} has {arr.size} elements but the buffer holds {cnt} — "
                        f"an h5 binding must hold exactly the point's count", code=H5_COUNT_MISMATCH)
    return arr


def _count_of(v, what: str, dims_res: dict):
    if isinstance(v, bool) or v is None:
        raise PlanError("contract", f"{what}: needs a positive int count")
    if isinstance(v, (int, np.integer)):
        n = int(v)
    elif isinstance(v, str):
        from .abi import DimError, eval_dim
        try:
            n = int(eval_dim(v, dims_res))
        except DimError as e:
            raise PlanError("contract", f"{what}: count {v!r}: {e} (name it under 'dims')")
    else:
        raise PlanError("contract", f"{what}: count must be an int or a dim "
                        f"expression string (got {type(v).__name__})")
    if n < 1:
        raise PlanError("contract", f"{what}: count must be >= 1 (got {n})")
    return n


FORMATS = ("toml", "python")
FORMAT_EXT = {"toml": ".toml", "python": ".py"}
DEFAULT_FORMAT = "toml"


def format_of_path(path: str) -> str:
    return "toml" if str(path).endswith(".toml") else "python"


def load_toml_state(src: str) -> dict:
    import tomllib
    try:
        state = tomllib.loads(src)
    except tomllib.TOMLDecodeError as e:
        raise PlanError("parse", f"TOML: {e}")
    except (TypeError, ValueError, RecursionError) as e:
        raise PlanError("parse", f"TOML: {type(e).__name__}: {e}")
    if not isinstance(state, dict):
        raise PlanError("contract", "the plan must be a TOML table")
    if INHERITED_SASS_KEY in state:
        raise PlanError("contract", f"unknown plan key {INHERITED_SASS_KEY!r}: the serve marks with it the "
                                    "[sass_defines] a #plan block above gives, and a plan never sets it")
    return state


_TOML_AT_LINE = re.compile(r"\(at line (\d+), column (\d+)\)")


#: ``{sha256 of a block's TOML: its state}`` of the newest blocks read (:func:`block_state`), so a block is
#: parsed once however many kernels sit on it; at most ``_BLOCK_STATES_BYTES`` of TOML text
_BLOCK_STATES: "collections.OrderedDict[str, Tuple[dict, int]]" = collections.OrderedDict()
_BLOCK_STATES_BYTES = 1 << 20
_BLOCK_STATES_LOCK = threading.Lock()
_block_states_held = [0]


def block_state(layer: dict) -> dict:
    """One block's own state, without the blocks it sits on, parsed once however many kernels read it
    (:func:`_parse_block`, whose PlanError names the person's line); the caller must not change it."""
    text = layer["text"]
    key = hashlib.sha256(text.encode("utf-8")).hexdigest()
    with _BLOCK_STATES_LOCK:
        hit = _BLOCK_STATES.get(key)
        if hit is not None:
            _BLOCK_STATES.move_to_end(key)
            return hit[0]
    state = _parse_block(layer)
    size = len(text) + 64
    with _BLOCK_STATES_LOCK:
        if key not in _BLOCK_STATES:
            _BLOCK_STATES[key] = (state, size)
            _block_states_held[0] += size
        while _block_states_held[0] > _BLOCK_STATES_BYTES and len(_BLOCK_STATES) > 1:
            _block_states_held[0] -= _BLOCK_STATES.popitem(last=False)[1][1]
    return state


@dataclass(frozen=True)
class StackRead:
    """A kernel's in-file plan read through its stack (docs/PLAN_DEFINES.md §1 and §3). ``state`` is its own
    block with the stacking keys (plan_infile.STACKING_KEYS) of the blocks it sits on that its block does not
    set. ``inherited`` is ``{path: block layer}`` of each of those keys that the explicit plan does not set
    either, and ``left_out`` the same for the keys of a block above that did not stack, which are no part of
    its plan; ``cut`` says ``left_out`` was cut short. ``clashes`` is ``{NAME: (its own key path, block
    layer)}`` of each inherited ``[sass_defines]`` name that the kernel's own block or the explicit plan also
    names as a dim, a shape key or a ``[sweep]`` key, which stays a dim (plan_task.sass_point_key)."""
    state: dict
    inherited: Dict[tuple, dict]
    left_out: Dict[tuple, dict]
    cut: bool = False
    clashes: Dict[str, tuple] = field(default_factory=dict)


def read_stack(layer: dict, explicit: Optional[dict] = None, left_out_max: Optional[int] = None) -> StackRead:
    """:class:`StackRead` of an in-file layer (``{file, open_line, body_line, text, parent?, ...}``,
    plan_infile.new_layer) under the explicit plan state ``explicit``. ``left_out_max`` bounds ``left_out``
    (None: every key). A block that does not parse raises :class:`PlanError` (:func:`_parse_block`). Time
    linear in the keys of the stack's blocks; ``state`` shares their values, which the caller must not
    change."""
    chain = block_chain(layer)
    own = len(chain) - 1
    states = [block_state(b) for b in chain]
    nearest = [(states[i], i) for i in range(own, -1, -1)]
    inherited, left_out, cut = stack_paths(nearest, own, 0 if explicit else left_out_max)
    state = dict(states[own])
    tables: Dict[str, dict] = {}
    for path, depth in sorted(inherited.items(), key=lambda kv: kv[1]):    # lowest first, as a merge reads them
        value = states[depth][path[0]]
        if len(path) == 1:
            state[path[0]] = value
        else:
            tables.setdefault(path[0], {})[path[1]] = value[path[1]]
    for key, taken in tables.items():
        mine = state.get(key)               # the kernel's own table, which sets none of the keys it takes
        state[key] = {**taken, **(mine if isinstance(mine, dict) else {})}
    if explicit:
        inherited, left_out, cut = stack_paths([(explicit, own + 1)] + nearest, own, left_out_max)
    sass = [p for p in inherited if p[0] == "sass_defines" and len(p) == 2]
    own_dims = _dim_keys([states[own], explicit or {}]) if sass else {}
    return StackRead(state=state, inherited={p: chain[d] for p, d in inherited.items()},
                     left_out={p: chain[d] for p, d in left_out.items()}, cut=cut,
                     clashes={p[1]: (own_dims[p[1]], chain[inherited[p]]) for p in sass if p[1] in own_dims})


def _dim_keys(states: list) -> Dict[str, str]:
    """``{name: its key path}`` of each dim, shape key and ``[sweep]`` product or draw key that plan states
    (a kernel's own block, its plan file) name, the first place each is named: ``dims.n``,
    ``shapes.small.m``, ``sweep.product.m``."""
    from .plan_task import SHAPE_RESERVED
    out: Dict[str, str] = {}
    for st in states:
        dims, shapes, sweep = st.get("dims"), st.get("shapes"), st.get("sweep")
        for k in dims if isinstance(dims, dict) else ():
            out.setdefault(k, f"dims.{k}")
        for nm, sh in shapes.items() if isinstance(shapes, dict) else ():
            for k in sh if isinstance(sh, dict) else ():
                if k not in SHAPE_RESERVED:
                    out.setdefault(k, f"shapes.{nm}.{k}")
        for part in ("product", "draw"):
            table = sweep.get(part) if isinstance(sweep, dict) else None
            for k in table if isinstance(table, dict) else ():
                if k not in ("seed", "count"):
                    out.setdefault(k, f"sweep.{part}.{k}")
    return out


def stacked_plan(infile: dict, explicit: Optional[dict] = None) -> Tuple[dict, StackRead]:
    """A kernel's plan state, the explicit plan state ``explicit`` merged over its in-file stack
    (docs/PLAN_DEFINES.md §3), and the :class:`StackRead`. The state lists under ``INHERITED_SASS_KEY`` the
    ``[sass_defines]`` names that only a block above the kernel's own gives it, so that its own shape and
    ``[sweep]`` keys of those names stay dims."""
    explicit = explicit or {}
    read = read_stack(infile, explicit, left_out_max=0)
    state = merge_plan_states(read.state, explicit)
    names = sorted(p[1] for p in read.inherited if p[0] == "sass_defines" and len(p) == 2)
    if names:
        state[INHERITED_SASS_KEY] = names
    return state, read


def clash_rows(clashes: Dict[str, tuple]) -> list:
    """``[{key, own, file, line, words}]`` of :class:`StackRead` clashes, in name order: the inherited
    ``[sass_defines]`` name, the kernel's own key of that name, and the block above that gave the define."""
    return [{"key": nm, "own": own, "file": b["file"], "line": b["open_line"],
             "words": f"{nm} is this kernel's own dim ({own}), so it stays a dim; the [sass_defines] {nm} of the "
                      f"#plan block at {b['file']} line {b['open_line']} only gives #{nm} rows their value"}
            for nm, (own, b) in sorted(clashes.items())]


def key_rows(paths: Dict[tuple, dict], most: Optional[int] = None,
             name: Callable[[tuple], str] = ".".join) -> list:
    """``[{key, file, line}]`` of :class:`StackRead` key paths and the blocks that gave them, ``line`` the block's
    ``/*``, in key order, at most ``most``. ``key`` is ``name(path)``: the path joined by dots, or the plan read's
    quoted spelling (plan_infile_layer.key_name)."""
    rows = [{"key": name(path), "file": b["file"], "line": b["open_line"]} for path, b in sorted(paths.items())]
    return rows if most is None else rows[:most]


#: the most keys of each list a kernel's ``infile_plan_inherited`` note names
NOTE_KEYS_MAX = 16


def stack_note(layer: dict, kernel: str, explicit: Optional[dict] = None) -> Optional[dict]:
    """A kernel's ``infile_plan_inherited`` note (docs/PLAN_DEFINES.md §3), which a build's reply and the CLI give:
    ``{kernel, file, line, inherited, left_out, name_clash?}``, the kernel's block and the :func:`key_rows` of the
    keys it takes from the blocks above its own and of the keys of theirs left out of its plan, each at most
    ``NOTE_KEYS_MAX`` (``more: true`` when one is cut), and :func:`clash_rows` when there are any. A key the
    explicit plan state ``explicit`` (the plan file) sets is neither, as the plan read shows it. None when it has
    neither list, or its stack does not parse (its runs then refuse in their own words)."""
    if not layer.get("parent"):
        return None
    try:
        read = read_stack(layer, explicit or {}, left_out_max=NOTE_KEYS_MAX + 1)
    except PlanError:
        return None
    if not (read.inherited or read.left_out):
        return None
    note = {"kernel": kernel, "file": layer["file"], "line": layer["open_line"],
            "inherited": key_rows(read.inherited, NOTE_KEYS_MAX), "left_out": key_rows(read.left_out, NOTE_KEYS_MAX)}
    if read.clashes:
        note["name_clash"] = clash_rows(read.clashes)
    if read.cut or max(len(read.inherited), len(read.left_out)) > NOTE_KEYS_MAX:
        note["more"] = True
    return note


def note_words(note: dict) -> str:
    """A :func:`stack_note` in a person's words, as the CLI prints it."""
    def said(rows: list) -> str:
        return ", ".join(f"{r['key']} (the #plan block at {r['file']} line {r['line']})" for r in rows)
    parts = [f"kernel {note['kernel']}'s #plan block at {note['file']} line {note['line']}"]
    if note["inherited"]:
        parts.append(f"takes {said(note['inherited'])} from the blocks above it")
    if note["left_out"]:
        parts.append(f"leaves out {said(note['left_out'])}, because a launch and its checks come only from a "
                     f"kernel's own block and its plan file (the blocks above give only the {STACKING_WORDS})")
    parts += [row["words"] for row in note.get("name_clash") or ()]
    return "infile_plan_inherited: " + "; ".join(parts) + ("; and more" if note.get("more") else "")


def load_infile_state(layer: dict) -> dict:
    """An in-file ``#plan`` layer's state (docs/PLAN_DEFINES.md §3), read as a posted TOML plan is: the
    block's own keys, with the stacking keys of the blocks it sits on (:func:`read_stack`). A block that does
    not parse raises :class:`PlanError` with code ``infile_plan_syntax`` and ``line``, the person's own file
    line: the TOML's line n is the file's ``body_line + n - 1``, and its end the block's last line of TOML.
    The caller gets its own copy."""
    return copy.deepcopy(read_stack(layer, left_out_max=0).state)


def infile_identity(layer: dict) -> str:
    """The text of an in-file layer that a plan's identity covers (:func:`plan_text_hash`): the block's own TOML,
    as before blocks stacked, when it takes no key from the blocks it sits on; else that text with each key it
    takes and its value, so an edit that changes what it takes makes the evaluation stale. A stack that does not
    parse is its stack's sha256 (plan_infile.stack_sha256): its evaluation refuses in its own words."""
    if not layer.get("parent"):
        return layer["text"]
    try:
        read = read_stack(layer, left_out_max=0)
    except PlanError:
        return "stack:" + str(layer.get("stack_sha256"))
    if not read.inherited:
        return layer["text"]
    taken = sorted([list(path), read.state[path[0]] if len(path) == 1 else read.state[path[0]][path[1]]]
                   for path in read.inherited)
    return "stack:" + json.dumps({"text": layer["text"], "inherited": taken}, sort_keys=True, default=str)


def _parse_block(layer: dict) -> dict:
    try:
        return load_toml_state(layer["text"])
    except PlanError as e:
        msg = str(e)
        m = _TOML_AT_LINE.search(msg)
        if m:
            line = layer["body_line"] + int(m.group(1)) - 1
        elif "at end of document" in msg:
            line = layer["body_line"] + layer["text"].rstrip("\n").count("\n")
        else:
            line = layer["open_line"]
        if m:
            msg = msg[:m.start()] + f"(column {m.group(2)})" + msg[m.end():]
        words = f"the #plan block does not parse: {msg}"
        err = PlanError(e.stage, f"{layer['file']} line {line}: {words}", code=INFILE_PLAN_SYNTAX)
        err.line, err.words = line, words
        raise err from None


def infile_where(layer: dict) -> str:
    """The in-file layer named to a person: its file and the line of its ``/*``."""
    return f"the #plan block at {layer['file']} line {layer['open_line']}"


def plan_text_hash(explicit_text: str, infile_text: Optional[str] = None) -> str:
    """A plan's identity, its resolved ``hash``. With no in-file layer it is the sha256 of the explicit
    plan's text, as it always was, so every existing evaluation stays fresh; with one it covers both
    texts, so editing either makes the evaluation stale (docs/PLAN_DEFINES.md §3)."""
    if infile_text is None:
        return hashlib.sha256(explicit_text.encode("utf-8")).hexdigest()
    both = json.dumps({"infile": infile_text, "plan": explicit_text}, sort_keys=True)
    return hashlib.sha256(both.encode("utf-8")).hexdigest()


def load_python_state(plan_path: str, src: Optional[str] = None):
    try:
        mod = _load_module(plan_path, src)
    except Exception as e:
        raise PlanError("import", f"{type(e).__name__}: {e}")
    init = getattr(mod, "init_once", None) or getattr(mod, "init", None)
    if init is None:
        raise PlanError("contract", "the plan defines neither init_once() nor init()")
    try:
        state = init()
    except Exception as e:
        raise PlanError("init", f"{type(e).__name__}: {e}")
    if not isinstance(state, dict):
        raise PlanError("contract", "init() must return a state dict")
    return state, getattr(mod, "run", None)


def evaluate(job: dict, *, cwd_on_path: bool = False) -> dict:
    """``cwd_on_path`` is for the sandbox's main(): the serve starts it with PYTHONSAFEPATH, and the
    working directory goes on sys.path once the plan has passed the trust check.

    The modules the evaluation loaded from the plan's own directories (its header, run as a module by
    :func:`run_header`, and what the header or the plan imports from beside them) leave sys.modules when
    it ends. A module loaded from a file made after the process started makes the process's code unknown
    (rsi_core.identity.code), so a caller that evaluates in-process (plan_file.evaluate, plan_keys) kept
    and served nothing from its persisted caches for the rest of its life.

    The resolved plan names those modules but the header, which ``header`` names already, as
    ``modules_beside``, and only when there are any. Through :class:`_BesideFinds` it also names every module
    the import system took from there or from a folder below, as a namespace package's submodule, one whose
    import then failed included: a module beside the plan that a library
    imports in place of its own (torch tries ``import opt_einsum`` while it loads, and goes on when that
    raises ImportError) is code the plan's text does not show, and the saved-data maker check
    (serve/plan_ops.py:_text_alone_draws) refuses on it."""
    before = set(sys.modules)
    roots = {os.path.realpath(d) for d in [job.get("plan_dir"), *(job.get("header_dirs") or ()),
                                           os.path.dirname(job.get("plan_path") or "")] if d}
    # only a Python plan runs code that may import from beside it, and a TOML plan evaluates in the threaded serve,
    # where another thread's path lookup must never see the hooks change under it
    finds = (_BesideFinds(roots) if (job.get("format") or format_of_path(job.get("plan_path") or "")) == "python"
             else None)
    try:
        if finds is not None:
            finds.open()
        out = _evaluate(job, cwd_on_path=cwd_on_path)
        resolved = out.get("resolved") if isinstance(out, dict) else None
        if isinstance(resolved, dict):
            beside = (finds.names if finds is not None else set()) | {
                name.split(".")[0] for name in set(sys.modules) - before if _imported_from(name, roots, before)}
            beside.discard((out.get("header") or {}).get("name"))
            if beside:
                resolved["modules_beside"] = sorted(beside)
                if job.get("out_json"):
                    # resolve_state wrote the file already, and such a module may load while it runs (torch's)
                    from .plan_launch import _write_resolved_json
                    _write_resolved_json(job["out_json"], resolved)
        return out
    except PlanError as e:
        # Any refusal of a kernel whose names are p0.. placeholders says why: a plan names
        # parameters in many keys (args, expected, readback and more), and run(inputs) by name.
        # Not on the plan file's own parse, import or trust error, which the words would seem to blame.
        # Said once: a plan whose run evaluates another plan of this kernel already holds it.
        note = names_unknown_note(job.get("params"))
        if e.stage not in ("parse", "import", "trust") and note and note not in str(e):
            e.args = (f"{e}{note}",)
        raise
    finally:
        if finds is not None:
            finds.close()
        for name in set(sys.modules) - before:
            if _imported_from(name, roots, before):
                sys.modules.pop(name, None)


class _BesideFinds:
    """While a Python plan evaluates, the path entry finder of each folder at or below one of ``roots`` marks the
    loader of every module it finds there, and the loader notes the module's top-level name in ``names`` when the
    import system begins to make the module, so a module whose import then fails, which leaves sys.modules again, is
    named too, and one only looked up (``importlib.util.find_spec``) is not; a lookup that carries the module as its
    target, as importlib.reload's, which runs the module without create_module, names it at once. A folder below a
    root counts, also one reached through a link there, so a submodule loaded from a namespace package's folder
    beside the plan is named, by the package's name, whether or not the package was loaded from elsewhere first.
    :meth:`watch` puts the marking ``find_spec`` on the finder itself, on one already cached for such a folder and,
    as the first path hook, on the one that the hooks after it make for such a folder first looked up meanwhile.
    :meth:`open` puts all that on, and
    :meth:`close` takes the hook, the finders' ``find_spec`` and the loaders' marks off again, leaving each as it
    was, after an :meth:`open` that ran whole or in part, and never raises; a call already under way when it closes
    marks nothing more. It looks nothing up itself and every answer is the finder's own, so imports go on as before.
    The path finder asks a path entry only after the meta path finders ahead of it (the builtins, the evaluator's own
    ``_OwnSpec``) found nothing, and :func:`_own_spec` searches without the plans' entries, so a name noted here is
    one the import system loaded from beside the plan. Not seen: a file there that a library runs by its path
    instead of importing it (``runpy``, ``importlib.util.spec_from_file_location``)."""

    def __init__(self, roots: set):
        self.roots, self.names, self.watched, self.marked, self.closed = roots, set(), [], [], False

    def open(self) -> None:
        for path, finder in list(sys.path_importer_cache.items()):
            if self._beside(path):
                self.watch(finder)
        sys.path_hooks.insert(0, self)

    def close(self) -> None:
        self.closed = True
        try:
            hooks = sys.path_hooks
            del hooks[next(n for n, hook in enumerate(hooks) if hook is self)]
        except Exception:                       # taken off already, or the list was replaced
            pass
        for finder, own in reversed(self.watched):
            try:
                if own is None:
                    del finder.find_spec        # the class's own again
                else:
                    finder.find_spec = own
            except Exception:                   # a finder that refuses: its instance dict directly
                try:
                    if own is None:
                        vars(finder).pop("find_spec", None)
                    else:
                        vars(finder)["find_spec"] = own
                except Exception:               # a finder that keeps the wrapper still answers as its own
                    pass
        for loader in self.marked:
            try:
                vars(loader).pop("create_module", None)
            except Exception:
                pass

    def _beside(self, path) -> bool:
        """Whether path entry ``path`` is there and is one of the roots or a folder below one, as the file system
        resolves it (each link before the ``..`` that follows it) or as reached through a link below one. A path
        inside a file counts by that file, as zipimport takes a folder inside a zip archive. An entry whose nearest
        part that is there is a folder is beside nothing, so a setuptools placeholder entry, relative and resolved
        against the plan's folder, keeps its own finder as it is."""
        if not isinstance(path, str):
            return False
        try:
            entry = path or os.curdir
            while not os.path.exists(entry):            # zipimport's own walk up to the archive
                up = os.path.dirname(entry)
                if not up or up == entry:
                    return False
                entry = up
            if entry != (path or os.curdir) and not os.path.isfile(entry):
                return False
            real = os.path.realpath(entry)
            if any(os.path.commonpath([real, root]) == root for root in self.roots):
                return True
            entry = os.path.abspath(entry)
            while True:
                if os.path.realpath(entry) in self.roots:
                    return True
                up = os.path.dirname(entry)
                if up == entry:
                    return False
                entry = up
        except (OSError, ValueError):
            return False

    def watch(self, finder):
        """``finder`` with the marking ``find_spec`` on it; one that cannot take it is returned as it is."""
        if self.closed or finder is None or any(f is finder for f, _own in self.watched):
            return finder                       # closed, no finder, or one watched already
        try:
            plain = getattr(finder, "find_spec", None)
            own = vars(finder).get("find_spec") if hasattr(finder, "__dict__") else None
        except Exception:
            return finder
        if plain is None:
            return finder

        def find_spec(fullname, target=None):
            spec = plain(fullname, target)
            if not self.closed and spec is not None and spec.loader is not None:
                if target is not None:          # importlib.reload, which runs the module without create_module
                    self.names.add(fullname.split(".")[0])
                self._mark(spec.loader, fullname.split(".")[0])
            return spec
        self.watched.append((finder, own))      # first, so close() undoes an assignment that stored, then raised
        try:
            finder.find_spec = find_spec
        except Exception:                       # a finder that takes no attribute stays as it is
            pass
        return finder

    def _mark(self, loader, name: str) -> None:
        """Wraps ``loader``'s create_module, which the import system calls before the module's code runs, so that it
        notes ``name``; exec_module stays the loader's own, so a traceback or a warning from the module's code reads
        as before. A loader that cannot be wrapped so (a class, one without an instance dict, without exec_module
        or create_module, or with a create_module of its own on the instance, as a loader marked already has) is
        named on being found, which names too much and never too little."""
        try:
            own = getattr(loader, "__dict__", None)     # a class's is a mappingproxy, never a dict
            create = (getattr(loader, "create_module", None)
                      if isinstance(own, dict) and "create_module" not in own
                      and getattr(loader, "exec_module", None) is not None else None)
        except Exception:
            create = None
        if create is None:
            self.names.add(name)
            return

        def noting(spec):
            self.names.add(name)
            return create(spec)
        self.marked.append(loader)
        try:
            loader.create_module = noting
        except Exception:
            self.names.add(name)

    def __call__(self, path):
        """The finder that the hooks after this one make for a folder beside the plan, watched, asking them in turn
        from the live list as the path finder would next; for any other path, and for one no hook after it takes,
        this hook declines with ImportError, never answering None, which pkgutil.get_importer would cache."""
        if self.closed or not self._beside(path):
            raise ImportError("not beside the plan", path=path)
        hooks = sys.path_hooks
        at = next((n for n, hook in enumerate(hooks) if hook is self), None)
        if at is None:
            raise ImportError("not beside the plan", path=path)
        at += 1
        while at < len(hooks):
            hook = hooks[at]
            at += 1
            try:
                finder = hook(path)
            except ImportError:
                continue
            return self.watch(finder)
        raise ImportError("no hook takes this folder", path=path)


def _imported_from(name: str, roots: set, before=frozenset()) -> bool:
    """True when module ``name`` was imported from one of ``roots`` itself, as the header or a module beside
    it is: its top-level module or package sits directly in a root. A root that holds the source tree or the
    venv (a plan file in the checkout or in ~) must not pull out lineinfo_split's own lazily imported modules,
    whose top-level package was loaded before the plan ran (``before``) and sits elsewhere."""
    if name.split(".")[0] in before:
        return False
    mod, top = sys.modules.get(name), sys.modules.get(name.split(".")[0])
    if getattr(getattr(mod, "__spec__", None), "_initializing", False):
        return False            # another thread's import still runs its body: popping it raises KeyError there
    f = getattr(top, "__file__", None)
    if not f:
        return False
    f = os.path.realpath(f)
    base = os.path.dirname(os.path.dirname(f) if os.path.basename(f) == "__init__.py" else f)
    return base in roots


def _evaluate(job: dict, *, cwd_on_path: bool) -> dict:
    from .plan_resolve import resolve_state      # loaded before any plan code runs
    from .plan_task import expand_sweep
    plan_path = job["plan_path"]
    fmt = job.get("format") or format_of_path(plan_path)
    if fmt not in FORMATS:
        raise PlanError("contract", f"unknown plan format {fmt!r} (one of {list(FORMATS)})")
    # the kernel's in-file #plan layer, under the plan file (docs/PLAN_DEFINES.md §3); with no plan
    # file the explicit plan is empty
    infile = job.get("infile") if isinstance(job.get("infile"), dict) else None
    if infile is not None and fmt == "toml" and not os.path.lexists(plan_path):
        src = ""
    else:
        with open(plan_path, encoding="utf-8") as f:
            src = f.read()
    src_hash = hashlib.sha256(src.encode("utf-8")).hexdigest()
    trust = job.get("trust") if isinstance(job.get("trust"), dict) else None
    if trust and fmt != "toml" and src_hash != trust.get("plan_sha256"):
        raise PlanError("trust", "the plan file is not the text that was authorized — it changed after the "
                                 "grant check; run again (and re-grant if asked)")
    put = [cwd_on_path and fmt != "toml"]

    def _cwd_on_path():
        # Where `python -m` would have put it, but only now, once the plan and its header passed
        # their hash checks and right before the first of them runs: a json.py beside the plan
        # must not run in place of a module this evaluator imports before a trust check, while
        # a header or a plan may still import the modules beside it. The evaluator's own lazy
        # imports load first, here and not before the header's check, so a header may still be
        # named like one of them (test_plan_eval_sandbox_imports).
        _load_own_lazy_imports()
        if put[0]:
            put[0] = False
            sys.path.insert(0, os.getcwd())
            _PLAN_PATHS.append(os.getcwd())
    header = header_rec = None
    if fmt == "toml":
        state, run_fn = load_toml_state(src), None
    else:
        if hname := header_name(src):
            if hname + ".py" == os.path.basename(plan_path):
                raise PlanError("contract", f"{HEADER_KEY} = {hname!r} names this plan's own file — a plan "
                                            f"cannot be its own header")
            expected_hsha = None
            if trust:
                if trust.get("header") != hname:
                    raise PlanError("trust", f"{HEADER_KEY} = {hname!r} is not the header that was "
                                             f"authorized — re-grant")
                expected_hsha = trust.get("header_sha256")
                if expected_hsha is None:
                    raise PlanError("trust", f"the header {hname}.py did not exist when the plan was "
                                             f"authorized — save it and re-grant")
            digest: dict = {}
            header = {"name": hname, "path": load_header(hname, job.get("header_dirs"),
                                                         expected_sha256=expected_hsha, digest=digest,
                                                         before_run=_cwd_on_path)}
            header_rec = {"name": hname, "sha256": digest.get("sha256")}
        _cwd_on_path()
        state, run_fn = load_python_state(plan_path, src)
        given = [key for key in ("defines", "sass_defines") if key in state]
        if given:
            # a build reads a plan's defines before nvcc, and an inline SASS apply before it binds, without
            # running the plan's code
            raise PlanError("contract", f"a python plan cannot set {given[0]}: a build or an inline SASS apply "
                                        "reads them without running the plan's code; put them in a TOML plan",
                            code="plan_defines_python")
    inherited: dict = {}
    if infile is not None:
        state, stack = stacked_plan(infile, state)
        inherited = stack.inherited
        identity = infile_identity(infile)
        src_hash = plan_text_hash(src, identity)
        job = dict(job, infile_sha256=hashlib.sha256(identity.encode("utf-8")).hexdigest())
    try:
        state, sweep_info = expand_sweep(state)
        if sweep_info is not None:
            job = dict(job, sweep_info=sweep_info)
        out = resolve_state(job, state, run_fn, src_hash, fmt=fmt, header=header_rec)
        if job.get("check_shapes", True) and isinstance(out, dict) and out.get("ok"):
            _check_other_shapes(job, state, src_hash, fmt, out["resolved"])
    except PlanError as e:
        _say_inherited(e, infile, inherited)
        raise
    if header and isinstance(out, dict):
        out["header"] = header
    return out


def _names_key(words: str, path: tuple) -> bool:
    """Whether a refusal's ``words`` name the key ``path``, as the plan checks name keys: ``args['x']``,
    ``args.x``, ``[args] x`` or ``'grid'``."""
    forms = ([f"'{path[0]}'", f"[{path[0]}]"] if len(path) == 1
             else [f"{path[0]}[{path[1]!r}]", f"{path[0]}.{path[1]}", f"[{path[0]}] {path[1]}"])
    return any(re.search(r"(?<![\w.])" + re.escape(f) + r"(?!\w)", words) for f in forms)


def _say_inherited(err: PlanError, layer: Optional[dict], inherited: dict) -> None:
    """Add to ``err``, in place, where a key it names came from when a block under the kernel's own gave it
    (docs/PLAN_DEFINES.md §3): a kernel of another signature otherwise reads a refusal of an argument it
    never wrote. A ``[sweep]`` key that names an inherited C++ define (plan_task.SWEEP_CPP_DEFINE) gets the two
    fixes that fit it in place of the advice for a define of the kernel's own plan."""
    from .plan_task import SWEEP_CPP_DEFINE
    define = getattr(err, "define", None)
    if getattr(err, "code", None) == SWEEP_CPP_DEFINE and define and (block := inherited.get(("defines", define))):
        err.args = (f"{err.words} {_came_from('defines.' + define, block, layer)}. Either put an empty "
                    "/* #plan */ block above this kernel's own, which ends the stack, or give the dim or the "
                    "define another name",)
        return
    words = str(err)
    for path, block in sorted(inherited.items(), key=lambda kv: -len(kv[0])):
        if _names_key(words, path):
            err.args = (f"{words}; {_came_from('.'.join(path), block, layer)}; to start this kernel afresh, put "
                        "an empty /* #plan */ block above its own, which ends the stack",)
            return


def _came_from(key: str, block: dict, layer: dict) -> str:
    """Where the inherited key ``key`` came from: ``block``, under the kernel's own in-file ``layer``."""
    return (f"{key} came from {infile_where(block)}, which this kernel's #plan block (line {layer['open_line']}) "
            f"sits on: a block takes the {STACKING_WORDS} of the blocks above it in its file unless it sets them "
            "itself")


def _check_other_shapes(job: dict, state: dict, src_hash: str, fmt: str, resolved: dict) -> None:
    names = resolved.get("shapes") or []
    task = resolved.get("task") or {}
    variants = [v["name"] for v in (task.get("check") or {}) .get("input_variants") or [] if v.get("args")]
    todo = [(nm, None) for nm in names if nm != resolved.get("shape_name")]
    todo += [(nm, v) for nm in (names or [None]) for v in variants]
    counts = {resolved.get("shape_name"): {a["name"]: a.get("count") for a in resolved.get("args") or []}}
    rebinds = {v["name"]: set(v["args"]) for v in (task.get("check") or {})
               .get("input_variants") or [] if v.get("args")}
    from .plan_resolve import resolve_state
    for nm, var in todo:
        # slow_check off: a point checked here is not run, so only its own evaluation refuses a slow fill
        sub = dict(job, shape=nm, variant=var, out_json=None, out_h5=None, digests=False, recipe_data=True,
                   slow_check=False)
        where = (f"shape {nm!r}" if var is None else f"variant {var!r}" + (f" on shape {nm!r}" if nm else ""))
        try:
            out = resolve_state(sub, state, None, src_hash, fmt=fmt)
        except PlanError as e:
            raise PlanError(e.stage, f"{where}: {e}", code=getattr(e, "code", None)) from None
        got = {a["name"]: a.get("count") for a in out["resolved"].get("args") or []}
        if var is None:
            counts[nm] = got
            continue
        for a in sorted(rebinds.get(var, ())):
            if (want := (counts.get(nm) or {}).get(a)) is not None and got.get(a) != want:
                raise PlanError("contract", f"{where}: {a!r} holds {got.get(a)} elements, the shape's buffer "
                                            f"{want}: a variant rebinds an input's bytes, never its size")


def _apply_limits() -> None:
    # Set here, before any user code, and not in a Popen preexec_fn: at-fork hooks in a threaded
    # parent deadlocked the pre-exec child.
    try:
        import resource
    except ImportError:
        return
    def _env_int(k):
        try:
            v = int(os.environ.get(k, ""))
            return v if v > 0 else None
        except ValueError:
            return None
    mem, fsz = _env_int("KSCOPE_PLAN_EVAL_MEM_BYTES"), _env_int("KSCOPE_PLAN_EVAL_FILE_BYTES")
    # RLIMIT_AS is accepted and never enforced on macOS: there only the file-size cap binds
    for res, val in ((resource.RLIMIT_CORE, 0), (resource.RLIMIT_AS, mem), (resource.RLIMIT_FSIZE, fsz)):
        if val is None:
            continue
        try:
            resource.setrlimit(res, (val, val))
        except (ValueError, OSError):
            pass


class _Tail(io.TextIOBase):
    def __init__(self):
        self.buf = ""

    def write(self, t):
        t = str(t)
        self.buf = (self.buf + t)[-4000:]
        return len(t)

    def getvalue(self):
        return self.buf

    def writable(self):
        return True


def main() -> int:
    _apply_limits()
    try:
        job = json.load(sys.stdin)
    except Exception as e:
        sys.stdout.write(json.dumps({"ok": False, "stage": "job", "error": f"bad job JSON: {e}"}))
        return 2
    real_out, cap = sys.stdout, _Tail()
    sys.stdout = cap
    try:
        out = evaluate(job, cwd_on_path=True)
    except PlanError as e:
        out = {"ok": False, "stage": e.stage, "error": str(e), "tb": traceback.format_exc()[-4000:]}
        if e.code:
            out["code"] = e.code
    except Exception as e:
        out = {"ok": False, "stage": "eval", "error": f"{type(e).__name__}: {e}",
               "tb": traceback.format_exc()[-4000:]}
    finally:
        sys.stdout = real_out
    if tail := cap.getvalue():
        out["stdout"] = tail[-4000:]
    real_out.write(json.dumps(out))
    real_out.flush()
    return 0


if __name__ == "__main__":
    # run the package's module: the stages raise its PlanError, which a __main__ twin would not catch
    from lineinfo_split.plan_eval import main as _main
    sys.exit(_main())
