"""The R/W operand model vsass sizes virtual registers with: sass_rw with its learned and synth tiers.

``load_tiers`` loads the tiers into sass_rw for one arch as ``regflow/cli.py`` loads them, so the
in-process model equals the CLI's. sass_rw keeps one learned and one synth table in module globals, so
"is the right tier live? else load it" is a read-modify-write on process state: a caller holds ``LOCK``
across the load and every classify that depends on it. KernelScope's inline SASS
(``lineinfo_split.inline_sass.regflow_edge``) shares this lock and this state, so a vsass edit and an
inline SASS bind in one process never read each other's arch. A reader that must not wait on that lock or
replace that state (the inline SASS reference) classifies through its own ``owner`` instead.
"""
from __future__ import annotations

import os
import threading
import time
from typing import Any, Dict, Optional

from rsi_core.paths import sched_data_dir

__all__ = ["TierError", "LOCK", "TIERS", "DEFAULT_LEARNED", "LEARNED_ENV", "sass_rw", "load_tiers",
           "tiers_live", "live_synth_path", "owner", "sources"]

# regflow/cli.py DEFAULT_LEARNED, the bundle's table (SASS_SCHED_DATA when the process starts, as
# the scheduler reads it); SASS_RW_LEARNED overrides it ("" or "0" = no learned tier).
DEFAULT_LEARNED = os.path.join(sched_data_dir(), "learned_rw_v3.json")
LEARNED_ENV = "SASS_RW_LEARNED"

#: the tier sources live in sass_rw, as this module last loaded them
TIERS: Dict[str, Any] = {"learned": None, "synth": None}

# Re-entrant: a caller holds it across a load and the classifies that follow, and the load takes it too.
LOCK = threading.RLock()


class TierError(ValueError):
    """A tier source refused to load (``kind`` "rw_tiers"), or sass_rw itself is unavailable
    (``kind`` "unavailable")."""

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


class _Unavailable(TierError):
    def __init__(self, message: str):
        super().__init__("unavailable", f"{message}. Fix: point SASS_ISA_STALL at a sass-isa checkout's "
                                        "tools/stall (or run from the monorepo so the sibling resolves)")


def sass_rw():
    """The sass_rw module of the resolved tools/stall checkout, the one regflow and the scheduler import."""
    from rsi_core import paths as _paths
    # the editor's identity snapshot of the solver's trees comes before the first solver module
    # (kerneltools.sassedit.identity.note_early)
    import kerneltools.sassedit  # noqa: F401
    try:
        stall = _paths.stall_dir()
    except _paths.Unresolved as e:
        raise _Unavailable(str(e)) from e
    return _paths.import_tool("sass_rw", tools=stall, unavailable=_Unavailable)


def live_synth_path(rw: Any) -> Optional[str]:
    """The artifact behind the live synth tier per sass_rw's own ``synth_source()`` (which the scheduler's
    loads update too), or None."""
    try:
        src = rw.synth_source()
    except Exception:
        return None
    if not src:
        return None
    try:
        return os.path.abspath(src[0])
    except (TypeError, IndexError):
        return None


def load_tiers(arch: str, rw: Any = None) -> Dict[str, Any]:
    """Load the learned and synth R/W tiers into ``rw`` (default: :func:`sass_rw`) for ``arch``, in
    regflow/cli.py's order and sources (SASS_RW_LEARNED; SASS_RW_SYNTH "0" disables, a path overrides).
    Each source loads once per process; a missing table is a warning, and a synth table still installed then
    goes with it (another arch's would answer for ``arch``); one that refuses to load raises ``TierError``.

    The scheduler usually installs the same synth artifact first, so the load is skipped when sass_rw says
    it is live (re-auditing it cost 10.2 s on a cold sm_120a patch). That needs an arch-derived path: under
    an explicit override only ``load_synth(expect_arch=)`` proves the arch, so it always loads."""
    rw = sass_rw() if rw is None else rw
    t0 = time.perf_counter()
    rep: Dict[str, Any] = {"arch": arch, "learned": None, "synth": None, "reloaded": False, "warnings": []}
    with LOCK:
        return _load_locked(arch, rw, rep, t0)


def tiers_live(arch: str, rw: Any = None) -> bool:
    """Lock-free peek: are both R/W tiers live for ``arch``? Never blocks behind ``LOCK``; an env
    override answers False so its refusal path stays reachable."""
    try:
        rw = sass_rw() if rw is None else rw
        if os.environ.get(rw.SYNTH_ENV) or os.environ.get("SASS_RW_LEARNED"):
            return False
        if DEFAULT_LEARNED is not None and os.path.exists(DEFAULT_LEARNED) \
                and (TIERS.get("learned") != DEFAULT_LEARNED
                     or getattr(rw, "_vsass_learned", None) != DEFAULT_LEARNED):
            return False
        synth = rw.synth_path_for_arch(arch)
        return bool(synth) and live_synth_path(rw) == os.path.abspath(synth)
    except Exception:
        return False


def owner(arch: str, rw: Any = None) -> Any:
    """A private owner of ``arch``'s R/W tiers from :func:`sources` (``rw.RWResources``, the kind the
    scheduler binds): ``with owner.activate():`` every classify reads it, so a reader needs no ``LOCK`` and
    leaves the module-level tiers, another arch's included, as they are. It is never admitted to sass_rw's
    shared ones, so its tables go when the caller drops it. It needs the learned table, so the absence of
    that raises ``TierError``, as a table that refuses to load does."""
    rw = sass_rw() if rw is None else rw
    learned, synth = sources(arch, rw)
    if learned is None:
        raise TierError("rw_tiers", f"no learned R/W table for a private owner of {arch}'s tiers "
                                    f"(set SASS_SCHED_DATA to the scheduler bundle)")
    try:
        return rw.RWResources(arch, learned, synth)
    except (SystemExit, Exception) as e:  # sass_rw refuses a bad table with SystemExit
        raise TierError("rw_tiers", f"{arch}'s R/W tiers did not load into a private owner: {e}") from None


def sources(arch: str, rw: Any = None, warnings: Optional[list] = None) -> tuple:
    """(learned, synth): the tables regflow/cli.py loads for ``arch``, each None when absent or disabled, with
    a warning in ``warnings`` saying so. A synth override that names no file raises ``TierError``."""
    rw = sass_rw() if rw is None else rw
    warnings = [] if warnings is None else warnings
    env_l = os.environ.get("SASS_RW_LEARNED")
    learned = DEFAULT_LEARNED if env_l is None else (None if env_l in ("", "0") else env_l)
    if learned is not None and not os.path.exists(learned):
        warnings.append(f"learned R/W table {learned} is absent: only the analytic (+synth) tiers apply")
        learned = None
    env_s = os.environ.get(rw.SYNTH_ENV)
    if env_s == "0":
        synth = None
        warnings.append("synth R/W tier disabled by SASS_RW_SYNTH=0")
    elif env_s:
        synth = env_s
    else:
        synth = rw.synth_path_for_arch(arch)
        if synth is None:
            warnings.append(f"no committed rw_synth artifact for {arch}: only the analytic + learned tiers apply")
    if synth is not None and not os.path.exists(synth):
        raise TierError(
            "rw_tiers",
            f"synth R/W table {synth} does not exist. Fix: unset "
            "SASS_RW_SYNTH or point it at schemas/<arch>/rw_synth.json.gz")
    return learned, synth


def _load_locked(arch: str, rw: Any, rep: Dict[str, Any], t0: float) -> Dict[str, Any]:
    learned, synth = sources(arch, rw, rep["warnings"])
    if learned is not None:
        # per module too: a process can hold two sass_rw modules (kbox's seam and inline SASS's), and
        # one loaded table must not stand for the other
        if TIERS["learned"] != learned or getattr(rw, "_vsass_learned", None) != learned:
            try:
                rw.load_learned(learned)
            except (SystemExit, Exception) as e:  # the guard exits loudly
                raise TierError(
                    "rw_tiers",
                    f"the learned R/W table {learned} refused to load: {e}. Fix: "
                    "re-mine the table or set SASS_RW_LEARNED=0 to run without it")
            TIERS["learned"] = learned
            rw._vsass_learned = learned
            rep["reloaded"] = True
        rep["learned"] = learned

    # only an arch-derived path proves the arch by itself; see load_tiers
    arch_derived = not os.environ.get(rw.SYNTH_ENV)
    if synth is None:
        # No synth table for ``arch`` (none committed, or SASS_RW_SYNTH=0): one still installed is another arch's,
        # or one this setting turns off, and a classify would read it. A worker forked from a parent warm on
        # another arch held that arch's, and the binder admitted a live register (a fork's binder accepted a patch
        # writing UR7 that the arch's own table refuses). So it goes, and the warning says so: only the analytic and
        # learned tiers apply, as in a process that never loaded one.
        installed = live_synth_path(rw)
        if installed is not None or TIERS["synth"] is not None:
            rw.clear_synth()
            TIERS["synth"] = None
            rep["reloaded"] = True
            rep["warnings"].append(f"the synth R/W table {installed or 'loaded earlier'} is not {arch}'s: removed, "
                                   f"so only the analytic + learned tiers apply")
    if synth is not None:
        already_live = (arch_derived and live_synth_path(rw) == os.path.abspath(synth))
        if already_live:
            # already installed by the scheduler or an earlier op: skip the re-audit
            TIERS["synth"] = (arch, synth)
            rep["already_live"] = True
        elif (TIERS["synth"] != (arch, synth)
              or live_synth_path(rw) != os.path.abspath(synth)):
            # the shadow alone is not the truth: a tier sass_rw cleared was never reloaded (D175)
            try:
                rw.load_synth(synth, expect_arch=arch)
            except (SystemExit, Exception) as e:
                raise TierError(
                    "rw_tiers",
                    f"the synth R/W table {synth} refused to load for {arch}: {e}. Fix: regenerate it with "
                    f"tools/stall/synth_rw.py build --arch {arch}, or set SASS_RW_SYNTH=0 to run without it")
            TIERS["synth"] = (arch, synth)
            rep["reloaded"] = True
        rep["synth"] = synth
    rep["ms"] = round((time.perf_counter() - t0) * 1e3, 2)
    return rep
