"""Process-resident state for the inline-SASS driver (contract §9): one assembler per arch, the R/W tiers,
and the scheduler per (arch, mode), which is sass_sched's (``load``: one engine per process, shared with
KernelBox's apply). ``risky``/``ultra`` are refused: they are sass_sched import-time env postures, research
options KernelScope never runs (D2). Never imports kernelbox (patch.py is the one importer, D8).
"""
from __future__ import annotations

import re
import threading
import sys
import time
from typing import Any, Callable, Dict, List, Optional

from rsi_core import forksafe
from rsi_core import sched_presets as _presets
from rsi_core.paths import sched_data_dir

from .errors import InlineSassError
from .syntax import BELOW_CONTRACT_MODES, BLOCK_SCHED_MODES, DEFAULT_SCHED_MODE, canonical_mode

__all__ = [
    "MODES", "assembler", "assembler_check", "scheduler", "rw_tiers",
    "prewarm", "warm_state", "bundle_dir", "scheduler_resident", "warm_async",
    "engine_loads", "warm_bind_tables", "assembler_resident",
]

# a request's presets plus nvidia_mimicry+rows and hardware, which only a block names (D2)
MODES = BLOCK_SCHED_MODES

# One lock for every load: constructions mutate process-global caches (sass_sched tables, sass_rw tiers). A
# fork gets it free, since a warm-up thread may hold it at that moment (inline_sass_warm.start_assembler).
_LOCK = forksafe.fresh(threading.RLock())

# The one row a warm-up assembles: it pays an assembler's first batch, which builds its tables.
WARM_ROWS = ("MOV R4, R4 ;",)

_ASSEMBLERS: Dict[str, Dict[str, Any]] = {}          # arch -> {asm, module, provenance, ms}
_RW: Dict[str, Dict[str, Any]] = {}                  # arch -> load_rw_tiers report


def bundle_dir() -> str:
    """The sass_sched artifact-bundle dir (``SASS_SCHED_DATA``)."""
    return sched_data_dir()


def _sched_module() -> Any:
    from ..schedule import stall_modules
    from .regflow_edge import _unavailable
    return stall_modules("sass_sched", unavailable=_unavailable)["sass_sched"]


def _loaded() -> Any:
    """sass_sched when this process imported one with the loader, else None: a peek never imports (an
    older one the seam refused stays in sys.modules)."""
    ss = sys.modules.get("sass_sched")
    return ss if hasattr(ss, "load") else None


def is_schema_change(e: BaseException) -> bool:
    """kernelbox's refusal of a schema file that changed under this process, told by class name:
    an overlay's module is not ours to import."""
    return any(c.__name__ in ("SchemaChangedError", "SchemaFileChanged") for c in type(e).__mro__)


def schema_changed_refusal(arch: str, e: BaseException) -> InlineSassError:
    return InlineSassError(
        "unavailable",
        f"the {arch} schema changed on disk after this process loaded it"
        f": {e}. Fix: restart CUDA Explorer")


def assembler_resident(arch: str) -> bool:
    """Is ``arch``'s assembler loaded in this process, with its schema unchanged since it loaded?"""
    entry = _ASSEMBLERS.get(arch)
    return entry is not None and not getattr(entry.get("asm"), "schema_changed", False)


def assembler(arch: str):
    """The resident ``SassAssembler`` for ``arch``. One whose schema changed under it cannot recover, nor
    can the edit verbs' caches it shares, so it refuses until the process restarts."""
    with _LOCK:
        entry = _ASSEMBLERS.get(arch)
        if entry is not None and not assembler_resident(arch):
            raise schema_changed_refusal(arch, "the resident assembler refused it")
        if entry is not None:
            return entry["asm"]
        from .. import sasspatch
        root = sasspatch.solver_root()
        if arch not in sasspatch.available_schema_names(root):
            raise InlineSassError(
                "unavailable",
                f"no sass-isa schema for {arch} under {root}/schemas (installed: "
                f"{sasspatch.available_schema_names(root) or 'none'}). Fix: install "
                "the schema, or set SASS_ISA_ROOT to a checkout that ships it")
        t0 = time.perf_counter()
        # the edit verbs' own assembler first, so this engine and apply-project share one `sass serve` child
        # and pay its ~1.9 s first-batch warm-up once (SASSEDIT P4)
        from . import patch as _patch
        try:
            shared = _patch.edit_assembler(root, arch)
        except Exception as e:          # kernelbox refused: the schema changed
            raise schema_changed_refusal(arch, e) from e
        try:
            if shared is not None:
                mod = sys.modules.get("sass_assemble")
                asm, prov = shared, sasspatch.schema_provenance(root, arch)
            else:
                mod, asm, prov = sasspatch._load_assembler(root, arch)
        except Exception as e:
            raise InlineSassError(
                "unavailable",
                f"the {arch} assembler failed to load: {e}. Fix: build "
                "regen-rs (SASS_SERVE_BIN) and check the schema install")
        _ASSEMBLERS[arch] = {
            "asm": asm, "module": mod, "provenance": prov,
            "ms": round((time.perf_counter() - t0) * 1e3, 1)}
        return asm


class AsmRefusal(str):
    """A row's assemble error text that also keeps the assembler's per-candidate ``reasons``, which
    asm_rule.explain words."""
    reasons: tuple = ()


#: the engine's refusal after its candidate search (regen-rs assembler mod.rs): only its reasons are one per form
#: that failed to encode the row. A control word nvdisasm refused (ControlWordRefusedError) or an elided text whose
#: full spelling failed also carry reasons, but a form there did encode the row, so asm_rule must not word them.
#: The elided refusal quotes the full spelling's search refusal inside its own message, so it is told apart by
#: its own words.
_SEARCH_REFUSAL = re.compile(r"could not assemble .* \(\d+ candidate variants tried\)")
_ELIDED_REFUSAL = "the elided text reads as"


def _refusal(err: Any) -> AsmRefusal:
    out = AsmRefusal(str(err))
    if _SEARCH_REFUSAL.search(str(err)) and _ELIDED_REFUSAL not in str(err):
        out.reasons = tuple(getattr(err, "reasons", None) or ())
    return out


def assembler_check(arch: str) -> Callable[[List[str]], List[Optional[str]]]:
    """A batch syntax check for the binder: ``check(texts) -> [None | error text]`` per row, the error an
    :class:`AsmRefusal`; only a changed schema raises."""
    asm = assembler(arch)

    def check(texts: List[str]) -> List[Optional[str]]:
        out: List[Optional[str]] = []
        try:
            rows = asm.assemble_batch(list(texts))
        except Exception as e:
            if is_schema_change(e):
                raise schema_changed_refusal(arch, e) from e
            raise
        for r in rows:
            out.append(None if isinstance(r, dict) else _refusal(r))
        return out

    return check


def _engine(mode: str) -> str:
    """The ``sass_sched`` engine string a preset loads under (``Sched.engine``): sass_sched keys its
    engines by it, so every name of one preset shares one engine, KernelBox's included."""
    return _presets.parse(mode).engine


def _research_refusal(sched: Any) -> None:
    """Refuse an engine built under a research knob (rsi_core.sched_presets.RESEARCH_KNOBS in the
    environment): those knobs change every schedule the engine fills, and a product never ships words from
    one."""
    knobs = tuple(dict.fromkeys(tuple(getattr(sched, "research_knobs", None) or ())
                                + _presets.research_knobs()))
    if knobs:
        raise InlineSassError(
            "sched_mode",
            "the scheduler was built under " + "; ".join(
                f"{_presets.research_setting(k)} ({_presets.RESEARCH_KNOBS.get(k, 'a research option')})"
                for k in knobs)
            + ": research options, which CUDA Explorer never ships. Unset "
            + ", ".join(knobs) + " in the serve's environment and start it again",
            detail={"research_knobs": list(knobs)})


def scheduler(arch: str, mode: str):
    """The process's ``Scheduler`` for ``(arch, mode)`` (sass_sched.load); risky/ultra, an engine built under
    a research knob and an absent bundle refuse in words. An old name loads its preset's engine, so one
    schedule never builds two."""
    mode = canonical_mode(mode)
    if mode in ("risky", "ultra", "ultra-conservative"):
        raise InlineSassError(
            "sched_mode",
            f"sched({mode}) is not a mode of the resident engine: it is an import-time env "
            "posture of sass_sched (CONS_RISKY / CONS_ULTRA), a research option that CUDA Explorer "
            "never runs (the sass_sched API and fill_ctrl.py take it); use one of "
            + " / ".join(f"sched({m})" for m in MODES))
    if mode not in MODES:
        raise InlineSassError(
            "sched_mode",
            f"unknown scheduling mode {mode!r}; want one of {'/'.join(MODES)}")
    if mode in BELOW_CONTRACT_MODES:
        # KernelBox's apply holds the below-contract engines and their label
        raise InlineSassError(
            "sched_mode", f"{mode} is filled only by KernelBox's apply (the one "
            "door that labels it); the resident engine keeps the verified modes")
    ss, data, engine = _sched_module(), bundle_dir(), _engine(mode)
    # lock-free hit, so a resident scheduler never queues behind a construction or prewarm holding _LOCK
    sched = ss.resident(arch, engine, data)
    if sched is None:
        try:
            # a build replaces sass_rw's shared synth tier, so it takes the lock every consumer holds
            from .regflow_edge import TIER_LOCK
            with _LOCK, TIER_LOCK:
                sched = ss.load(arch, engine, data)
        except ss.Unavailable as e:
            raise InlineSassError("unavailable", str(e)) from e
    _research_refusal(sched)
    return sched


def engine_loads() -> Dict[str, Dict[str, Any]]:
    """``{"<arch>/<mode>": {"tables", "rw_synth", "load_s"}}`` of every scheduler this process built
    (sass_sched.engines, KernelBox's too). Lock-free, imports nothing."""
    return getattr(_loaded(), "engines", dict)()


def scheduler_resident(arch: str, mode: str) -> bool:
    """True when the ``(arch, mode)`` prediction state is already resident. Lock-free and imports nothing:
    a peek must never wait behind a multi-second construction, the stall callers use it to avoid."""
    ss = _loaded()
    mode = canonical_mode(mode)
    if mode not in MODES or ss is None:
        return False
    if mode in BELOW_CONTRACT_MODES:
        mode = DEFAULT_SCHED_MODE
    data, engine = bundle_dir(), _engine(mode)
    return (ss.resident(arch, engine, data) is not None if mode == "exact"
            else ss.is_warm(arch, engine, data))


def fastload_ready(arch: str, mode: str) -> bool:
    """Whether loading the ``(arch, mode)`` scheduler would read its tables and R/W tier from the bundle's
    fast-load cache rather than build them (sass_sched.fastload_ready, which reads no tables entry): a guest worker,
    which may write no cache and has no room to build one, asks before it loads another arch's
    (serve/guest_build.py). False when the scheduler cannot be imported."""
    mode = canonical_mode(mode)
    if mode in BELOW_CONTRACT_MODES:
        mode = DEFAULT_SCHED_MODE
    try:
        ss = _sched_module()
        return bool(ss.fastload_ready(arch, _engine(mode), ss.ArtifactBundle(data_dir=bundle_dir())))
    except Exception:
        return False


def forget_row_readers() -> None:
    """Drop the row readers this process keeps (sass_sched.forget_row_readers), with the answers they loaded from the
    fast-load folder: the guest serve calls it once its folder is the guests' (serve/guest_sched.py), so it keeps none
    of the row text that the readers of the warm template it was forked from loaded. Nothing when this process
    imported no scheduler."""
    ss = _loaded()
    if ss is not None:
        ss.forget_row_readers()


def _prewarm_scheduler(arch: str, mode: str) -> None:
    """Construct the scheduler, then load its prediction floors (sass_sched.prewarm, once per engine) without
    ``_LOCK``, so a background warm never blocks hits or other constructions on the floors."""
    mode = canonical_mode(mode)
    if mode in BELOW_CONTRACT_MODES:
        # both fill in nvidia_mimicry first (hardware lowers after), so its tables are the ones to warm
        mode = DEFAULT_SCHED_MODE
    scheduler(arch, mode)
    _sched_module().prewarm(arch, _engine(mode), bundle_dir())


_WARMING: set = set()
_WARMING_LOCK = threading.Lock()


def warm_async(arch: str, mode: str) -> bool:
    """Load the ``(arch, mode)`` scheduler on a daemon thread -> True when one was started. A failure stays
    in the thread; the next ``scheduler()`` call reports it. Construction holds the GIL and ``_LOCK`` for
    seconds, so this fires only once something wants the scheduler."""
    mode = canonical_mode(mode)
    key = (arch, mode)
    if scheduler_resident(arch, mode):
        return False
    with _WARMING_LOCK:
        if key in _WARMING:
            return False
        _WARMING.add(key)

    def _load() -> None:
        try:
            _prewarm_scheduler(arch, mode)
        except Exception:
            pass
        finally:
            with _WARMING_LOCK:
                _WARMING.discard(key)

    threading.Thread(target=_load, daemon=True, name=f"inline-sass-sched-warm-{arch}-{mode}").start()
    return True


def rw_tiers(arch: str) -> Dict[str, Any]:
    """Make the learned + synth R/W tiers for ``arch`` the live ones. Never memoize this: sass_rw holds one
    synth tier in module globals, so a memo would report a tier no longer live. ``_RW`` feeds the ledger."""
    with _LOCK:
        from .regflow_edge import load_rw_tiers
        rep = load_rw_tiers(arch)
        _RW[arch] = rep
        return rep


def prewarm(arch: str, mode: str = DEFAULT_SCHED_MODE) -> Dict[str, Any]:
    """Load assembler, scheduler and R/W tiers for ``(arch, mode)`` -> per-component load times.

    The scheduler goes before the tiers: its construction already loads the arch's rw_synth into sass_rw,
    and tiers-first parsed and audited it twice (9.7 s + 8.9 s on a cold sm_120a prewarm)."""
    t0 = time.perf_counter()
    mode = canonical_mode(mode)
    # lock-free warm exit: a background warm holds _LOCK for seconds, and the bind path re-asks
    # load_rw_tiers under TIER_LOCK anyway
    if (mode in MODES and scheduler_resident(arch, mode)
            and assembler_resident(arch) and arch in _RW):
        from .regflow_edge import rw_tiers_live
        if rw_tiers_live(arch):
            return {
                "arch": arch, "mode": mode, "was_warm": True,
                "assembler_ms": 0.0, "rw_ms": 0.0, "scheduler_ms": 0.0,
                "rw_warnings": list(_RW[arch].get("warnings", [])),
                "total_ms": round((time.perf_counter() - t0) * 1e3, 1)}
    with _LOCK:
        was_warm = (assembler_resident(arch) and arch in _RW and scheduler_resident(arch, mode))
        a0 = time.perf_counter()
        assembler(arch)
        a_ms = (time.perf_counter() - a0) * 1e3
        s0 = time.perf_counter()
        _prewarm_scheduler(arch, mode)
        s_ms = (time.perf_counter() - s0) * 1e3
        r0 = time.perf_counter()
        rw = rw_tiers(arch)
        r_ms = (time.perf_counter() - r0) * 1e3
    return {
        "arch": arch, "mode": mode, "was_warm": was_warm,
        "assembler_ms": round(a_ms, 1), "rw_ms": round(r_ms, 1),
        "scheduler_ms": round(s_ms, 1),
        "rw_warnings": list(rw.get("warnings", [])),
        "total_ms": round((time.perf_counter() - t0) * 1e3, 1)}


def warm_bind_tables(arch: str) -> None:
    """Load what bind's first instance on ``arch`` reads besides the engine: each mnemonic's operand kinds,
    which come from the whole schema, and the assembler's F2FP layer index. Nothing until the engine's
    assembler for ``arch`` is loaded; both are cached by their owners."""
    with _LOCK:
        entry = _ASSEMBLERS.get(arch) if assembler_resident(arch) else None
    if entry is None:
        return
    from .widths import kind_index
    kind_index(arch)
    # The F2FP index through its file-keyed loader only. The assembler keeps the copy its property
    # returns for its whole life, so taking that here would pin today's file past a rebuild that lands
    # before the first assembly error.
    load = getattr(getattr(type(entry["asm"]), "f2fp_index", None), "func", None)
    if callable(load):
        load(entry["asm"])


def warm_state() -> Dict[str, Any]:
    with _LOCK:
        return {
            "assemblers": {a: {"ms": e["ms"]} for a, e in _ASSEMBLERS.items()
                           if assembler_resident(a)},
            "schedulers": {k: {"ms": round(e["load_s"] * 1e3, 1)} for k, e in engine_loads().items()},
            "rw_tiers": {a: {"learned": r.get("learned"),
                             "synth": r.get("synth"), "ms": r.get("ms")}
                         for a, r in _RW.items()},
            "bundle_dir": bundle_dir()}
