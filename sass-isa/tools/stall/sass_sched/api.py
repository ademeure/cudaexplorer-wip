"""The public scheduling API.

Calls take parallel per-kernel lists: ``texts`` (nvdisasm SASS), ``his`` (the
high 64 bits of each word, holding the control fields) and ``addrs`` (byte
offsets, default 16*i; pass real ones so branch-target laws fire). Input
stall/yield bits are never used as features.
"""

from __future__ import annotations

import analyze_deps
import dataclasses
import gc
import hashlib
import json
import os
import re
import shutil
import struct
import sys
import time
from typing import Callable, Optional
from rsi_core.io import atomic_open
from rsi_core import paths as rsi_paths
from rsi_core import sched_presets

import artifact_io
import contract_guard
import floor_shards
import input_identity
import sass_rw
import predict_stall
import kernel_predict
import stall_reasons
import yield_predict
import verify_schedule
import ldgsts_fill
import tryalloc_drain
import verify_barriers as _vbar
import silicon_rules
import stall_knobs
import hardware_timing
import unsafe_rows
from analyze_deps import classify_cached, decode_ctrl, refine_metas
from mine_floors_strict import full_sig as _full_sig
from . import barriers as _bargen
# Bound at import: tests swap _bargen for a fake, and policy resolution must not follow.
from .barriers import default_policy as _bargen_policy
from . import compiled_own as _compiled_own
from . import rs_backend
from . import suspended as _suspended
from . import surface as _surface
from .padding import GUARD_PAD_ROUNDS, _pad_path, _pad_range, _pad_setwait, _repair_barriers
from .partial import PartialFill
from .posture import _POSTURE_LOCK, _Posture, _in_batch, _with_posture
from .preserve import Preserve
from .results import FillReport, Hazard, InstrModeDiff, KernelSchedule, ModeDiff
from .words import (BARRIER_MASK, STALL_MASK, STALL_SHIFT, YIELD_SHIFT, pack_word,
                    _refuse_reference_free, _refuse_variant, reference_free_default,
                    reference_free_inputs, strip_barrier_bits, check_barrier_indices, check_verify_fields)

from .partial import LADDER_TIERS, ladder_pins  # noqa: F401
from .results import PartialFillResult, PreserveResult  # noqa: F401
from .words import (CTRL_MASK, READB_SHIFT, REFERENCE_FREE_ENV, REUSE_MASK,  # noqa: F401
                    REUSE_SHIFT, WATDB_SHIFT, WRTDB_SHIFT, ReferenceFreeError,  # noqa: F401
                    reference_free_text, reference_free_word)  # noqa: F401

diagnostic_scope = floor_shards.diagnostic_scope

__version__ = "1.3.0-alpha"


def is_prediction_floor(a, p) -> bool:
    """Whether ``p`` is one of bundle ``a``'s two prediction-floor files, whose content identity in
    a slices-only bundle is their pinned slice (floor_shards.floor_stamp), not their own bytes."""
    return p in (a.pred_floors, a.pred_floors_joint)


def input_stamp(a, arch, p):
    """The content identity of one file a build of ``arch`` on bundle ``a`` reads:
    floor_shards.floor_stamp for the prediction floors (their pinned slice in a slices-only bundle),
    else artifact_io.rooted_stamp, with each path written relative to its root. The fast-load key
    takes it, so new bytes in a file it can read miss the key, and the same bytes under another
    root (another release's folder) hit it. The loader's engine stamp keeps only the size and
    digest, beside the file's absolute path in this process, and for a file other than the
    prediction floors it takes them from artifact_io.physical_stamp, which gives the same two
    wherever rooted_stamp can write its paths (loader._file_stamp)."""
    return (floor_shards.floor_stamp(p, arch) if is_prediction_floor(a, p)
            else artifact_io.rooted_stamp(p))


def _fastload_inputs(a):
    """The files the fast-loaded Tables are built from."""
    return (a.tables, a.floors, a.floors_full, a.floors_strict, a.ctx_floors, a.pred_floors,
            a.pred_floors_joint, a.bra_rules, a.floors_calib, a.yield_tables)


def _tables_fastload_key(a, arch, mode, joint_floors):
    """Fast-load key of the built Tables: input stamps and env knobs. The deriving code is not in
    it: the entry records the code that built it (fastload_put(code=True)) and is served only while
    that code is this process's, so a helper module the build calls needs no listing here."""
    return ("tables", arch, mode, joint_floors,
            tuple(input_stamp(a, arch, p) for p in _fastload_inputs(a)),
            artifact_io.env_knobs())


def _bind_to_bundle(tables, a) -> None:
    """Point fast-loaded Tables (the three a build makes, as fastload_put stored them) at bundle
    ``a``'s files, as a build here points them. Their key names each input by its content and its
    path under its root (input_stamp), so they may have been built under another root, such as an
    older release whose folder is gone since, and the paths they hold are the files they read at
    run time: the exact twin's inputs (kernel_predict), the prediction floors and hardware mode's
    floors. The floors' stamp stays the one they were built against, which load_sharded holds the
    file to."""
    tbl, exact, joint = tables
    done = set()
    for t, pred_floors in ((tbl, a.pred_floors), (exact, None), (joint, a.pred_floors_joint)):
        if id(t) in done:
            continue                  # the same Tables twice (an exact engine, a joint-less one)
        done.add(id(t))
        t._path, t._bra_path = a.tables, a.bra_rules
        if getattr(t, "_floors_full_path", None) is not None:
            t._floors_full_path, t._floors_strict_path = a.floors_full, a.floors_strict
        if getattr(t, "_pred_floors_path", None) is not None:
            t._pred_floors_path = os.path.abspath(os.path.expanduser(pred_floors))


def fastload_keys(arch, mode="conservative", artifacts=None):
    """The fast-load keys a ``Scheduler(arch, mode, artifacts)`` would look up,
    computed without building anything; an image bake and a serve share an
    entry only when these match."""
    try:
        mode = sched_presets.parse(mode).engine     # an old name or a "+" spelling
    except ValueError:
        pass
    if mode in POSTURES:
        mode = "conservative"
    a = artifacts or ArtifactBundle()
    synth = rw_synth_path(arch)
    joint = floor_shards.floors_present(a.pred_floors_joint)
    return {"tables": _tables_fastload_key(a, arch, mode, joint),
            "rw_synth": _rw_synth_key(synth) if synth else None}


def _rw_synth_key(synth):
    """The fast-load key sass_rw.load_synth looks up for the rw_synth artifact at ``synth``, to
    which artifact_io adds the trees the entry is read in (artifact_io._rw_synth_anchor)."""
    with open(synth, "rb") as f:
        return sass_rw.synth_fastload_key(hashlib.sha256(f.read()).hexdigest())


def _rw_synth_hit(synth) -> bool:
    """Whether sass_rw.load_synth of the artifact at ``synth`` would take its fast-load entry: one
    is there under its key, and holds the source forms (load_synth derives one without them)."""
    got = artifact_io.fastload_get("rw_synth", _rw_synth_key(synth))
    return got is not None and "sources" in got


def fastload_missing(archs, modes, artifacts=None) -> list:
    """What the first loads of a serve of ``archs`` in ``modes`` look up in the fast-load cache and
    would not find, each looked up as that load looks it up, building nothing: each arch's tables in
    each mode (by key, and the code that made the entry), the rw_synth tier of each arch and of every
    fleet arch, and the fleet's row evidence. A self-host release's bake ends with it
    (studio/cloud/warm.py --check). Each tables entry read is dropped before the next is read, and
    the process keeps at most two rw_synth entries (artifact_io._SYNTH_READS_MAX)."""
    from .rowrw import evidence_ready, fleet_artifacts
    a = artifacts or ArtifactBundle()
    missing = []
    for arch in archs:
        for mode in modes:
            if artifact_io.fastload_get("tables-" + arch, fastload_keys(arch, mode, a)["tables"],
                                        a.data_dir, code=True) is None:
                missing.append(f"{arch}'s {mode} tables")
            # the entry read is unreferenced now, and a collection frees any cycles in it before the
            # next is read: load_pickle parks the collector while it reads (artifact_io.gc_disabled)
            gc.collect()
    synths = set(fleet_artifacts()) | {(arch, rw_synth_path(arch)) for arch in archs
                                       if rw_synth_path(arch)}
    missing += [f"{arch}'s rw_synth tier" for arch, synth in sorted(synths) if not _rw_synth_hit(synth)]
    if not evidence_ready(a.learned_rw):
        missing.append("the fleet's row evidence")
    return missing


def fastload_ready(arch, mode="conservative", artifacts=None) -> bool:
    """Whether a ``Scheduler(arch, mode, artifacts)`` would find its tables and its arch's rw_synth
    tier in the fast-load cache, building nothing. Building them takes gigabytes and minutes
    (docs/release/HOT_UPDATE.md "The fast-load bake"), so a process that may not, KernelScope's guest
    worker, asks first. The tables are looked for by name and code, reading no entry
    (artifact_io.fastload_has); the rw tier, only once they are there, as its load takes it
    (_rw_synth_hit), so an entry without its source forms, which the load would derive again, is not
    ready. That read is the load's own: artifact_io keeps the entry for it."""
    a = artifacts or ArtifactBundle()
    keys = fastload_keys(arch, mode, a)
    if not artifact_io.fastload_has("tables-" + arch, keys["tables"], a.data_dir, code=True):
        return False
    synth = rw_synth_path(arch) if keys["rw_synth"] is not None else None
    return synth is None or _rw_synth_hit(synth)


def rw_synth_path(arch):
    """Per-arch synth RW artifact; ``SASS_RW_SYNTH`` "0" disables, a path overrides, with a leading
    "~" expanded as artifact_io reads it, so that a plain open() of it (_rw_synth_key) names the
    same file."""
    env = os.environ.get(sass_rw.SYNTH_ENV)
    if env == "0":
        return None
    if env:
        return os.path.expanduser(env)
    return sass_rw.synth_path_for_arch(arch)


_PIPES_META_CACHE: dict = {}
_PIPES_SHADOW_WARNED: set = set()


def pipes_meta_arch(path):
    """``_meta.arch`` of a pipes.json, held under the sha256 of the bytes it was read from
    (input_identity), so a rewrite keeping size and mtime is read again; None when unreadable."""
    try:
        return input_identity.cached(_PIPES_META_CACHE, path, _meta_arch)
    except (OSError, artifact_io.ArtifactError):
        return None


def _meta_arch(data):
    try:
        return ((json.loads(data) or {}).get("_meta") or {}).get("arch")
    except Exception:  # noqa: BLE001 -- not a catalog this arch can claim
        return None


@dataclasses.dataclass(frozen=True)
class ArtifactBundle:
    """Resolved paths of the learned artifacts, under ``$SASS_SCHED_DATA`` (default
    the checkout's ``scheduler/``, resolved by ``rsi_core.paths.sched_data_dir``). README.md has the
    regeneration commands."""

    data_dir: str = dataclasses.field(
        default_factory=lambda: rsi_paths.sched_data_dir())
    #: False: the default names, as a process without the artifact env overrides (and with
    #: SAFEFIX's default) reads them: the Modal image ships those
    overrides: bool = True

    def _in(self, name: str) -> str:
        return name if os.path.isabs(name) else os.path.join(self.data_dir, name)

    def supported_arches(self) -> tuple[str, ...]:
        """Architectures in this bundle's tables: the bundle is the capability
        manifest, so no second allow-list exists. Legacy spellings collapse to
        the exact target (sm_100 -> sm_100a)."""
        with open(self.tables, encoding="utf-8") as stream:
            tables = json.load(stream)
        raw_pair = tables.get("raw_pair") if isinstance(tables, dict) else None
        if not isinstance(raw_pair, dict):
            raise ValueError(f"{self.tables}: raw_pair architecture map missing")
        legacy = {
            "sm_90": "sm_90a",
            "sm_100": "sm_100a",
            "sm_100f": "sm_100a",
            "sm_103": "sm_103a",
            "sm_120": "sm_120a",
        }
        arches = set()
        for value in raw_pair:
            arch = str(value).strip().lower()
            if not re.fullmatch(r"sm_[0-9]+[a-z]?", arch):
                continue
            arches.add(legacy.get(arch, arch))

        def key(arch: str) -> tuple[int, str]:
            match = re.match(r"sm_([0-9]+)", arch)
            return (int(match.group(1)), arch) if match else (1 << 30, arch)

        return tuple(sorted(arches, key=key))

    @property
    def tables(self) -> str:
        """Mined tables; ``SASS_SCHED_TABLES`` overrides (absolute or bundle-relative)."""
        t = "tables_v10.json"
        return self._in(os.environ.get("SASS_SCHED_TABLES", t) if self.overrides else t)

    @property
    def learned_rw(self) -> str:
        return os.path.join(self.data_dir, "learned_rw_v3.json")

    @property
    def floors_full(self) -> str:
        """Per-pair evidence floors read by both repair and self-verification.
        They must be the same file, or repair can be unable to satisfy verify."""
        return os.path.join(self.data_dir, "floors_full_v28.pkl"
                            if predict_stall.SAFEFIX or not self.overrides else
                            "floors_full_v10.pkl")

    @property
    def floors(self) -> str:
        return os.path.join(self.data_dir, "floors_v10.json")

    @property
    def floors_strict(self) -> str:
        """Strict full-sig floors plus prod_lat and the unknown-pair cap tables;
        ``FLOORS_STRICT`` overrides."""
        fs = os.environ.get("FLOORS_STRICT") if self.overrides else None
        if fs:
            return self._in(fs)
        return os.path.join(self.data_dir, predict_stall.FLOORS_STRICT_PIN
                            if predict_stall.SAFEFIX or not self.overrides else
                            "floors_strict.pkl")

    @property
    def floors_calib(self):
        """Opt-in NVIDIA-calibration overlay that lowers floors; None unless
        ``FLOORS_CALIB`` is set, so its mere presence cannot lower anything."""
        cp = os.environ.get("FLOORS_CALIB") if self.overrides else None
        return self._in(cp) if cp else None

    @property
    def ctx_floors(self) -> str:
        return os.path.join(self.data_dir, "context_floors_q.pkl")

    @property
    def pred_floors(self) -> str:
        """Prediction-conditioned quantile floors; ``PRED_FLOORS`` overrides."""
        pf = "pred_floors.pkl"
        return self._in(os.environ.get("PRED_FLOORS", pf) if self.overrides else pf)

    @property
    def bra_rules(self) -> str:
        return os.path.join(self.data_dir, "bra_rules.json")

    @property
    def yield_tables(self) -> str:
        return os.path.join(self.data_dir, "yield_tables_v1.pkl")

    @property
    def pred_floors_joint(self) -> str:
        """Floors keyed on the joint pipeline's own predicted yields (the standard
        ones key on input yields); ``PRED_FLOORS_JOINT`` overrides."""
        pfj = "pred_floors_joint_v11.pkl"
        return self._in(os.environ.get("PRED_FLOORS_JOINT", pfj) if self.overrides else pfj)

    @property
    def pipes(self) -> str:
        """Arch-less pipe map; prefer ``pipes_for``."""
        return self.pipes_for(None)

    def pipes_for(self, arch) -> str:
        """Opcode->pipe map for ``arch``. A bundle-local copy wins only when its
        ``_meta.arch`` matches: arch-less resolution measured 28 wrong entries,
        headed by a 32x error on sm_90a fp64."""
        cand = os.path.join(self.data_dir, "pipes.json")
        from analyze_deps import _default_pipes    # noqa: PLC0415
        if os.path.exists(cand):
            if arch is None:
                return cand
            if pipes_meta_arch(cand) == arch:
                return cand
            p = _default_pipes(arch)
            if p and os.path.exists(p) \
                    and os.path.realpath(p) != os.path.realpath(cand):
                if (cand, arch) not in _PIPES_SHADOW_WARNED:
                    _PIPES_SHADOW_WARNED.add((cand, arch))
                    floor_shards.diagnostic_write(
                        "sass_sched: bundle-local %s carries _meta.arch=%r,"
                        " not %s — using the per-arch catalog %s\n"
                        % (cand, pipes_meta_arch(cand), arch, p))
                return p
            return cand
        return _default_pipes(arch)

    def required_files(self, want_yield: bool = True, want_verify: bool = True,
                       optional: bool = False) -> list:
        """The one list of the artifacts a Scheduler reads: validate()'s, KernelScope's bundle
        pre-check and the Modal image's. ``want_verify``: the conservative postures' floors;
        ``optional``: also the ones it degrades without (the joint floors, the branch rules,
        a FLOORS_CALIB overlay)."""
        need = [self.tables, self.learned_rw, self.pipes]
        if want_yield:
            need.append(self.yield_tables)
        if want_verify:
            # Every floor tier is load-bearing for the never-under-stall guarantee.
            need += [self.floors_full, self.floors, self.floors_strict,
                     self.ctx_floors, self.pred_floors]
        if optional:
            need += [p for p in (self.pred_floors_joint, self.bra_rules, self.floors_calib) if p]
        return need

    def validate(self, want_yield: bool = True,
                 want_verify: bool = True) -> None:
        """Raise FileNotFoundError listing any missing artifact."""
        need = self.required_files(want_yield, want_verify)
        missing = [p for p in need
                   if not (floor_shards.floors_present(p) if p.endswith(".pkl")
                           else os.path.exists(p))]
        if missing:
            # Keep one missing path copyable. In a longer list, name the bundle
            # once so the fix fits in an agent's error, and keep external overrides.
            if len(missing) > 1:
                root = os.path.normpath(self.data_dir)
                missing = [os.path.basename(p) if os.path.normpath(os.path.dirname(p)) == root else p
                           for p in missing]
            raise FileNotFoundError(
                f"sass_sched artifact bundle at {self.data_dir} does not load: missing {', '.join(missing)}. "
                "Set SASS_SCHED_DATA to a complete bundle or pass ArtifactBundle(data_dir=...).")


# predict_yields logs the primary yield decision; this explains the cases the
# post-solve re-enforcement changed, so the final bit always has a reason.
def _annotate_yield_overrides(stalls, ylds):
    log = predict_stall._call_state().REASON_LOG
    if log.n != len(ylds):
        return
    for i in range(len(ylds)):
        recs = log.yld[i]
        if not recs:
            continue
        prim = recs[-1]
        if prim.value == ylds[i]:
            continue
        st, y = stalls[i], ylds[i]
        if y == 0 and st == 0:
            why = "the final (post-lift) stall is 0 => y=0 (encoding invariant)"
        elif y == 0 and st >= 12:
            why = ("the final (post-lift) stall is %d (>=12) => y=0 (encoding "
                   "invariant)" % st)
        elif y == 1:
            why = "operand-reuse / cap-conflict re-enforcement => y=1"
        else:
            why = "scoreboard-hazard cap-conflict flip => y=0"
        log.yadd(i, "yld:override", y, cause={"stall": st, "was": prim.value},
                 note="%s overrides the rule above (was y=%d: %s)"
                      % (why, prim.value, prim.note))


POSTURES = {
    # The presets (rsi_core.sched_presets, docs/sched/SCHED_MODES.md) and their old names.
    # nvidia_mimicry is the default; exact_safe and nvidia_safe are its old names, the same
    # flags. hardware walks each fixed-latency ALU / FMA / uniform row by
    # what it needs, with the timing law's silicon floors for every read the law answers
    # (hardware_timing.py), and keeps every other row at or above NVIDIA's exact
    # prediction, with no FP64 throttle, as nvidia_safe does. ultraslow is a conservative
    # schedule whose final words carry stall 15 and yield bit 0 on every row
    # (_finalize_ultraslow).
    "nvidia_mimicry": {"EXACT_BASE": True, "LIFT_OFF": True, "NOCAP": False},
    "nvidia_safe": {"EXACT_BASE": True, "LIFT_OFF": True, "NOCAP": False},
    "hardware": {"EXACT_BASE": False, "LIFT_OFF": True, "NOCAP": False,
                 "NO_FP64_THROTTLE": True},
    "ultraslow": {},
    "exact_safe": {"EXACT_BASE": True, "LIFT_OFF": True, "NOCAP": False},
    "nvidia_mimicry_nocap": {"EXACT_BASE": True, "LIFT_OFF": True, "NOCAP": True},
    "exact_safe_nocap": {"EXACT_BASE": True, "LIFT_OFF": True, "NOCAP": True},
    # Opt-in: throughput-only lowering on silicon-proven pipes (fast.py).
    "exact_fast": {"EXACT_BASE": True, "LIFT_OFF": True, "NOCAP": False,
                   "FAST": True},
    # Opt-in per inline-SASS block: whitelisted below-contract rows at their
    # observed value (unsafe_rows.py).
    "unsafe_measured": {"EXACT_BASE": True, "LIFT_OFF": True,
                        "NOCAP": False},
}

# "risky" and "ultra-conservative" are env postures around conservative
# (CONS_RISKY / CONS_ULTRA), kept as labelled research options, not modes.
MODES = ("conservative", "exact") + tuple(POSTURES)
#: the preset every product entry point (fill_cubin, the assembler's --sched, fill_ctrl.py) runs
#: when its caller names none; a Scheduler built without a mode stays conservative
DEFAULT_PRESET = sched_presets.DEFAULT


def _tell_native_walks():
    """Load the native walks the knobs ask for while the engine builds, so one that cannot run (no
    library, a stale stamp) is told in the log now, before any speculation fork, whose child is
    discarded once it prints. Each loader tells its first refusal once per process, never in a
    reply, so a direct verifier call that never builds an engine is told too. Python runs those
    walks."""
    import native_lib
    if native_lib.mode(os.environ.get("SASS_NATIVE_WALK")) in ("1", "auto"):
        import stallwalk_native
        stallwalk_native.LIB.load()
    # the knob read as verify_barriers reads it, not through _vbar, which a test may stand in for
    if native_lib.mode(os.environ.get("VB_NATIVE_WALK")) in ("1", "auto"):
        import cfgwalk_native
        cfgwalk_native.library()
    # sass_rw's port, which its own knob check loads (and tells a refusal of) once
    sass_rw._native_lib()


def may_branch(text: str) -> bool:
    """True when the row may leave by an edge other than its fall-through, by the scheduler of record's
    transfer roots (analyze_deps.CONTROL_ROOTS: branches, calls, returns, convergence and collective
    rows). A transfer that never transfers (``@!PT BRA``) is straight; a text it cannot read is not."""
    from rsi_core.sass_text import never_transfers
    body = text.strip().rstrip(";").strip()
    op = re.sub(r"^@\s*!?\s*\S+\s+", "", body).split(maxsplit=1)
    root = op[0].split(".", 1)[0] if op else ""
    if not re.fullmatch(r"[A-Z][A-Z0-9_]*", root):
        return True
    # RTT returns from a trap handler to the trapped address, an edge analyze_deps does not list.
    return root in analyze_deps.CONTROL_ROOTS | {"RTT"} and not never_transfers(body, root)


def _engine_research_knobs(posture):
    """Read imported options from the modules that applied them. Record the
    live switches too, since a later caller can reuse this engine."""
    knobs = stall_knobs.RESEARCH_SET
    # predict_stall can have read SAFEFIX after stall_knobs was imported.
    if not predict_stall.SAFEFIX and "SAFEFIX" not in knobs:
        knobs += ("SAFEFIX",)
    if posture.get("CEILING", predict_stall.CEILING) == "likely":
        knobs += ("SASS_SCHED_CEILING",)
    live = ("SASS_WAR_ELISION_CANDIDATES", "SASS_RW_ALLOW_GUESS", "FLOORS_CALIB")
    return knobs + tuple(k for k in sched_presets.research_knobs() if k in live)


class Scheduler(PartialFill, Preserve):
    """Per-architecture control-word generator. Construction loads every artifact
    once; instances are reusable across kernels.

    ``mode`` "conservative" (default) never spaces a dependency tighter than
    NVIDIA's tightest observed spacing; "exact" is the best bit match with
    ptxas. The four variants (README "The four modes"): "nvidia_mimicry" (NVIDIA's
    choices, raised only where a floor needs it; old names "nvidia_safe" and "exact_safe"),
    "conservative", "ultraslow"
    (every stall 15) and "hardware" (fixed-latency reads at the silicon value,
    which may be below NVIDIA's). ``reference_free`` (None follows
    ``SASS_SCHED_REFERENCE_FREE``) never reads the input's control words.
    """

    def _refuse_if_rs(self, what: str) -> None:
        if getattr(self, "_rs_enabled", False):
            raise RuntimeError(
                f"SASS_SCHED_RS=1 selects the Rust scheduler, which has no Python {what}() twin; "
                + rs_backend.PYTHON_ROUTE
            )

    @_with_posture
    def required_stall(self, texts, his, row, addrs=None):
        """Minimum junction stall under this engine's dependency floors, without the 15-cycle cap."""
        self._refuse_if_rs("required_stall")
        from .junction import required_stall
        return required_stall(self, texts, his, row,
                              addrs if addrs is not None else [16 * i for i in range(len(texts))])

    @_with_posture
    def junction_walks(self, texts, his, addrs=None):
        """The rows a recorded short window's walk may cross, which no junction solve may
        lower (junction.recorded_walks)."""
        self._refuse_if_rs("junction_walks")
        from .junction import recorded_walks
        return recorded_walks(self, texts, his, addrs if addrs is not None else
                              [16 * i for i in range(len(texts))])

    @_with_posture
    def optimize_seam_waits(self, texts, his, seams, addrs=None, *, entry_empty=False):
        """Place inherited entry waits in a fully fixed schedule; ``seams`` holds
        (start, end_exclusive, inherited_only_mask). Returns (high_words, report);
        an unproved optimization keeps its baseline. ``entry_empty`` needs proof
        that row 0 is a launchable kernel entry."""
        self._refuse_if_rs("optimize_seam_waits")
        _refuse_variant(self, "optimize_seam_waits")
        _refuse_reference_free(self, "optimize_seam_waits")
        from .seam_waits import optimize
        out, report = optimize(texts, his, seams, arch=self.arch, addrs=addrs,
                               entry_empty=entry_empty)
        _suspended.refuse_if_changed(self._edit_refusal(), his, out,
                                     "optimize_seam_waits")
        return out, report

    @_with_posture
    def restore_reference_waits(self, texts, before, filled, origins, reference, addrs=None):
        """Restore only proved-unchanged compiler source-hold wait masks; returns
        (high_words, report)."""
        self._refuse_if_rs("restore_reference_waits")
        _refuse_variant(self, "restore_reference_waits")
        _refuse_reference_free(self, "restore_reference_waits")
        from .reference_waits import restore
        out, report = restore(texts, before, filled, origins, reference,
                              arch=self.arch, addrs=addrs)
        _suspended.refuse_if_changed(self._edit_refusal(), before, out,
                                     "restore_reference_waits")
        return out, report

    @_with_posture
    def control_flow_change(self, before, after, origin, before_addrs=None, after_addrs=None,
                            lepc=None):
        """sass_sched.cfg.control_flow_change of the edit from ``before`` to ``after`` on this
        engine's arch, under its posture, so every row's registers are read with this engine's
        register reader, as the vouch reads them inside a fill. Rule (b)'s test (CFG.md "Rows the
        reach cannot prove"); KernelBox's pristine waiver asks it here, so the waiver and the
        vouch name the same change."""
        self._refuse_if_rs("control_flow_change")
        from . import cfg as _cfg
        return _cfg.control_flow_change(before, after, origin, before_addrs=before_addrs,
                                        after_addrs=after_addrs, lepc=lepc, arch=self.arch)

    # An object built without __init__, as some tests make, uses its reference.
    reference_free = False
    _suspended_grant = None  # a SuspendedEditGrant; api-check limits who may make one
    variant = None           # the mode asked for, before postures map onto a base mode
    research_knobs = ()      # the research options in effect at construction

    def _edit_refusal(self):
        """Refusal stamped on every packed result on a suspended arch."""
        return _suspended.edit_refusal(getattr(self, "arch", None),
                                       self._suspended_grant)

    _warned_no_synth: set = set()

    def __init__(self, arch: str, mode: str = "conservative",
                 artifacts: Optional[ArtifactBundle] = None,
                 ceiling: Optional[str] = None,
                 pipe_extrapolation: Optional[bool] = None,
                 yield_rule: Optional[str] = None,
                 reference_free: Optional[bool] = None,
                 allow_unfilled_ldgsts: bool = False,
                 grant: Optional["unsafe_rows.Grant"] = None,
                 suspended_grant: Optional["_suspended.SuspendedEditGrant"] = None,
                 *, diagnostic: Optional[Callable[[str], None]] = None,
                 python: bool = False):
        from rsi_core.distribution import advanced_refusal
        if why := advanced_refusal(arch):
            raise ValueError(why)
        # python=True: the full Python Scheduler even under SASS_SCHED_RS=1, as the loader builds it by default
        rs_on = rs_backend.enabled() and not python
        if rs_on:
            rs_backend.ensure_ready()
        if not rs_on:
            stall_knobs.check()
        # On a suspended arch every changed control field refuses unless granted.
        if suspended_grant is not None and \
                not isinstance(suspended_grant, _suspended.SuspendedEditGrant):
            raise ValueError("suspended_grant= takes a "
                             "suspended.SuspendedEditGrant")
        self._suspended_grant = suspended_grant



        self.allow_unfilled_ldgsts = bool(allow_unfilled_ldgsts)
        self.reference_free = (reference_free_default()
                               if reference_free is None
                               else bool(reference_free))
        raw_mode = mode
        # exact_safe is a conservative Scheduler run under posture flags; the
        # ceiling bounds how far unknown-pair estimates clamp down
        # (silicon_rules.pair_ceiling, CONSERVATIVE_SAFETY.md §12).
        if isinstance(mode, str) and ("+" in mode or mode in sched_presets.PRESETS):
            # a preset with an option ("nvidia_mimicry+rows") runs as its one posture, and a preset
            # runs its engine: conservative_edits is a conservative Scheduler in every way
            mode = sched_presets.parse(mode, where="Scheduler").engine
        self.posture = dict(POSTURES.get(mode) or {})
        # Every mode keeps the timing law's value for each fixed-latency read, after
        # every floor tier and in its verify; exact, which has no floor walk, also in its
        # prediction
        self.posture["LAW_CLAMP"] = True
        if mode == "exact":
            self.posture["LAW_BASE"] = True
        self.variant = mode
        if grant is not None and mode != unsafe_rows.POSTURE:
            raise ValueError("grant= belongs to mode=%r only (asked mode=%r)"
                             % (unsafe_rows.POSTURE, mode))
        if rs_on:
            rs_backend.check_preset(raw_mode if isinstance(raw_mode, str) else mode)
            self.unsafe = None
        elif mode == hardware_timing.POSTURE:
            self.unsafe = hardware_timing.load(arch)
        else:
            self.unsafe = (unsafe_rows.load(arch, grant) if mode == unsafe_rows.POSTURE
                           else None)
        if mode in POSTURES:
            mode = "conservative"
        if ceiling is not None:
            if ceiling not in ("safe", "likely", "off"):
                raise ValueError("ceiling must be safe, likely or off, got "
                                 "%r" % (ceiling,))
            self.posture["CEILING"] = ceiling
        if pipe_extrapolation is not None:
            self.posture = dict(self.posture or {},
                                PIPE_EXTRAP=bool(pipe_extrapolation))
        # All yield rules are reference-free; yl_pace is experimental.
        self.yield_rule = yield_rule if yield_rule is not None else "mined"
        if self.yield_rule not in yield_predict.YIELD_RULES:
            raise ValueError("unknown yield_rule %r (want one of %s)" % (
                self.yield_rule, ", ".join(sorted(yield_predict.YIELD_RULES))))
        if mode not in ("conservative", "exact"):
            raise ValueError(f"unknown mode {mode!r} (want one of {', '.join(MODES)})")
        if rs_on:
            self.arch = arch
            self.mode = mode
            self.artifacts = artifacts or ArtifactBundle()
            self.research_knobs = ()
            self._rs_enabled = True
            self._rs_preset = raw_mode if isinstance(raw_mode, str) else mode
            if self.allow_unfilled_ldgsts:
                raise RuntimeError("allow_unfilled_ldgsts=True is not supported under SASS_SCHED_RS=1")
            if self.yield_rule != "mined":
                raise RuntimeError(f"yield_rule={self.yield_rule!r} is not supported under SASS_SCHED_RS=1")
            rs_backend.check_knobs(self)
            return
        self._rs_enabled = False
        # Construction makes no garbage; gen-2 GC passes over the floor tables were 90% of it.
        with artifact_io.gc_disabled(), diagnostic_scope(diagnostic):
            with _POSTURE_LOCK:
                self._construct(arch, mode, artifacts)

    def _construct(self, arch, mode, artifacts):
        started = time.time()
        steps = []

        def step(label, fn):
            mark = time.time()
            try:
                return fn()
            finally:
                steps.append((label, time.time() - mark))

        self.arch = arch
        self.mode = mode
        if mode == "conservative" and \
                os.environ.get("SASS_SCHED_REFINE") == "0":
            # The refine overlay carries the bank-move dependency model; without it real edges drop.
            raise ValueError(
                "SASS_SCHED_REFINE=0 with mode='conservative' drops "
                "dependency edges (bank-move model). Unset it, or use a "
                "non-conservative mode for this A/B.")
        if mode == "conservative" and not predict_stall.SAFEFIX:
            # A documented A/B escape that strips the PairFloors chain: say so on every construct.
            floor_shards.diagnostic_write(
                "sass_sched: SAFEFIX=0 A/B — the PairFloors chain is OFF; "
                "this 'conservative' Scheduler does NOT carry the "
                "unknown-pair floor guarantee\n")
        # Keep these on the engine so that a product can refuse to ship its words.
        self.research_knobs = _engine_research_knobs(self.posture)
        if self.research_knobs:
            floor_shards.diagnostic_write(
                "sass_sched: research knob %s: %s; its schedules are research output\n" % (
                    ", ".join(sched_presets.research_setting(k) for k in self.research_knobs),
                    "; ".join(sched_presets.RESEARCH_KNOBS[k] for k in self.research_knobs)))
        self.artifacts = a = artifacts or ArtifactBundle()
        a.validate(want_verify=mode == "conservative")
        synth = rw_synth_path(arch)
        if synth is None and os.environ.get(sass_rw.SYNTH_ENV) != "0" \
                and arch not in Scheduler._warned_no_synth:
            # The synth R/W tier is load-bearing (FIX_PLAN B5): its absence must announce itself.
            Scheduler._warned_no_synth.add(arch)
            floor_shards.diagnostic_write(
                "sass_sched: no rw_synth artifact for %s — R/W "
                "classification falls back to the learned tier\n" % arch)
        rw = step("rw_resources", lambda: sass_rw.resources_for(
            arch, a.learned_rw, synth))
        deps = step("dependency_resources", lambda:
                    analyze_deps.DependencyResources(a.pipes_for(arch)))
        self._resources = (rw, deps)
        self.resource_identity = (rw.identity, deps.identity)
        rw_how = rw._state.SYNTH_FASTLOAD or ("built" if synth else "none")
        self._yield_model = step(
            "yield_model", lambda: yield_predict._load_model(a.yield_tables))
        fkw = dict(floors=a.floors, floors_full=a.floors_full,
                   floors_strict=a.floors_strict, ctx_floors=a.ctx_floors,
                   pred_floors=a.pred_floors, bra_rules=a.bra_rules,
                   floors_calib=a.floors_calib)
        joint_floors = floor_shards.floors_present(a.pred_floors_joint)
        # The three Tables pickle together so shared floor structures store once;
        # prediction-floor shards load lazily. A miss just builds from source. The inputs'
        # guard (stat keys and the links on their paths), taken before the key's digests, must
        # still hold after the build, so a file rewritten or a link moved meanwhile never stores
        # its floors under a key naming other bytes.
        _fl_files = input_identity.guard(_fastload_inputs(a))
        _fl_key = _tables_fastload_key(a, arch, mode, joint_floors)
        _fl = step("tables_cached",
                   lambda: artifact_io.fastload_get("tables-" + arch,
                                                    _fl_key, a.data_dir, code=True))
        # KernelBox's server_status reports this too: a server's stderr does not
        # reach its operator on every host.
        self.fastload = {"tables": "hit" if _fl is not None else "built",
                         "rw_synth": rw_how}
        floor_shards.operator_line(
            f"fast-load {arch}: tables {self.fastload['tables']}, "
            f"rw_synth {rw_how}")
        if _fl is not None:
            self._tbl, self._tbl_exact, self._tbl_joint = _fl
            _bind_to_bundle(_fl, a)
        else:
            self._tbl = step("tables", lambda: predict_stall.Tables(
                a.tables, arch, mode == "conservative", **fkw))
            # Exact tables drive the joint fixed-point iteration: the conservative
            # lift inside the loop feeds back (y0 keys -> huge lifts -> stall>=12 ->
            # more y0) into a poisoned attractor, measured 42% exact.
            self._tbl_exact = self._tbl if mode == "exact" else \
                step("tables_exact",
                     lambda: predict_stall.Tables(a.tables, arch, False,
                                                  **fkw))
            self._tbl_joint = self._tbl
            if mode == "conservative" and joint_floors:
                self._tbl_joint = step("tables_joint",
                                       lambda: predict_stall.Tables(
                                           a.tables, arch, True,
                                           **{**fkw,
                                              "pred_floors":
                                                  a.pred_floors_joint}))
            if _fl_files == input_identity.guard(_fastload_inputs(a)):
                step("tables_save",
                     lambda: artifact_io.fastload_put(
                         "tables-" + arch, _fl_key,
                         (self._tbl, self._tbl_exact, self._tbl_joint),
                         a.data_dir, code=True))
        if mode == "conservative" and not joint_floors:
            # Input-yield floors mis-key ~25% of joint-mode cells: less exact,
            # conservative guarantee intact.
            message = (f"sass_sched: {a.pred_floors_joint} missing — joint "
                       "stall+yield mode falls back to input-yield floors "
                       "(degraded; see README.md)")
            floor_shards.diagnostic_write(message + "\n")
        for _t in (self._tbl, self._tbl_exact, self._tbl_joint):
            # Verifies run the contract guard, so repair spaces guarded reads at the
            # strong contract instead of handing verify a window it refuses.
            _t.contract_guard = True
        if self.unsafe is not None:
            bind = getattr(self.unsafe, "bind_floors", None)
            if bind is not None:
                # hardware mode reads NVIDIA's spacing from this Scheduler's bundle
                bind(getattr(self._tbl, "_floors_full_path", None),
                     getattr(self._tbl, "_floors_strict_path", None))
            # Private copies whose chain lowers the whitelisted rows; the shared
            # cached tables stay exact_safe's.
            joint = self._tbl_joint is self._tbl
            self._tbl = unsafe_rows.install(self._tbl, self.unsafe)
            self._tbl_joint = (self._tbl if joint else
                               unsafe_rows.install(self._tbl_joint, self.unsafe))
        self._floors = None
        self._ref_floor_memo: dict = {}
        step("native_walks", _tell_native_walks)
        # A silent minute looks like a hang, and an agent that cannot tell will kill it.
        total = time.time() - started
        if total > 5.0 and not floor_shards.quiet():
            detail = ", ".join(f"{label} {secs:.1f}s"
                               for label, secs in steps if secs >= 0.3)
            floor_shards.operator_line(f"Scheduler({arch!r}, {mode!r}) ready in "
                                       f"{total:.1f}s [{detail}]")

    @_with_posture
    def prewarm(self, want_yield: bool = True) -> None:
        """Load the prediction floors the next schedule needs, so idle workers can
        move the first shard read off the edit path."""
        if getattr(self, "_rs_enabled", False):
            rs_backend.prewarm(
                self.arch,
                getattr(self, "_rs_preset", self.mode),
                want_yield=want_yield,
                data_dir=self.artifacts.data_dir,
                bundle=self.artifacts,
            )
            return
        table = self._tbl_joint if want_yield else self._tbl
        if (table.conservative and table.ctx_floors
                and not predict_stall._call_state().LIFT_OFF):
            table.pred_floors

    @_in_batch
    def schedule_kernel(self, texts: list, his: list,
                        addrs: Optional[list] = None,
                        want_yield: bool = True,
                        want_barriers: bool = False,
                        verify: Optional[bool] = None,
                        iters: int = 3,
                        want_reasons: bool = False,
                        prefer=None, ptxas=None,
                        compiled_own: bool = False,
                        *,
                        words: Optional[list[int]] = None,
                        elf: Optional[bytes] = None,
                        reference_words: Optional[list[int]] = None,
                        origin: Optional[list] = None,
                        pins: Optional[dict] = None) -> KernelSchedule:
        """Schedule one kernel. ``want_reasons`` attaches the constraint ledger
        (a derived view; output is byte-identical without it). ``prefer``
        ({(row, 'w'|'r'): index}) seeds barrier index choice for
        preserve_reschedule. A reference-free Scheduler neutralizes the inputs,
        always generates barriers and yields, and drops ``prefer``. With
        ``want_barriers`` the input words' barriers that a wait relies on for an
        ordering no checked dependency explains keep their index and wait
        (sass_sched.wait_keep); ``ptxas`` = ``(texts, his, addrs, rows)`` names
        the original program when ``his`` is not it (fill_partial's).
        ``compiled_own``: the caller asserts that ``his`` are the compiled
        kernel's own words for these texts, which is never inferred. In a preset
        whose ``own_windows`` is on (``_own_windows``) and without ``ptxas``,
        ``hazards`` then loses the verifier records that sit on ptxas's own
        untouched spacing (compiled_own.py), and ``own_accepted`` lists them.
        ``barrier_hazards`` and ``infeasibilities`` hold no stall spacing, so they
        stay as they are."""
        if getattr(self, "_rs_enabled", False):
            if words is None:
                raise RuntimeError(
                    "SASS_SCHED_RS=1 requires 128-bit instruction `words=` in Scheduler.schedule_kernel "
                    "(no Python fallback)"
                )
            if ptxas is not None:
                raise RuntimeError("SASS_SCHED_RS=1 does not support `ptxas=` in Scheduler.schedule_kernel")
            if verify is False and self.mode == "conservative":
                raise ValueError(
                    "verify=False is not available in conservative mode: the "
                    "verify gate is a load-bearing half of the conservative "
                    "repair contract; unverified output is available in exact "
                    "mode (never repairs) or under the CONS_RISKY posture")
            if want_reasons:
                raise RuntimeError("SASS_SCHED_RS=1 does not support `want_reasons=True` in Scheduler.schedule_kernel")
            # Rust runs its own yield fixed point and barrier choice, so either argument would be dropped silently.
            if iters != 3:
                raise RuntimeError("SASS_SCHED_RS=1 does not support `iters=` in Scheduler.schedule_kernel: "
                                   + rs_backend.PYTHON_ROUTE)
            if prefer is not None and not self.reference_free:
                raise RuntimeError("SASS_SCHED_RS=1 does not support `prefer=` in Scheduler.schedule_kernel: "
                                   + rs_backend.PYTHON_ROUTE)
            # Python's verify= turns its floor-hazard scan on (True) or its barrier repair loop off (False). Only True in
            # conservative mode, which scans already, is the mode's default; Rust runs the default, so it refuses the rest.
            if verify is not None and not (verify is True and self.mode == "conservative"):
                raise RuntimeError("SASS_SCHED_RS=1 does not support `verify=%r` in %s mode in "
                                   "Scheduler.schedule_kernel: %s" % (verify, self.mode, rs_backend.PYTHON_ROUTE))
            merged_w = rs_backend.merge_his_onto_words(
                words,
                his,
                texts=texts,
                addrs=addrs,
                reference_free=self.reference_free,
                where="Scheduler.schedule_kernel",
            )
            preset = getattr(self, "_rs_preset", self.mode)
            use_own = bool(compiled_own and ptxas is None and self._own_windows(preset))
            # Python's schedule_kernel vouches no drain window, and it takes no reference to vouch against
            vouch_ta = False
            eff_ref = reference_words if reference_words is not None else (merged_w if use_own else None)
            return rs_backend.schedule_words(
                self.arch,
                preset,
                merged_w,
                elf=elf,
                reference=eff_ref,
                origin=origin,
                pins=pins,
                reference_free=self.reference_free,
                edit_refusal=self._edit_refusal(),
                texts=texts,
                want_yield=bool(want_yield or self.reference_free),
                want_barriers=bool(want_barriers or self.reference_free),
                compiled_own=use_own,
                vouch_tryalloc=vouch_ta,
                data_dir=self.artifacts.data_dir,
                bundle=self.artifacts,
                pipe_extrapolation=self.posture.get("PIPE_EXTRAP"),
            )
        if self.variant == hardware_timing.POSTURE:
            self.unsafe.check_law()
        if self.reference_free:
            texts, his = reference_free_inputs(texts, his)
            want_barriers = True
            want_yield = True
            prefer = None
            ptxas = None
        else:
            check_barrier_indices(his)
            if ptxas is not None:
                check_barrier_indices(ptxas[1])
        if verify is False and self.mode == "conservative":
            # Conservative repair leaves saturated windows under-floored on purpose
            # and relies on verify to flag them: verify accepts one only behind an
            # interlocked producer (stall_rows.SAT_INTERLOCKED).
            raise ValueError(
                "verify=False is not available in conservative mode: the "
                "verify gate is a load-bearing half of the conservative "
                "repair contract; unverified output is available in exact "
                "mode (never repairs) or under the CONS_RISKY posture")
        flags = dict(self.posture)
        flags["REASON_LOG"] = stall_reasons.ReasonLog()
        if want_reasons:
            flags["REASONS"] = True
        with _Posture(flags, getattr(self, "_resources", None)) as state:
            ks = self._schedule_kernel_impl(
                texts, his, addrs, want_yield, want_barriers,
                verify, iters, prefer=prefer, ptxas=ptxas)
            if self.variant == "ultraslow":
                ks = self._finalize_ultraslow(ks, texts, his, addrs)
            elif ks.clear_reuse_rows is None:
                # A row left at yield 0 drops its reuse flags: several flags at yield 0 are
                # an undefined encoding on some forms (an FFMA with three), and a yield-0
                # row drops the reuse cache anyway. DEPBAR's bits 58-61 are not reuse.
                ks.clear_reuse_rows = tuple(y == 0 and yield_predict.lroot(t) != "DEPBAR"
                                            for t, y in zip(texts, ks.yields))
            # ``ptxas`` says ``his`` is not the original program, which contradicts the claim
            if compiled_own and ptxas is None and ks.hazards and self._own_windows():
                self._drop_own_windows(ks, texts, his, addrs)
            if want_reasons:
                ks.reasons = state.REASON_LOG.snapshot()
            ks.variant = self.variant
            return self._mark_reference_free(ks, texts)

    def _finalize_ultraslow(self, ks, texts, his, addrs):
        """Every row at stall 15 and yield bit 0, the slowest legal control words, with
        the conservative schedule's scoreboards kept. A wait still covers each
        variable-latency result: a long stall is not a substitute for it. The final words
        are verified again, because the change can only add delay but the checks read the
        new fields."""
        n = len(texts)
        addrs = list(addrs) if addrs is not None else [16 * i for i in range(n)]
        if ks.hazards or ks.barrier_hazards or ks.infeasibilities:
            # the conservative schedule refused: keep its diagnostics (packed_his refuses),
            # but report ultraslow's own stalls, not conservative's
            return dataclasses.replace(
                ks, stalls=[STALL_MASK] * n, yields=[0] * n,
                clear_reuse_rows=tuple(yield_predict.lroot(t) != "DEPBAR" for t in texts))
        stalls, ylds = [STALL_MASK] * n, [0] * n
        import fill_ctrl
        fill_ctrl.assert_legal_encoding(texts, stalls, ylds, addrs=addrs)
        # yield 0 everywhere: reuse flags go (DEPBAR's bits 58-61 are not reuse)
        clear = tuple(yield_predict.lroot(t) != "DEPBAR" for t in texts)
        his = [h & ~REUSE_MASK if c else h for h, c in zip(his, clear)]
        ctx = [pack_word(h, stalls[i], 0,
                          None if ks.wrtdb is None else ks.wrtdb[i],
                          None if ks.readb is None else ks.readb[i],
                          None if ks.watdb is None else ks.watdb[i])
               for i, h in enumerate(his)]
        metas = refine_metas(texts, [classify_cached(t) for t in texts])
        fsig = [_full_sig(t) for t in texts]
        hazards = self._verify_impl(texts, ctx, stalls, ylds, addrs, metas=metas, fsig=fsig,
                                    wrtdb=ks.wrtdb, readb=ks.readb, watdb=ks.watdb)
        hazards += self._law_window_hazards(texts, metas, ctx, stalls, ylds, fsig, addrs,
                                            wrtdb=ks.wrtdb, readb=ks.readb, watdb=ks.watdb)
        bhaz = self._bhaz_scan(texts, stalls, ylds, ks.wrtdb, ks.readb, ks.watdb, addrs=addrs,
                               his=ctx) if ks.wrtdb is not None else \
            self._bhaz_scan(texts, stalls, ylds, addrs=addrs, his=ctx)
        return dataclasses.replace(ks, stalls=stalls, yields=ylds, hazards=hazards,
                                   barrier_hazards=bhaz, clear_reuse_rows=clear)

    def _mark_reference_free(self, ks, texts):
        """Tag a reference-free result so ``packed_his`` packs into the neutral words."""
        if self.reference_free:
            ks.reference_free = True
            ks.texts = list(texts)
        return ks

    def _own_windows(self, preset=None):
        """Whether this Scheduler may set aside the records on ptxas's own untouched spacing
        (compiled_own.py): only when the preset it was asked for has ``own_windows`` (the
        mode asked for, ``variant``, not ``mode``, since nvidia_mimicry runs as conservative),
        no research knob was set when it was built, and it uses its reference.
        ``preset``: the preset the caller runs. A preset shares the Scheduler of its engine
        (conservative_edits runs the conservative one), so the Scheduler cannot know it. It
        can only add the rule, and only when it is a preset of this Scheduler's engine."""
        if self.variant is None or self.reference_free or self.research_knobs:
            return False
        try:
            if sched_presets.parse(self.variant).preset.own_windows:
                return True
            if not isinstance(preset, str):
                return False
            asked = sched_presets.parse(preset)
            return asked.engine == self.variant and asked.preset.own_windows
        except sched_presets.SchedSpellingError:
            return False

    def _split_own(self, surface, texts, addrs, reference, routes=False):
        """compiled_own.split_own on a verify ``surface``, with the reads the candidate spaces
        below NVIDIA's contract. verify_kernel drops a contract record when an ordinary RAW
        record of the same read asks at least as much, so the walk is asked again here and such
        a RAW record stands (a lowering's exemption is not applied: the stricter side).
        ``routes``: split_own's, which only ``verify`` passes."""
        below = {(w, c, r) for w, c, r, *_rest in contract_guard.contract_violations(
            self._tbl.arch, texts, surface.metas, surface.fsig,
            [tuple(c) for c in surface.ctrls], addrs)}
        return _compiled_own.split_own(surface, texts, addrs, surface.ctrls, reference, below,
                                       routes=routes)

    @_with_posture
    def _check_compiled_predicate_banks(self, surface, stand, accepted, texts, his, addrs, words):
        from . import predicate_banks

        metas, rows = predicate_banks.verify_metas(self.arch, surface, his, words)
        if metas is None or not any(predicate_banks.wrong_bank(record, rows) for record in stand):
            return stand, accepted
        repaired = self._verify_surface(texts, his, None, None, addrs, metas=metas,
                                        fsig=surface.fsig, rows_checked=True)
        return predicate_banks.reconcile(surface, stand, accepted, repaired, rows)

    @_with_posture
    def _check_compiled_entry(self, surface, stand, accepted, texts, his, addrs, words, cubin):
        from . import compiled_entry

        exit_row = compiled_entry.proven_exit(self.arch, texts, his, addrs, words, cubin)
        if exit_row is None or not any(compiled_entry.unreachable(record, exit_row) for record in stand):
            return stand, accepted
        if not _compiled_own.encoded_controls_match(words, his, surface.ctrls):
            return stand, accepted
        end = exit_row + 1
        prefix = self._verify_surface(texts[:end], his[:end], None, None, addrs[:end],
                                      metas=surface.metas[:end], fsig=surface.fsig[:end],
                                      rows_checked=True)
        return _compiled_own.reconcile(surface, stand, accepted, prefix,
                                       lambda record: compiled_entry.unreachable(record, exit_row))

    def _drop_own_windows(self, ks, texts, his, addrs):
        """Take out of ``ks.hazards`` the verifier records that sit on ptxas's own untouched
        spacing, judged on the words ``packed_his`` writes (``his`` with the schedule's fields
        and with ``clear_reuse_rows`` cleared) against ``his``, and list them in
        ``ks.own_accepted``. One hazard goes per accepted record, and only when no record
        that stands carries the same value, so a hazard the walk cannot tell apart stays."""
        n = len(texts)
        addrs = list(addrs) if addrs is not None else [16 * i for i in range(n)]
        words = [h & ~REUSE_MASK if clear else h for h, clear in zip(his, ks.clear_reuse_rows)]
        surface = self._verify_surface(texts, words, ks.stalls, ks.yields, addrs,
                                       wrtdb=ks.wrtdb, readb=ks.readb, watdb=ks.watdb)
        stand, accepted = self._split_own(surface, texts, addrs, (list(texts), list(his), addrs))
        # the walk's hazards in ks.hazards may predate a later raise of the stalls. When one of
        # them is not a hazard of this walk, the two lists cannot be matched, so nothing goes
        fresh = {rec.hazard for rec in surface}
        if any(h.kind in _compiled_own.OWN_KINDS and h not in fresh for h in ks.hazards):
            return
        standing = {rec.hazard for rec in stand}
        hazards = list(ks.hazards)
        for rec in accepted:
            if rec.hazard not in standing and rec.hazard in hazards:
                hazards.remove(rec.hazard)
                ks.own_accepted.append(rec)
        ks.hazards = hazards

    def _schedule_kernel_impl(self, texts: list, his: list,
                              addrs: Optional[list] = None,
                              want_yield: bool = True,
                              want_barriers: bool = False,
                              verify: Optional[bool] = None,
                              iters: int = 3, prefer=None, ptxas=None) -> KernelSchedule:
        """Stall and yield are coupled (y=1 caps stall at 11, stall>=12 forces
        y=0), so they solve to a fixed point. With ``want_barriers`` the plan is
        generated after it, S7 sites are padded and the plan is verified (S1-S7,
        path-exact). Input barrier bits are stripped first so stale waits never
        shorten a stall; the plan and the solve then iterate until the shipped
        stalls were solved under the shipped wait masks, and conservative mode
        raises if that does not converge."""
        if addrs is None:
            addrs = [16 * i for i in range(len(texts))]
        keep = None
        if want_barriers and not self.reference_free:
            # The realloc wait guard (wait_keep): read the input words' barriers before the strip.
            # Every SET is regenerated and no input wait rides, so each one a wait relies on for an
            # ordering no checked dependency explains keeps its index, and its wait comes back. A
            # reference-free Scheduler reads no input control word, so it keeps none.
            from . import wait_keep as _keep
            keep = _keep.plan(texts, addrs, [classify_cached(t) for t in texts], [0] * len(texts),
                              arch=self.arch, ptxas=(ptxas if ptxas is not None
                                     else (list(texts), list(his), list(addrs),
                                           list(range(len(texts))))))
        # ptxas 13.5's fence: a NOP that waits (fast.is_fence). No dependency explains its wait, so
        # a regenerated plan would drop it; each regenerated plan waits there on every scoreboard,
        # which holds whatever indices the plan assigns. Reference-free inputs keep exactly these
        # waits (words.reference_free_word), so this reads nothing else of the input's words.
        from . import fast as _fast_fence
        fence_nops = [i for i, (t, h) in enumerate(zip(texts, his))
                      if _fast_fence._opcode(t)[0] == "NOP" and _fast_fence.is_fence(t, h)]
        if want_barriers:
            # Untrusted input waits must not feed the predictors as features. No barrier is
            # 7, not 0: zeroed fields would say every row sets scoreboard 0.
            his = [strip_barrier_bits(h, t) for h, t in zip(his, texts)]
        # Fail closed on a ruleless opcode before any word is computed.
        guessed = analyze_deps.refuse_guessed_rw(texts, arch=self.arch)
        metas = [classify_cached(t) for t in texts]
        fsig = [_full_sig(t) for t in texts]
        n = len(texts)

        def _solve(his_ctx):
            # exact_fast: the regen path verifies its own plan below, so the
            # lowering's coverage scan would repeat that walk every round.
            self._fast_scan_barriers = not want_barriers
            try:
                return self._solve_impl(texts, his_ctx, addrs, metas, n,
                                        want_yield, verify, iters, fsig)
            finally:
                self._fast_scan_barriers = True

        stalls, ylds, conflicts, hazards = _solve(his)
        if not want_barriers:
            # The input's scoreboard bits ride: they feed the predictors and land
            # unchanged. On an edited kernel they may no longer cover its
            # dependencies, so a stale mask refuses here.
            opq = self._raise_opaque_law(texts, metas, his, stalls, ylds, fsig,
                                         addrs)
            bhaz0 = []
            # The floor check's rule (_solve_impl): an explicit verify=True scans
            # in every mode, and only conservative mode scans by default.
            if verify or (verify is None and self.mode == "conservative"):
                bhaz0 = self._bhaz_scan(texts, stalls, ylds,
                                        addrs=addrs, his=his)
            if predict_stall._call_state().REASONS:
                predict_stall._call_state().REASON_LOG.reconcile_to(stalls, ylds)
            hazards = list(hazards) + self._law_window_hazards(
                texts, metas, his, stalls, ylds, fsig, addrs) + (
                opq if self.mode == "conservative" else [])
            return KernelSchedule(guessed_rw=guessed, stalls=stalls, yields=ylds,
                                  reuse_conflicts=conflicts,
                                  hazards=hazards, barrier_hazards=bhaz0,
                                  edit_refusal=self._edit_refusal())

        # BARRIERS_V1=1 forces the v1 straight-line pathway for A/B.
        use_v1 = os.environ.get("BARRIERS_V1", "") == "1"
        cflow = "v1" if use_v1 else None

        kpins = keep.pins if keep else {}
        kwaits = keep.waits if keep else {}

        def _sc_infeasibility(rule, i, note):
            import sched_constraints as _sc
            return _sc.Infeasibility(rule=rule, i=i, j=i, note=note)

        def _regen_plan():
            """Plan on the current timeline; S7 pads move stalls, so replan (bounded)."""
            p = None
            for _ in range(3):
                p = _bargen.generate_barriers(
                    texts, his, stalls, ylds, metas=metas, arch=self.arch,
                    addrs=addrs, cflow=cflow, prefer=prefer,
                    policy=_bargen_policy(self.reference_free),
                    input_waits=([kwaits.get(i, 0) for i in range(n)] if kwaits else None),
                    keep_bits=kpins or None)
                # the kept SETs and their waits ship whatever the plan wanted
                for i, kb in kpins.items():
                    p.wrtdb[i] = kb.get("w", p.wrtdb[i])
                    p.readb[i] = kb.get("r", p.readb[i])
                for i, m in kwaits.items():
                    p.watdb[i] |= m
                for i in fence_nops:
                    p.watdb[i] = 0x3F
                if not _pad_setwait(p.diags, stalls, ylds):
                    break
            return p

        def _pack_ctx():
            """The current plan's bits packed into the stripped input words."""
            return [pack_word(h, wrtdb=plan.wrtdb[i], readb=plan.readb[i],
                               watdb=plan.watdb[i])
                    for i, h in enumerate(his)]

        def _verify_plan():
            # Path-exact coverage proof (S1/S4/S7) composed with strict_bb scoping
            # for the local allocation rules.
            return self._bhaz_scan(texts, stalls, ylds, plan.wrtdb,
                                   plan.readb, plan.watdb, addrs=addrs,
                                   cfg=not use_v1)

        def _lift_to(prev):
            """Make the per-round timeline nondecreasing so plan and stalls cannot
            ping-pong: without it a 50-kernel probe found a 2-cycle attractor on
            8 fmha kernels. Raising a stall is always floor-safe."""
            for i in range(n):
                if stalls[i] < prev[i]:
                    stalls[i] = prev[i]
                    if stalls[i] >= 12 and ylds[i] == 1:
                        ylds[i] = 0

        plan = _regen_plan()




        bhaz = []
        his2 = None
        prev_stalls = None
        for round_ in range(5):
            ctx = _pack_ctx()
            if ctx == his2:
                break
            if round_ == 4:
                # Never accept stalls solved under wait masks the kernel does not ship.
                if self.mode == "conservative":
                    raise RuntimeError(
                        "sass_sched: barrier coverage fixed point did "
                        "not converge after 4 rounds (plan -> stall "
                        "solve -> plan still moving) — conservative "
                        "mode fails closed rather than emit a schedule "
                        "whose stalls never saw its final wait masks")
                break  # exact mode has no floor guarantee to protect
            his2 = ctx
            stalls, ylds, conflicts, hazards = _solve(his2)
            if prev_stalls is not None:
                _lift_to(prev_stalls)
            plan = _regen_plan()
            if verify is not False:
                bhaz = _verify_plan()
                for _ in range(3):
                    if not bhaz or \
                            not _repair_barriers(bhaz, plan, stalls,
                                                 ylds):
                        break
                    bhaz = _verify_plan()
            prev_stalls = list(stalls)
        opq = self._raise_opaque_law(texts, metas, his2, stalls, ylds, fsig, addrs,
                                     wrtdb=plan.wrtdb, readb=plan.readb,
                                     watdb=plan.watdb)
        if verify is not False and self.mode == "conservative":
            # Floors re-checked under the final bits, which the last solve ran under.
            hazards = self._verify_impl(texts, his2, stalls, ylds, addrs,
                                        metas=metas, wrtdb=plan.wrtdb,
                                        readb=plan.readb, watdb=plan.watdb,
                                        fsig=fsig)
        if predict_stall._call_state().REASONS:
            predict_stall._call_state().REASON_LOG.reconcile_to(stalls, ylds)
        hazards = list(hazards) + self._law_window_hazards(
            texts, metas, his2, stalls, ylds, fsig, addrs,
            wrtdb=plan.wrtdb, readb=plan.readb, watdb=plan.watdb) + (
            opq if self.mode == "conservative" else [])
        ks = KernelSchedule(stalls=stalls, yields=ylds,
                            reuse_conflicts=conflicts, hazards=hazards,
                            wrtdb=plan.wrtdb, readb=plan.readb,
                            watdb=plan.watdb, barrier_hazards=bhaz,
                            barrier_cflow=plan.cflow, guessed_rw=guessed,
                            edit_refusal=self._edit_refusal())
        if keep:
            # a v1 plan cannot honour the kept SETs, which _regen_plan forces after it: refuse
            # (fill_partial's pin-plan rule), never ship a SET the plan did not plan around
            if kpins and plan.cflow != "cfg":
                ks.infeasibilities.append(_sc_infeasibility(
                    "pin-plan", min(kpins), "the barrier engine %r cannot honour the SETs the "
                    "fill keeps on ptxas's index (row %d first)" % (plan.cflow, min(kpins))))
            self._keep_verdict(ks, keep, texts, addrs, metas, plan.wrtdb, plan.readb,
                               plan.watdb, self.arch)
        return ks

    @_in_batch
    def schedule_kernel_diff(self, texts: list, his: list,
                             addrs: Optional[list] = None,
                             want_yield: bool = True,
                             want_barriers: bool = False,
                             primary: str = "risky") -> "ModeDiff":
        """Schedule in risky and conservative and diff them per instruction. The
        modes differ only by the evidence lift, so this is schedule_kernel twice;
        ``primary`` picks ``ModeDiff.schedule``. Needs a conservative Scheduler."""
        self._refuse_if_rs("schedule_kernel_diff")
        if primary not in ("risky", "conservative"):
            raise ValueError("primary must be 'risky' or 'conservative', "
                             "got %r" % (primary,))
        if self.mode != "conservative" or "LIFT_OFF" in self.posture:
            # exact_safe pins the lift off, so both legs would be the same schedule.
            raise ValueError("schedule_kernel_diff needs a conservative-mode "
                             "Scheduler (risky is its lift-off ablation)")
        # Both legs verify: an unverified leg would hand back hazard lists that are
        # empty only because nothing looked.
        with predict_stall.call_policy({"LIFT_OFF": True}):
            ks_risky = self.schedule_kernel(
                texts, his, addrs, want_yield, want_barriers)
        with predict_stall.call_policy({"LIFT_OFF": False}):
            ks_cons = self.schedule_kernel(
                texts, his, addrs, want_yield, want_barriers)
        diffs = []
        for i in range(len(texts)):
            d = InstrModeDiff(
                i=i, text=texts[i],
                risky_stall=ks_risky.stalls[i], cons_stall=ks_cons.stalls[i],
                risky_yield=ks_risky.yields[i], cons_yield=ks_cons.yields[i],
                risky_wait=ks_risky.watdb[i] if ks_risky.watdb else None,
                cons_wait=ks_cons.watdb[i] if ks_cons.watdb else None,
                risky_set=((ks_risky.wrtdb[i], ks_risky.readb[i])
                           if ks_risky.wrtdb else None),
                cons_set=((ks_cons.wrtdb[i], ks_cons.readb[i])
                          if ks_cons.wrtdb else None))
            if (d.risky_stall != d.cons_stall or d.risky_yield != d.cons_yield
                    or d.risky_wait != d.cons_wait or d.risky_set != d.cons_set):
                diffs.append(d)
        return ModeDiff(primary=primary, risky=ks_risky, conservative=ks_cons,
                        diffs=diffs)


    def _solve_impl(self, texts, his, addrs, metas, n, want_yield,
                    verify, iters, fsig=None):
        if predict_stall._call_state().REASONS:
            predict_stall._call_state().REASON_LOG.reset(n)

        # Rows whose yield a cap-hidden need may clear: not an always-issue
        # root (never seen at stall 12+), unless it is an async tensor/TMA op.
        clearable = []
        for t in texts:
            rt = yield_predict.lroot(t)
            clearable.append(rt not in yield_predict.ALWAYS_Y1
                             or rt.startswith(("UTC", "UTMA", "UBLK")))

        def _stall_pass(tbl_, ylds_, short=None):
            his_est = [(h & ~(1 << YIELD_SHIFT))
                       | (ylds_[i] << YIELD_SHIFT)
                       for i, h in enumerate(his)]
            return kernel_predict.predict_kernel(tbl_, addrs, texts,
                                                his_est, cap_short=short)

        def _clear_hidden(tbl_, ylds_, stalls_, short_, rows=None):
            """Clear ``rows``, by default each y=1 row whose need the pass that gave ``stalls_``
            and ``short_`` found hidden past the 11-cycle cap, then pass again and
            clear what that pass finds, until none is left. Clearing a yield is always
            encodable. Returns the last pass's stalls."""
            if rows is None:
                rows = [i for i in short_ if ylds_[i] == 1 and clearable[i]]
            while rows:
                for i in rows:
                    ylds_[i] = 0
                short_ = set()
                stalls_ = _stall_pass(tbl_, ylds_, short_)
                rows = [i for i in short_ if ylds_[i] == 1 and clearable[i]]
            return stalls_

        if not want_yield:
            # The caller's yields, except one hiding a need past the 11-cycle cap.
            ylds = [(h >> YIELD_SHIFT) & 1 for h in his]
            short = set()
            stalls = _stall_pass(self._tbl, ylds, short)
            stalls = _clear_hidden(self._tbl, ylds, stalls, short)
        else:
            # Phase 1: converge with exact tables, seeded y=0 so the y=1 cap
            # cannot clamp a 12-15 need before the yield model sees it.
            ylds = [0] * n
            short = set()
            stalls = _stall_pass(self._tbl_exact, ylds, short)
            for _ in range(max(1, iters)):
                # The yield model was mined on the unrefined classify_cached view.
                new_y = yield_predict.predict_yields(
                    texts, his, stalls, metas, model=self._yield_model,
                    rule=self.yield_rule, arch=self.arch)
                for i in range(n):
                    # Needs beyond the y=1 cap force the yield point.
                    if stalls[i] >= 12 or (i in short and clearable[i]):
                        new_y[i] = 0
                if new_y == ylds:
                    break
                ylds = new_y
                short = set()
                stalls = _stall_pass(self._tbl_exact, ylds, short)



            stalls = _clear_hidden(self._tbl_exact, ylds, stalls, short)

            # Phase 2: one conservative pass at the converged yields, so floor
            # keys see the yield context mining saw.
            def _phase2(ylds_):
                short_ = set()
                st_ = _stall_pass(self._tbl_joint, ylds_, short_)
                flip = [i for i in range(n) if ylds_[i] == 1
                        and (st_[i] >= 12 or (i in short_ and clearable[i]))]
                return _clear_hidden(self._tbl_joint, ylds_, st_, short_, flip)

            if self.mode == "conservative":
                y2 = list(ylds)
                stalls = _phase2(y2)
                ylds = y2
        conflicts = 0
        for i in range(n):
            # DEPBAR's bits 58-61 are not reuse: never force y=1 there.
            ru = yield_predict.reuse_field(
                yield_predict.lroot(texts[i]), his[i])
            if stalls[i] == 0 or stalls[i] >= 12:
                if ylds[i] == 1:
                    ylds[i] = 0
                    conflicts += ru != 0
            elif ru and ylds[i] == 0:
                ylds[i] = 1
        hazards = []
        if verify or (verify is None and self.mode == "conservative"):
            # ``his`` is the solve's coverage context, which verify() would neutralize.
            surface = self._verify_surface(texts, his, stalls, ylds, addrs,
                                           metas=metas, fsig=fsig)
            # Phase 3: a floor needing >11 cycles cannot be met through a y=1
            # slot, so flip yields across each hazard's window (and its route's
            # rows) and rerun; bounded.
            for _ in range(3):
                if not surface or not want_yield or \
                        self.mode != "conservative":
                    break
                flipped = False
                for rec in surface:
                    ci = rec.consumer
                    if ci is None or rec.kind == ldgsts_fill.LDGSTS_FILL:
                        continue  # a missing filler: no yield fixes it
                    rows = list(range(max(0, ci - 6), ci))
                    if rec.route is not None:
                        rows += rec.path
                    for j in rows:
                        if ylds[j] == 1:
                            ylds[j] = 0
                            flipped = True
                if not flipped:
                    break
                short3 = set()
                stalls = _stall_pass(self._tbl_joint, ylds, short3)
                stalls = _clear_hidden(self._tbl_joint, ylds, stalls, short3)
                for i in range(n):
                    if stalls[i] == 0 and ylds[i]:
                        ylds[i] = 0
                surface = self._verify_surface(texts, his, stalls, ylds, addrs,
                                               metas=metas, fsig=fsig)
            hazards = [rec.hazard for rec in surface]
        if predict_stall._call_state().FAST and self.mode == "conservative":
            stalls, hazards = self._fast_lower(texts, his, stalls, ylds, addrs,
                                               metas, fsig, hazards)
        # A need no yield clear may take stays capped at 11: rows before it pay,
        # raise-only, and what none can pay is a hazard. Then the rows of a short
        # TRY_ALLOC drain window take its cycles the same way (law-val D2 on every
        # path), so no guard window shortens. Each pads, re-walks and pads again, as
        # fill_partial's _pad_guards does.
        def walk(*families):
            return _surface.hazard_surface(self, texts, his, addrs, families=families,
                                           stalls=stalls, ylds=ylds, metas=metas, fsig=fsig)
        for family in (_surface.GUARD, _surface.DRAIN):
            for _round in range(GUARD_PAD_ROUNDS):
                recs = walk(family)
                before = (list(stalls), list(ylds))
                for rec in recs:
                    _pad_path(stalls, ylds, rec.path, rec.floor, respect_yield=True)
                if not recs or (list(stalls), list(ylds)) == before:
                    break
        # what no row could carry stays a hazard (verify's drain records were of the rows before)
        hazards = [h for h in hazards if h.kind != tryalloc_drain.ALLOC_DRAIN] + [
            rec.hazard for rec in walk(_surface.GUARD, _surface.DRAIN)]
        if predict_stall._call_state().REASONS:
            _annotate_yield_overrides(stalls, ylds)
        return stalls, ylds, conflicts, hazards

    def _fast_lower(self, texts, his, stalls, ylds, addrs, metas, fsig,
                    hazards):
        """exact_fast: lower throughput-only stalls (fast.py), re-verify floors
        and, on the keep path, scoreboard coverage. Rows around a new hazard are
        restored and the rest re-lowered (bounded); if a hazard remains,
        exact_safe's words ship. Report in ``self.last_fast_report``."""
        from . import fast as _fast
        pipes = silicon_rules.fast_pipes(self.arch)
        rep = {"rows": 0, "cycles": 0, "pipes": sorted(pipes)}
        self.last_fast_report = rep
        if not pipes:
            return stalls, hazards
        if self._floors is None:
            self._floors = getattr(self._tbl, "pair_floors", None)
        if self._floors is None:
            return stalls, hazards
        if fsig is None:
            fsig = [_full_sig(t) for t in texts]
        n = len(texts)
        fkey = lambda h: (h.kind, h.addr, h.producer, h.consumer, h.reg)  # noqa: E731
        bkey = lambda h: (h.rule, h.kind, h.i, h.j, h.reg, h.bar)  # noqa: E731
        before_f = {fkey(h) for h in hazards}
        ictl = [decode_ctrl(h) for h in his]
        has_bar = getattr(self, "_fast_scan_barriers", True) and \
            any(c[2] != 7 or c[3] != 7 or c[4] for c in ictl)
        before_b = None
        frozen = set()
        # The pipe catalog this Scheduler loaded (rule 3b).
        pmap = _fast.load_pipe_map(self.artifacts.pipes_for(self.arch),
                                   self.arch)
        for _round in range(4):
            new, rep = _fast.lower(self._tbl.arch, texts, his, stalls, ylds,
                                   addrs, metas, fsig, self._floors, pipes,
                                   frozen=frozen, pipe_map=pmap)
            rep["pipes"] = sorted(pipes)
            rep["restored"] = len(frozen)
            self.last_fast_report = rep
            low = rep["lowered"]
            if not low:
                return stalls, hazards
            # The context is already neutral; verify() would neutralize it again.
            checked = self._verify_surface(texts, his, new, ylds, addrs, metas=metas,
                                           fsig=fsig)
            h2 = [rec.hazard for rec in checked]
            win, why = [], []
            for rec in checked:
                h, c = rec.hazard, rec.consumer
                if fkey(h) in before_f:
                    continue
                if c is not None and rec.route is not None:
                    # A window on a path the edges shorten includes its route rows.
                    win.extend((r, r) for r in rec.path)
                win.append((0, n) if c is None else (max(0, c - 128), c))
                why.append("floor %s %s->%s @%#x %d<%d" % (
                    h.kind, h.producer, h.consumer, h.addr, h.spacing,
                    h.floor))
            if has_bar:
                if before_b is None:
                    before_b = {bkey(h) for h in self._bhaz_scan(
                        texts, stalls, ylds, addrs=addrs, his=his)}
                for h in self._bhaz_scan(texts, new, ylds, addrs=addrs,
                                         his=his):
                    if bkey(h) in before_b:
                        continue
                    i, j = h.i, h.j
                    ok = isinstance(i, int) and isinstance(j, int) and j <= i
                    win.append((j, i) if ok else (0, n))
                    why.append("barrier %s %s %s->%s" % (h.rule, h.kind, j, i))
            if not win:
                return new, h2
            add = {r for r in low for (a, b) in win if a <= r <= b}
            rep["last_hazards"] = why[:3]
            if not add or add <= frozen:
                break
            frozen |= add
        rep["reverted"] = "; ".join(rep.get("last_hazards") or ["no progress"])
        rep["rows"] = rep["cycles"] = 0
        rep["lowered"] = {}
        self.last_fast_report = rep
        return stalls, hazards

    @_with_posture
    def verify(self, texts: list, his: list, stalls: list, ylds: list,
               addrs: list, metas: Optional[list] = None,
               wrtdb: Optional[list] = None,
               readb: Optional[list] = None,
               watdb: Optional[list] = None,
               fsig: Optional[list] = None,
               reference: Optional[tuple] = None,
               compiled_own: bool = False, own_accepted: Optional[list] = None,
               own_preset: Optional[str] = None,
               compiled_words: Optional[list[int]] = None,
               compiled_cubin: Optional[tuple[bytes, str]] = None,
               *,
               words: Optional[list[int]] = None,
               elf: Optional[bytes] = None,
               reference_words: Optional[list[int]] = None,
               origin: Optional[list] = None) -> list:
        """Floor-check an emitted schedule against the floor model generation
        enforces (the PairFloors chain, so an unmined short pair reports). []
        means no spacing below that model, not a hardware proof. The barrier
        overrides replace the bits decoded from ``his``: pass the generated
        plan, since floors key on coverage. Reference-free Schedulers
        neutralize the inputs first; the solve's own checks call
        ``_verify_surface``, which must not neutralize the plan's bits.
        ``reference``: the pre-edit words, fill_partial's ``reference``; a TRY_ALLOC
        drain window they hold as NVIDIA wrote it is vouched for there and here alike.
        ``compiled_own``: the caller asserts that ``reference`` (or, with no reference,
        ``his`` itself) is the compiled kernel's own words, never inferred. Then, in a
        preset whose ``own_windows`` is on, the verifier records that sit on ptxas's own
        untouched spacing are not returned (compiled_own.py), the pairs it times over a branch
        among them (``routes``, here only); they are appended to
        ``own_accepted`` when the caller passes a list. Without it a reference vouches for
        drain windows only, because preserve's identity tier passes the input itself, which
        may be hand-broken. ``compiled_own`` with no reference vouches for no drain window.
        ``own_preset``: the preset the caller runs, when it shares this Scheduler with its
        engine's own preset; the rule then also runs when that preset's ``own_windows`` is on
        (conservative_edits on the conservative Scheduler, ``_own_windows``).
        ``compiled_words``: the full 128-bit words of an untouched compiled input. With
        ``compiled_own``, exact encoded uniform bank writes can correct the predicate
        dependencies. ``compiled_cubin`` may also supply the original ELF and entry name
        so the verifier can prove an unreachable local helper tail. Supplying an ELF
        requires ``compiled_words``. A call with a separate reference uses the ordinary
        edit path."""
        if compiled_cubin is not None and compiled_words is None:
            raise ValueError("compiled_cubin requires compiled_words")
        if getattr(self, "_rs_enabled", False):
            # The cubin must attest the same snapshot that vouches for the spacing.
            comp_w = rs_backend.checked_words(compiled_words) if compiled_words is not None else None
            w = words if words is not None else comp_w
            if w is None:
                raise RuntimeError(
                    "SASS_SCHED_RS=1 requires 128-bit instruction `words=` (or `compiled_words=`) "
                    "in Scheduler.verify (no Python fallback)"
                )
            if reference is not None and reference_words is None:
                raise RuntimeError(
                    "SASS_SCHED_RS=1 requires `reference_words=` when `reference=` is passed to Scheduler.verify"
                )
            # Rust classifies each row from its words, so a caller's classification would be dropped silently.
            for name, value in (("metas", metas), ("fsig", fsig)):
                if value is not None:
                    raise RuntimeError(f"SASS_SCHED_RS=1 does not support `{name}=` in Scheduler.verify: "
                                       + rs_backend.PYTHON_ROUTE)
            if compiled_cubin is not None:
                cubin_bytes, entry_name = compiled_cubin
                rs_backend.validate_cubin_entry(cubin_bytes, entry_name, comp_w)
                eff_elf = elf if (elf is not None or reference is not None) else cubin_bytes
            else:
                eff_elf = elf
            eff_own_preset = own_preset if own_preset is not None else getattr(self, "_rs_preset", None)
            use_own = bool(compiled_own and self._own_windows(eff_own_preset))
            eff_preset = getattr(self, "_rs_preset", self.mode)
            if use_own and isinstance(own_preset, str):
                try:
                    base_spec = sched_presets.parse(self.variant)
                    asked_spec = sched_presets.parse(own_preset)
                except sched_presets.SchedSpellingError:
                    pass
                else:
                    if not base_spec.preset.own_windows and asked_spec.engine == self.variant and asked_spec.preset.own_windows:
                        eff_preset = asked_spec.preset.name
            base_w = rs_backend.merge_his_onto_words(
                w,
                his,
                texts=texts,
                addrs=addrs,
                reference_free=self.reference_free,
                where="Scheduler.verify",
            )
            ref_w = rs_backend.checked_words(reference_words) if reference_words is not None else None
            if self.reference_free:
                eff_ref = None
                vouch_ta = False
            elif comp_w is not None and ref_w is not None and ref_w != comp_w:
                if reference is not None:
                    raise ValueError("compiled_words and reference_words disagree in Scheduler.verify")
                eff_ref = comp_w if use_own else None
                vouch_ta = False
            elif ref_w is not None:
                eff_ref = ref_w
                # Python vouches a drain window only against a reference (below), never against words alone
                vouch_ta = reference is not None
            elif use_own:
                eff_ref = comp_w if comp_w is not None else base_w
                vouch_ta = False
            else:
                eff_ref = None
                vouch_ta = False
            packed_w = rs_backend.pack_verify_words(
                base_w,
                stalls=stalls,
                ylds=ylds,
                wrtdb=wrtdb,
                readb=readb,
                watdb=watdb,
            )
            eff_origin = rs_backend.resolve_origin(
                len(packed_w),
                origin,
                reference,
                ref_len=(len(eff_ref) if eff_ref is not None else None),
            )
            return rs_backend.verify_words(
                self.arch,
                eff_preset,
                packed_w,
                elf=eff_elf,
                reference=eff_ref,
                origin=eff_origin,
                compiled_own=use_own,
                vouch_tryalloc=vouch_ta,
                own_accepted=own_accepted,
                data_dir=self.artifacts.data_dir,
                bundle=self.artifacts,
                pipe_extrapolation=self.posture.get("PIPE_EXTRAP"),
            )[0]
        if self.variant == hardware_timing.POSTURE:
            self.unsafe.check_law()
        if self.reference_free:
            texts, his = reference_free_inputs(texts, his)
        if len(texts) != len(his) or (addrs is not None and len(addrs) != len(texts)):
            raise ValueError("Scheduler.verify: texts/his/addrs length mismatch")
        illegal = check_verify_fields(his, stalls, ylds, wrtdb, readb, watdb)
        if reference is not None and not self.reference_free:
            check_barrier_indices(reference[1])
        if addrs is not None and compiled_own and self._own_windows(own_preset):
            surface = self._verify_surface(texts, his, stalls, ylds, addrs, metas=metas,
                                           wrtdb=wrtdb, readb=readb, watdb=watdb, fsig=fsig)
            stand, accepted = self._split_own(
                surface, texts, addrs,
                reference if reference is not None else (list(texts), list(his), addrs),
                routes=True)
            if compiled_words is not None and reference is None and metas is None and fsig is None:
                from .predicate_banks import has_candidate
                if has_candidate(self.arch, surface.fsig):
                    stand, accepted = self._check_compiled_predicate_banks(
                        surface, stand, accepted, texts, his, addrs, compiled_words)
                if compiled_cubin is not None and stand:
                    stand, accepted = self._check_compiled_entry(
                        surface, stand, accepted, texts, his, addrs, compiled_words, compiled_cubin)
            if own_accepted is not None:
                own_accepted.extend(accepted)
            hz = [rec.hazard for rec in stand]
        else:
            hz = self._verify_impl(texts, his, stalls, ylds, addrs, metas=metas,
                                   wrtdb=wrtdb, readb=readb, watdb=watdb, fsig=fsig)
        # As in Rust, control legality is independent of any compiled spacing waiver.
        if illegal:
            hz = [Hazard("ControlLegality", addrs[i] if addrs is not None else 16 * i,
                         "", _full_sig(texts[i]), "", 0, 1) for i in illegal] + hz
        if reference is None or self.reference_free or not any(
                h.kind == tryalloc_drain.ALLOC_DRAIN for h in hz):
            return hz
        drains = _surface.hazard_surface(
            self, texts, his, addrs, families=(_surface.DRAIN,), stalls=stalls, ylds=ylds,
            wrtdb=wrtdb, readb=readb, watdb=watdb, metas=metas, fsig=fsig)
        wr, rd, wt = ([c[k] for c in drains.ctrls] for k in (2, 3, 4))
        # a window only the reach rule stands against is kept at NVIDIA's spacing, as a fill
        # with every row pinned keeps it (rule (b)), so it is no hazard here either
        left = self._drain_unvouched(texts, his, addrs, stalls, ylds, wr, rd, wt, drains.metas,
                                     drains.fsig, reference, drains, kept=[])
        return [h for h in hz if h.kind != tryalloc_drain.ALLOC_DRAIN] + [
            rec.hazard for rec, _x in left]

    @_with_posture
    def _verify_impl(self, texts: list, his: list, stalls: list,
                     ylds: list, addrs: list, metas: Optional[list] = None,
                     wrtdb: Optional[list] = None,
                     readb: Optional[list] = None,
                     watdb: Optional[list] = None,
                     fsig: Optional[list] = None,
                     routes: Optional[list] = None, *, rows_checked: bool = False,
                     decoded_ctrls: Optional[list] = None) -> list:
        """``verify`` without reference-free neutralization, for the solve's own
        checks. ``routes`` receives each hazard's (producer row, path route).
        ``rows_checked`` reuses metas already refined after the global guessed-row check.
        """
        checked = self._verify_surface(texts, his, stalls, ylds, addrs, metas=metas,
                                       wrtdb=wrtdb, readb=readb, watdb=watdb, fsig=fsig,
                                       rows_checked=rows_checked, decoded_ctrls=decoded_ctrls)
        if routes is not None:
            routes.extend((rec.producer, rec.route) for rec in checked)
        return [rec.hazard for rec in checked]

    def _verify_surface(self, texts, his, stalls, ylds, addrs, metas=None, wrtdb=None,
                        readb=None, watdb=None, fsig=None, *, rows_checked=False, decoded_ctrls=None):
        "The verifier's part of the hazard surface: verify_kernel's walk on the floor chain\n        ``_verify_chain`` builds, then the TRY_ALLOC drain (law-val D2 on every path),\n        both on the tables' arch spelling."
        if not rows_checked:
            analyze_deps.refuse_guessed_rw(texts, arch=self.arch)
        ctrls = _surface.controls(his, stalls, ylds, wrtdb, readb, watdb, decoded=decoded_ctrls)
        return _surface.hazard_surface(
            self, texts, his, addrs, families=(_surface.VERIFY, _surface.DRAIN), stalls=stalls,
            ylds=ylds, wrtdb=wrtdb, readb=readb, watdb=watdb, metas=metas, fsig=fsig,
            arch=self._tbl.arch, ctrls=ctrls, rows_checked=rows_checked)

    def _verify_chain(self):
        """The floor chain ``_verify_impl`` uses, built from the bundle when the Tables have none."""
        if self._floors is None:
            self._floors = getattr(self._tbl, "pair_floors", None)
        if self._floors is None:
            if predict_stall.SAFEFIX:
                self._floors = predict_stall._pair_floors_cached(
                    self.artifacts.floors_full, self.artifacts.floors_strict,
                    self.artifacts.floors_calib)
            else:
                self._floors = artifact_io.load_pickle(
                    self.artifacts.floors_full
                )
        return self._floors

    @_with_posture
    def hazard_surface(self, texts, his, addrs=None, *, rows=None, **kw):
        """Every spacing record of the words as they stand, each with the rows that time it and
        their unit (``sass_sched/surface.py``, T1). ``rows`` keeps the records whose path crosses
        one of them. It walks on the tables' arch spelling, as ``verify`` does, so an engine built
        with a compatibility alias (``sm_120``) checks what its canonical arch checks. A guessed R/W
        rule refuses, as ``verify`` does."""
        self._refuse_if_rs("hazard_surface")
        analyze_deps.refuse_guessed_rw(texts, arch=self.arch)
        kw.setdefault("arch", self._tbl.arch)
        return _surface.hazard_surface(self, texts, his, addrs, rows=rows, **kw)

    @_with_posture
    def spacing_records(self, texts, his, addrs=None):
        """``hazard_surface``'s records in the lists sass_sched/junction.py reads, until it reads
        the surface itself: the verifier's hazards and their (producer row, route), then the guard,
        opaque law and law window records as their walks made them."""
        self._refuse_if_rs("spacing_records")
        checked = self._verify_surface(texts, his, None, None, addrs)
        rest = _surface.hazard_surface(
            self, texts, his, addrs, families=(_surface.GUARD, _surface.OPAQUE, _surface.LAW),
            metas=checked.metas, fsig=checked.fsig)

        def raws(family):
            return [rec.raw for rec in rest if rec.family == family]
        return dict(metas=checked.metas, hazards=[rec.hazard for rec in checked],
                    routes=[(rec.producer, rec.route) for rec in checked],
                    guards=raws(_surface.GUARD), opaque=raws(_surface.OPAQUE),
                    laws=raws(_surface.LAW))

    _law_ctrls = staticmethod(_surface.controls)

    def _raise_opaque_law(self, texts, metas, his, stalls, ylds, fsig, addrs,
                          wrtdb=None, readb=None, watdb=None):
        """A law window still open at a row the verifier does not walk past (a
        CALL, RET, unresolved transfer) takes cycles on the rows before that row,
        raise-only, in every mode. Returns the windows still short as ``raw-law``
        hazards."""
        recs = []
        for _round in range(3):
            recs = _surface.hazard_surface(
                self, texts, his, addrs, families=(_surface.OPAQUE,), stalls=stalls, ylds=ylds,
                wrtdb=wrtdb, readb=readb, watdb=watdb, metas=metas, fsig=fsig)
            moved = False
            for rec in recs:
                if rec.path:    # the straight rows up to the opaque row
                    moved |= _pad_range(stalls, ylds, rec.path[0], rec.path[-1] + 1,
                                        floor=rec.floor)
            if not moved:
                break
        return [rec.hazard for rec in recs]

    def _law_window_hazards(self, texts, metas, his, stalls, ylds, fsig, addrs,
                            wrtdb=None, readb=None, watdb=None):
        """Law windows the schedule leaves short, as ``raw-law`` /
        ``waw-law`` hazards; conservative mode's verify reports them itself."""
        if self.mode == "conservative":
            return []
        return [rec.hazard for rec in _surface.hazard_surface(
            self, texts, his, addrs, families=(_surface.LAW,), stalls=stalls, ylds=ylds,
            wrtdb=wrtdb, readb=readb, watdb=watdb, metas=metas, fsig=fsig)]

    def _ldgsts_fill(self):
        """Whether verifies run the LDGSTS fill rule (on for an object built without __init__)."""
        return not getattr(self, "allow_unfilled_ldgsts", False)

    def _bhaz_scan(self, texts, stalls, ylds, wrtdb=None, readb=None,
                   watdb=None, *, addrs, his=None, info=True, cfg=True,
                   blocking=True, calls=None):
        """The one shape of every scoreboard-coverage walk here: strict_bb (our
        own cross-block records stay blocking), real ``addrs``, and strict=True,
        since everything this file blesses is generated, foreign or partially
        filled; a pinned NVIDIA row relying on a forbidden cover refuses and the
        caller falls back. ``his`` supplies the barrier fields; ``blocking=False``
        returns every record; ``calls``: verify_barriers' (the producers pending at each X3
        call-unresolved)."""
        if his is not None:
            ictl = [decode_ctrl(h) for h in his]
            wrtdb = [c[2] for c in ictl]
            readb = [c[3] for c in ictl]
            watdb = [c[4] for c in ictl]
        haz = _vbar.verify_barriers(
            texts, None, stalls=stalls, ylds=ylds, wrtdb=wrtdb,
            readb=readb, watdb=watdb, arch=self.arch, info=info,
            addrs=addrs, strict_bb=True, cfg=cfg, strict=True, calls=calls)
        return _vbar.blocking(haz) if blocking else haz

    @_with_posture
    def verify_barriers(self, texts: list, his: list,
                        addrs: Optional[list] = None, calls: Optional[dict] = None,
                        *,
                        words: Optional[list[int]] = None,
                        elf: Optional[bytes] = None) -> list:
        """Blocking ``verify_barriers.Hazard`` records of the words as written,
        under the posture of every emission gate here. fill_partial checks its
        plan, whose waits are add-only, so a wait the words lack never shows
        there; a caller shipping the words as given checks them here.
        Nothing is neutralized. ``calls`` (a dict) gets {CALL row: {(producer row,
        scoreboard or -1)}} for each X3 call-unresolved."""
        if getattr(self, "_rs_enabled", False):
            if words is None:
                raise RuntimeError(
                    "SASS_SCHED_RS=1 requires 128-bit instruction `words=` in Scheduler.verify_barriers "
                    "(no Python fallback)"
                )
            merged_w = rs_backend.merge_his_onto_words(
                words,
                his,
                texts=texts,
                addrs=addrs,
                reference_free=False,
                where="Scheduler.verify_barriers",
            )
            return rs_backend.verify_words(
                self.arch,
                getattr(self, "_rs_preset", self.mode),
                merged_w,
                elf=elf,
                calls=calls,
                # Match Python Scheduler.verify_barriers (which calls analyze_deps.refuse_guessed_rw).
                raise_on_guessed_rw=True,
                data_dir=self.artifacts.data_dir,
                bundle=self.artifacts,
                pipe_extrapolation=self.posture.get("PIPE_EXTRAP"),
            )[1]
        n = len(texts)
        if len(his) != n:
            raise ValueError("texts/his length mismatch")
        check_barrier_indices(his)
        if addrs is None:
            addrs = [16 * i for i in range(n)]
        analyze_deps.refuse_guessed_rw(texts, arch=self.arch)
        ctl = [decode_ctrl(h) for h in his]
        return _vbar.blocking(self._bhaz_scan(
            texts, [c[0] for c in ctl], [c[1] for c in ctl], addrs=addrs,
            his=his, info=True, blocking=False, calls=calls))

    @_with_posture
    def refill_losses(self, texts: list, before: list, after: list, addrs: list) -> list:
        """The barriers of ``before`` that ``after``, a refill of the same rows by another planner, lost although no
        verifier asks for them (wait_keep.refill_losses). ``before`` holds ptxas's own words."""
        self._refuse_if_rs("refill_losses")
        from . import wait_keep as _keep
        for his in (before, after):
            if len(his) != len(texts):
                raise ValueError("texts/his length mismatch")
            check_barrier_indices(his)
        analyze_deps.refuse_guessed_rw(texts, arch=self.arch)
        metas = [classify_cached(t) for t in texts]
        return _keep.refill_losses(list(texts), list(addrs), metas, list(before), list(after), self.arch)


def _hidden_desc_arch(arch) -> bool:
    """regflow.program.is_hidden_desc_arch from analyze_deps' table, without importing regflow, which
    reads its certified roots when imported (progpatch's gate binds every file a run opens)."""
    return bool(arch) and str(arch).rstrip("a") in analyze_deps._HIDDEN_DESC_BASES


def name_hidden_desc(arch, texts, encodings):
    """``texts`` as the scheduler must read them: on sm_80/86/87/89 each row whose word reads a hidden
    descriptor pair spells it ``desc[URk]`` (regflow.program.name_hidden_desc, the one rule),
    and elsewhere the texts unchanged. It is here so that a caller reaching the scheduler through
    sass_sched names the pairs through it too: the solver twin's closure stops at sass_sched, and
    other units import only this surface."""
    if not _hidden_desc_arch(arch):
        return list(texts)
    from regflow.program import name_hidden_desc as rule
    return rule(arch, texts, encodings)


def named_kernel_texts(kernel: dict) -> list:
    """A parse_cubin kernel's texts as the scheduler must read them: name_hidden_desc on its own
    words (``los`` and ``his``)."""
    if not _hidden_desc_arch(kernel.get("arch")):
        return list(kernel["texts"])
    from regflow.program import kernel_encodings
    return name_hidden_desc(kernel.get("arch"), kernel["texts"], kernel_encodings(kernel))


def export_pred_floors_table(sched: Scheduler):
    """Return the joint prediction-floor table when present, else the primary table, for Rust bundle export."""
    return getattr(sched, "_tbl_joint", None) or sched._tbl


def fill_cubin(cubin_in: str, cubin_out: Optional[str] = None,
               mode: str = DEFAULT_PRESET, want_yield: bool = True,
               want_barriers: bool = False, strip_barriers: bool = False,
               fail_on_hazard: bool = True,
               artifacts: Optional[ArtifactBundle] = None,
               barrier_flavor: Optional[str] = None,
               reference_free: Optional[bool] = None) -> FillReport:
    """Regenerate stall+yield (and barriers with ``want_barriers``) for every
    kernel of a cubin, optionally writing a patched copy. Needs ``cuobjdump``
    (``extract_dataset.CUOBJDUMP``: ``$CUOBJDUMP``, else ``rsi_core.toolkit.cuda_tool``'s order).

    ``strip_barriers`` drops the input's barrier bits first, proving the output
    never leans on them, except the ones a wait of ptxas's relies on for an
    ordering no checked dependency explains: those keep ptxas's index
    (sass_sched.wait_keep), read from the unstripped words. By default (nvidia_mimicry, neither flag) each kernel
    rides NVIDIA's scoreboard plan, and only a refusal solely of the S4
    war-nosb / S5 missing-readb classes regenerates it; ``ladder_fallbacks``
    keeps that refusal and ``barrier_flavors`` the winner. ``barrier_flavor``
    pins the policy ('keep' or 'regen'). ``reference_free`` (None follows
    ``SASS_SCHED_REFERENCE_FREE``) generates everything from scratch. With
    ``fail_on_hazard`` any hazard raises RuntimeError and nothing is written.
    ``mode`` is a preset spelling (rsi_core.sched_presets; an old name runs as its new one).

    Under ``SASS_SCHED_RS=1`` Rust's scheduler runs first. When it refuses a schedule (hazards, or an
    infeasibility it names; with ``fail_on_hazard=False`` too), the whole call reruns here on Python's
    scheduler, as with the switch off, and says so (``rs_backend.rerun_in_python``). Any other Rust error,
    and a refusal with a record that is no scheduling refusal (``rs_backend.not_scheduling``), stays
    fail-closed. A call Rust has no twin for (``rs_backend.fill_no_twin``: ``want_yield=False``, or a
    preset with an option) runs here from the start, counted and named the same way.
    """
    rust = rs_backend.enabled()
    no_twin = rs_backend.fill_no_twin(mode, want_yield, reference_free) if rust else None
    if rust and no_twin is None:
        try:
            return rs_backend.fill_cubin(
                cubin_in,
                cubin_out,
                mode=mode,
                want_yield=want_yield,
                want_barriers=want_barriers,
                strip_barriers=strip_barriers,
                fail_on_hazard=fail_on_hazard,
                artifacts=artifacts,
                barrier_flavor=barrier_flavor,
                reference_free=reference_free,
            )
        except rs_backend.RustRefusal as refusal:
            preset = sched_presets.parse(mode, where="fill_cubin").spelling
            rs_backend.rerun_in_python("fill_cubin", refusal.arch, preset, refusal.classes, refusal.not_scheduling)
    import extract_dataset
    from fill_stalls import elf_text_sections

    spec = sched_presets.parse(mode, where="fill_cubin")
    mode = spec.engine
    if mode == unsafe_rows.POSTURE:
        # Its words must carry the below_contract label, which only the inline-SASS path writes.
        raise ValueError("fill_cubin refuses %r: it is an inline-SASS block option only "
                         "(sched(%s)), whose build carries the below_contract label"
                         % (spec.alias or spec.spelling, spec.spelling))
    if spec.lowerings and cubin_out:


        raise ValueError("fill_cubin will not write %r: some of its reads sit below NVIDIA's "
                         "contract, and such words need a label saying they are not guaranteed "
                         "(below_contract), which a bare cubin cannot carry. Run without "
                         "cubin_out for a report, or schedule with Scheduler(arch, %r) and "
                         "validate the kernel under stress." % (spec.spelling, mode))
    if strip_barriers and cubin_out and not want_barriers:
        raise RuntimeError("refusing to write a cubin with stripped "
                           "barriers and no regeneration "
                           "(want_barriers=False)")
    # every preset but exact and nocap verifies its own words like conservative (they run on its
    # machinery); nocap drops the estimate floor, so it writes only as an experiment, as before
    verified = spec.preset.base != "raw" and spec.preset.estimates
    if cubin_out and not verified and \
            os.environ.get("SASS_SCHED_WRITE_EXACT") != "1":



        raise RuntimeError(
            "refusing to WRITE a non-conservative schedule: mode="
            f"{mode!r} predictions are unverified and measured unsafe on "
            "silicon (analysis/stall_fuzz). Set SASS_SCHED_WRITE_EXACT=1 "
            "if you are deliberately writing an experiment cubin.")
    bundle = artifacts or ArtifactBundle()
    _, kernels, err = extract_dataset.parse_cubin(cubin_in)
    if err:
        raise RuntimeError(f"disassembly failed: {err}")
    if no_twin is not None and kernels:
        rs_backend.python_from_the_start("fill_cubin", kernels[0]["arch"], spec.spelling, no_twin)
    # On sm_80/86/87/89 a global-memory word reads a descriptor pair its text never prints: name it
    # from the words, else the schedule misses that read
    for k in kernels:
        k["texts"] = named_kernel_texts(k)

    # An explicit flavor request bypasses the ladder; reference-free has none.
    import fill_ctrl as _fc
    rf = (reference_free_default() if reference_free is None
          else bool(reference_free))
    if rf:
        if barrier_flavor is not None:
            raise RuntimeError(
                f"barrier_flavor={barrier_flavor!r} conflicts with "
                f"reference_free: the flavors other than regeneration read "
                f"the input's barrier plan")
        want_barriers = True
        want_yield = True
    # NVIDIA's barrier plan first, then the ladder's fallbacks, for every preset that keeps
    # NVIDIA's contract (the default included); a lowering or a finish keeps the plan as is
    use_ladder = (verified and not spec.lowerings and spec.preset.finish == "none"
                  and not want_barriers and not strip_barriers)
    policy = _fc.barrier_policy(barrier_flavor) if use_ladder else None
    if not use_ladder and barrier_flavor is not None:
        raise RuntimeError(
            f"barrier_flavor={barrier_flavor!r} conflicts with an explicit "
            f"flavor request (mode={mode!r}, want_barriers={want_barriers}, "
            f"strip_barriers={strip_barriers}) — the ladder only chooses "
            f"when the caller has not")

    scheds = {}
    results = {}
    st_n = st_eq = st_under = y_eq = 0
    hazards = []
    bhazards = []
    flavors = {}
    fallbacks = {}
    guessed_rw = {}
    for k in kernels:
        ptxas = None
        if strip_barriers:
            ptxas = (list(k["texts"]), list(k["his"]), list(k["addrs"]),
                     list(range(len(k["texts"]))))
            k["his"] = [strip_barrier_bits(h, t) for h, t in zip(k["his"], k["texts"])]
        key = (k["arch"], mode)
        if key not in scheds:
            # Python's scheduler: under SASS_SCHED_RS=1 this body runs only a Rust refusal or a no-twin call
            scheds[key] = Scheduler(k["arch"], mode, bundle,
                                    reference_free=rf, python=True)
        if use_ladder:
            fl = _fc.schedule_barrier_flavor(
                scheds[key], k["texts"], k["his"], k["addrs"],
                want_yield=want_yield, policy=policy, name=k["name"], ptxas=ptxas)
            ks = fl.schedule
            flavors[k["name"]] = fl.flavor
            if fl.fell_back:
                fallbacks[k["name"]] = list(fl.keep_refusals)
                floor_shards.diagnostic_write((f"sass_sched: {fl.note(k['name'])}") + "\n")
        else:
            ks = scheds[key].schedule_kernel(k["texts"], k["his"], k["addrs"],
                                             want_yield=want_yield,
                                             want_barriers=want_barriers, ptxas=ptxas)
            flavors[k["name"]] = (
                _fc.FLAVOR_REFFREE if rf else
                _fc.FLAVOR_REGEN if want_barriers else
                # Stripped without regeneration is not 'keep' (and cannot write output).
                _fc.FLAVOR_STRIPPED if strip_barriers else _fc.FLAVOR_KEEP)
        results[k["name"]] = ks
        if ks.guessed_rw:
            guessed_rw[k["name"]] = list(ks.guessed_rw)
            floor_shards.diagnostic_write((f"sass_sched: {k['name']}: scheduled on a GUESSED R/W "
                  f"model for {ks.guessed_rw} (SASS_RW_ALLOW_GUESS=1); "
                  f"the output is marked guessed-rw") + "\n")
        if cubin_out and not verified:





            sch = scheds[key]
            ks.hazards.extend(sch.verify(
                k["texts"], k["his"], ks.stalls, ks.yields, k["addrs"],
                wrtdb=ks.wrtdb, readb=ks.readb, watdb=ks.watdb))
            if not want_barriers:
                ks.barrier_hazards.extend(sch._bhaz_scan(
                    k["texts"], ks.stalls, ks.yields,
                    addrs=k["addrs"], his=k["his"]))
        hazards.extend(ks.hazards)
        bhazards.extend(ks.barrier_hazards)
        for i, hi in enumerate(k["his"]):
            st_n += 1
            st_eq += ks.stalls[i] == (hi >> STALL_SHIFT) & STALL_MASK
            st_under += ks.stalls[i] < (hi >> STALL_SHIFT) & STALL_MASK
            y_eq += ks.yields[i] == (hi >> YIELD_SHIFT) & 1

    # an infeasibility is the scheduler's own refusal (a pin it cannot keep, or a wait_keep
    # ordering), so it refuses like a hazard
    infeasible = [(k["name"], x) for k in kernels for x in results[k["name"]].infeasibilities]
    if (hazards or bhazards or infeasible) and fail_on_hazard:
        first = hazards[0] if hazards else bhazards[0] if bhazards else infeasible[0]
        raise RuntimeError(
            f"fail-closed: {len(hazards)} stall + {len(bhazards)} "
            f"barrier hazard sites"
            + (f" and {len(infeasible)} infeasibilities" if infeasible else "")
            + f", refusing to write output (first: {first})"
            + (f" [barrier policy {policy}, flavors "
               f"{sorted(set(flavors.values()))}, ladder fallbacks "
               f"{len(fallbacks)}]" if use_ladder else ""))

    n_patched = 0
    if cubin_out:
        # Every kernel's words are audited and packed before a byte lands, then written to a
        # temporary file beside cubin_out and renamed over it: a refusal (an illegal encoding, a
        # suspended arch) leaves no output, and an existing cubin_out untouched.
        by_name = {name: (off, size)
                   for name, off, size in elf_text_sections(cubin_in)}
        patches = []
        for k in kernels:
            ks = results[k["name"]]
            _fc.assert_legal_encoding(k["texts"], ks.stalls, ks.yields,
                                      where=k["name"], addrs=k["addrs"])
            if k["name"] not in by_name:
                continue
            off, _ = by_name[k["name"]]
            # fail_on_hazard=False is the caller's consent to write the reported hazards.
            new_his = ks.packed_his(k["his"], allow_hazards=not fail_on_hazard)
            patches += [(off + addr + 8, h) for addr, h in zip(k["addrs"], new_his)]
        # The words reach cubin_out by one rename, so a refusal or a crash leaves it as it was.
        # A symbolic link keeps pointing where it did (its target is replaced), and the file
        # keeps its mode, or takes a new file's under the umask (the mode 0o666 asks for).
        # The cubin is rebuilt by a rerun, so it is not fsynced.
        dest = os.path.realpath(cubin_out)
        keep = os.stat(dest).st_mode & 0o7777 if os.path.exists(dest) else None
        with atomic_open(dest, mode=keep, fsync=False) as f:
            with open(cubin_in, "rb") as src:
                shutil.copyfileobj(src, f)
            for pos, h in patches:
                f.seek(pos)
                f.write(struct.pack("<Q", h))
        n_patched = len(patches)

    return FillReport(
        kernels=results, n_instructions=st_n, n_patched=n_patched,
        hazards=hazards, barrier_hazards=bhazards,
        stall_exact=st_eq / max(st_n, 1),
        stall_under=st_under / max(st_n, 1),
        yield_match=y_eq / max(st_n, 1),
        barrier_flavors=flavors, ladder_fallbacks=fallbacks,
        barrier_policy=policy, guessed_rw=guessed_rw)
