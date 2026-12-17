"""POST /api/inline_sass: patch a live artifact's ``__sass__`` blocks into its compiled cubin
(docs/INLINE_SASS_CONTRACT.md §10).

The op is a pipeline: validate the request, snapshot the base cubin, bind the snapshot to the
manifests its build stored, run the engine, and hand an accepted result to inline_sass_apply,
which activates it. ``verify`` defaults to ``deferred``: the byte-verify and oracle gate run on a
background thread after the reply.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import tempfile
import time
import traceback
from dataclasses import dataclass
from typing import Optional, Tuple, Union

from rsi_core.sched_presets import SchedSpellingError

from .. import stages
from ..inline_sass.syntax import SCHED_MODES, line_span, sched_spelling
from ..sasspatch import sha256_bytes
from ..splitter import logical_line_numbers
from ..vsass import SCRATCH_SYNTAX
from . import sched_setting, textedit
from .inline_sass_apply import (INLINE_SASS_SUBDIR, ApplyInputs, BaseSnapshot, apply_patch,
                                bind_report, noted_verdict, unverified_guidance)
from ..inline_sass_bg import op_bracket
from .patches import _find_cubin, _generation, _load_patches, _no_cubin_refusal
from .inline_sass_build import INLINE_SASS_STORE_SCHEMA, inline_sass_manifest_path
from .validate import _OpConfig, _artifact_dir, _artifact_subdir, _ms, _req_name, unknown_keys

Reply = Tuple[int, dict]


# Everything else is refused, so a typo'd ``dry_urn`` never turns a preview into an apply.
_TOP_VOCAB = frozenset({"name", "function", "mode", "dry_run", "run", "verify", "sb_scope", "on_pressure",
                        "pred_live_out", "force", "spans", "pin_words", "expect"})

# A predicate the marker loop writes and regflow calls live after it: "warn" patches and says so,
# "refuse" stops. A predicate cannot be bound as out/inout, so "refuse" has no fix to offer.
_PRED_LIVE_OUT = ("warn", "refuse")

# "inline" gates before the reply; "deferred" (the default without a run) gates on the idle-gated
# background tail; "parallel" (the editor's armed run) starts the verdict the moment the bytes are
# final, beside the run, and a run whose bytes the gate rejects is visibly invalidated.
_VERIFY_MODES = ("inline", "deferred", "parallel")

# Whose control words the patch may regenerate (docs/INLINE_SASS_CONTRACT.md D24): only the
# patched rows, the whole kernel's scoreboard SETs, or its stalls too.
_SB_SCOPES = ("block", "program", "program+stalls")

# For an agent whose real goal may be timing, after a REFUSED_SCHED or REFUSED_MATCH, which only a
# source with blocks meets: the source-level probe needs no SASS verifier on a source without
# blocks, but builds the blocks a source keeps through inline SASS (D16), where the same refusal
# can come back. It may refuse __trace__ calls as well (ktime_probe_source).
PROBE_POINTER = ('source-level timing without the SASS verifier: ktime {capture_mode: "probe"} '
                 'on the source without its __sass__ blocks (with them, probe builds them through '
                 'inline SASS and may meet this refusal again; it may also refuse __trace__ calls)')

# A SIGKILLed op never runs its finally; another serve's op may hold its files for a whole timeout.
_STALE_AFTER_S = 86400


def inline_sass_caps() -> dict:
    """The /api/status capability block: a cheap import probe, never the heavy engine."""
    try:
        from ..inline_sass import errors as _er      # noqa: F401
        from ..inline_sass import manifest as _mf    # noqa: F401
    except Exception as e:
        return {"available": False,
                "why": (f"the inline_sass engine package is not importable: {type(e).__name__}: {e}")}
    # run_parallel False: the page sends the patch alone and its armed Run follows the reply, so the panes
    # paint when the patch lands and never wait for a GPU run or the reference twin it waits for (the maintainer 10-31:
    # a Build's inline SASS leg took 5.2 s, of which the patch was 0.25 s). A request's own `run` still rides.
    return {"available": True, "why": "", "run_parallel": False,
            # the scratch syntax version, seen before an agent's first call
            "scratch_syntax": SCRATCH_SYNTAX}


def _engine_patch(cfg: _OpConfig, *, cubin_path: str, manifests: list,
                  arch: str, mode: str, mode_level=None, functions: Optional[list] = None,
                  dry_run: bool = False, workdir: Optional[str] = None,
                  line_translation: Optional[dict] = None,
                  verify: str = "inline", sb_scope: str = "block",
                  on_pressure: str = "auto",
                  pred_live_out: str = "warn", force: bool = False, sass_values: Optional[dict] = None):
    """The engine seam: match -> bind -> patch on an already-compiled cubin.

    The driver is imported lazily, so the op imports and tests (which patch this seam) with no
    engine present. Returns an ``InlineSassResult``-shaped object (docs/INLINE_SASS_CONTRACT.md §9);
    with ``dry_run`` the driver stops after bind and ``cubin_b`` is None. ``mode`` is the preset the op
    resolved, and ``mode_level`` (``inline_sass.modes.ModeLevel``) the level it came from.
    """
    from ..inline_sass import driver as _drv
    return _drv.match_and_patch(cubin_path, manifests=manifests, arch=arch,
                                mode=mode, mode_level=mode_level, functions=functions,
                                dry_run=dry_run, workdir=workdir,
                                keep=bool(workdir),  # serve owns tail cleanup
                                line_translation=line_translation,
                                verify=verify, sb_scope=sb_scope,
                                on_pressure=on_pressure,
                                pred_live_out=pred_live_out, force=force,
                                sass_values=sass_values)


def _apply_engine_patch(cfg: _OpConfig, **kw):
    """:func:`_engine_patch` for an apply: an activated patch is frozen as a version next (_VersionFreeze),
    whose liveness listing of the patched bytes starts beside the apply's oracle gate, which runs its other
    listing. A sweep's variant is never frozen, so it calls the seam alone.

    An inline-verified apply leaves its report-only mode diff to the background tail after the reply
    (inline_sass_apply._start_mode_diff_tail), as a deferred one does; ``KSCOPE_MODE_DIFF_INLINE=1`` keeps
    it before the reply, as before 2026-11-28."""
    from ..inline_sass import patch as _patch
    from ..inline_sass.mode_diff import after_reply
    from .edit import snapshot_warms
    later = kw.get("verify") == "inline" and os.environ.get("KSCOPE_MODE_DIFF_INLINE") != "1"
    with _patch.beside_apply(*snapshot_warms()), (after_reply() if later else contextlib.nullcontext()):
        return _engine_patch(cfg, **kw)


def engine_call(call):
    """``call()``, the engine's work for one patch, -> ``(its result, None)``, or ``(None, words)`` when it
    raised: an environment failure, not an engine refusal, which each caller answers in its own form. A
    MemoryError is never masked."""
    try:
        return call(), None
    except MemoryError:
        raise
    except Exception as e:
        traceback.print_exc()
        return None, f"{type(e).__name__}: {e}"


@dataclass(frozen=True)
class EngineSettings:
    """What an apply asked the engine for besides its values, which its history entry keeps and a sweep's
    variant of it patches with again (docs/PLAN_DEFINES.md §5.2)."""
    mode: str
    functions: Optional[list]
    sb_scope: str = "block"
    on_pressure: str = "auto"
    pred_live_out: str = "warn"

    @classmethod
    def of_entry(cls, rec: dict) -> "EngineSettings":
        """The settings an inline SASS history entry recorded; an entry written before it kept
        ``on_pressure`` and ``pred_live_out`` had the engine's defaults, which it then did not write."""
        return cls(mode=rec.get("mode"), functions=[rec["function"]] if rec.get("function") else None,
                   sb_scope=(rec.get("sched") or {}).get("sb_scope") or "block",
                   on_pressure=rec.get("on_pressure") or "auto", pred_live_out=rec.get("pred_live_out") or "warn")

    def entry(self) -> dict:
        """The keys a history entry keeps beyond ``mode``, ``function`` and ``sched``: a setting only when
        it is not the engine's default, so an apply with the defaults writes the entry it always did."""
        return {k: v for k, v, default in (("on_pressure", self.on_pressure, "auto"),
                                            ("pred_live_out", self.pred_live_out, "warn")) if v != default}

    def engine_args(self) -> dict:
        return {"mode": self.mode, "functions": self.functions, "sb_scope": self.sb_scope,
                "on_pressure": self.on_pressure, "pred_live_out": self.pred_live_out}


# ── the request ──────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class InlineSassRequest:
    name: str
    function: Optional[str]
    mode: Optional[str]          # as the request wrote it; None: the serve's global level decides
    sb_scope: str
    on_pressure: str
    pred_live_out: str
    dry_run: bool
    force: Union[bool, str]      # True, or the base_sha256 of the refusal it overrides
    run: Optional[dict]          # the sassrun launch vocabulary for a run of the patched bytes
    verify: str                  # what the engine stages: "inline" or "deferred"
    verify_now: bool             # "parallel": the deferred verdict starts at the fork
    spans: bool
    expect: Optional[dict]       # the working state the patch is for (checkout's token); a dry run needs none
    pin_words: Union[bool, str] = False


def _request_error(body: dict) -> Optional[Tuple[str, bool]]:
    """The first bad key, in the order a request is judged -> ``(why, whether the refusal names the
    artifact)``, or None."""
    function, run = body.get("function"), body.get("run")
    if function is not None and (not isinstance(function, str) or not function):
        return ("'function' must be a non-empty string (a SASS kernel symbol to restrict "
                "patching to) or absent (all instances)"), True
    if isinstance(function, str) and function:
        from .validate import _symbol_error
        err = _symbol_error(function)
        if err is not None:
            return err, True
    mode = body.get("mode")
    if mode is not None:
        # a preset without a lowering (old names too): a lowering is each block's own sched(...)
        try:
            if not isinstance(mode, str):
                raise SchedSpellingError(f"'mode' must be a string, not {type(mode).__name__}")
            sched_spelling(mode, allowed=SCHED_MODES, where="'mode'")
        except SchedSpellingError as e:
            return (f"{e}. Leave 'mode' out for the serve's setting (settings sched_default). ultra/risky "
                    "are import-time env postures of the conservative bundle, research options refused "
                    "by name (help {topic: \"keys\", tool: \"inline_sass\"})"), True
    # auto raises the register count only when strict cannot place the scratch; strict holds a
    # kernel's occupancy fixed
    if body.get("on_pressure", "auto") not in ("auto", "strict", "grow"):
        return ("'on_pressure' must be 'auto' (try strict, then raise the register count), "
                "'strict' (never raise it) or 'grow'"), False
    if body.get("pred_live_out", "warn") not in _PRED_LIVE_OUT:
        return ("'pred_live_out' must be 'warn' (default: a predicate the marker loop writes that "
                "regflow calls live after it is reported, and the patch lands) or 'refuse' (stop "
                "instead). A predicate cannot be bound as out/inout, so 'refuse' has no fix to offer "
                "-- it is the strict posture, not the actionable one"), True
    if body.get("sb_scope", "block") not in _SB_SCOPES:
        return (f"'sb_scope' must be one of {'|'.join(_SB_SCOPES)} — it picks WHOSE control words "
                "the scheduler may regenerate: 'block' only the patched rows (default), 'program' the "
                "scoreboard SETs of the whole kernel, 'program+stalls' the stalls too. A control span "
                "you wrote by hand is pinned in every scope (help {topic: \"keys\", tool: "
                "\"inline_sass\"})"), True
    if not isinstance(body.get("dry_run", False), bool):
        return "'dry_run' must be a boolean (true stops after bind and writes nothing)", True
    # force (docs/INLINE_SASS.md §20) builds past the engine's forceable refusals and marks the
    # result unverified. The editor sends the refusal's base_sha256, so a rebuild between the
    # refusal and the click is never forced.
    force = body.get("force", False)
    if not (isinstance(force, bool) or (isinstance(force, str) and re.fullmatch(r"[0-9a-f]{64}", force))):
        return ("'force' must be true or the base_sha256 of the refusal it overrides (build past "
                "the forceable refusals help {topic: \"inline_sass\"} lists, marked unverified)"), True
    if body.get("verify") is not None and body.get("verify") not in _VERIFY_MODES:
        return (f"'verify' must be one of {'|'.join(_VERIFY_MODES)} or absent (default: deferred — "
                "the redump byte-verify + oracle gate run in the background and the verdict lands as "
                "verification pending -> passed/failed)"), True
    pw = body.get("pin_words", False)
    if not isinstance(pw, bool) and pw not in ("single_instance", "stalls_only", "scoreboards_only"):
        return ("'pin_words' must be false, true, \"single_instance\", \"stalls_only\" or "
                "\"scoreboards_only\""), True
    # checked before any engine work: a typo must never dispatch a billed GPU run
    if run is None:
        return None
    if not isinstance(run, dict):
        return "'run' must be an object (the sassrun launch vocabulary) or absent", True
    unknown = sorted(set(run) - textedit._RUN_VOCAB)
    if unknown:
        return f"unknown 'run' option(s) {unknown} — known: {', '.join(sorted(textedit._RUN_VOCAB))}", True
    if body.get("dry_run", False):
        return "'run' cannot combine with dry_run — a dry run dispatches nothing", True
    if not isinstance(function, str):
        return "'run' needs 'function' (the kernel symbol to launch after the patch)", True
    if body.get("verify") == "deferred":
        return ("'run' cannot combine with verify: \"deferred\" — a GPU run must never dispatch "
                "bytes whose oracle verdict nobody waits for; drop 'verify' (a run forces inline "
                "verification), pass verify: \"parallel\" (the verdict and the run start together "
                "and the reply joins both) or drop 'run'"), True
    return None


def _parse_request(body: dict) -> Tuple[Optional[InlineSassRequest], Optional[Reply]]:
    name, err = _req_name(body)
    if err is not None:
        return None, err
    err = unknown_keys(body, _TOP_VOCAB, "inline_sass", name=name)
    if err is not None:
        return None, err
    bad = _request_error(body)
    if bad is not None:
        return None, (400, {"ok": False, "stage": "request",
                            **({"name": name} if bad[1] else {}), "error": bad[0]})
    run = body.get("run")
    # The engine's construction gates always run inline; only the redump byte-verify and the
    # oracle gate can move to a background thread. A run needs them before it dispatches unless
    # "parallel" asked for the verdict to start beside it.
    verify_now = body.get("verify") == "parallel"
    verify = "deferred" if verify_now else "inline" if run is not None else body.get("verify") or "deferred"
    return InlineSassRequest(
        name=name, function=body.get("function"), mode=body.get("mode"),
        sb_scope=body.get("sb_scope", "block"), on_pressure=body.get("on_pressure", "auto"),
        pred_live_out=body.get("pred_live_out", "warn"), dry_run=body.get("dry_run", False),
        force=body.get("force") or False, run=run, verify=verify, verify_now=verify_now,
        spans=body.get("spans") is True, expect=body.get("expect"),
        pin_words=body.get("pin_words", False)), None


def early_refusal(cfg, body: dict) -> Optional[Reply]:
    """The refusal of a request judged before any work: its keys and values, then its ``expect``.
    dispatch asks it before it lands a waiting build the patch is for, so no refusal lands one."""
    req, err = _parse_request(body)
    if err is not None or req.dry_run:
        return err
    from .checkout_ops import expect_guard
    return expect_guard(cfg, req.name, req.expect, stage="history")


# ── the op ───────────────────────────────────────────────────────────────────

def _op_inline_sass(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """Patch the artifact's __sass__ blocks into its compiled cubin
    (match->bind->patch on the recorded marker manifests; body: {name,
    function?, mode?: nvidia_mimicry|conservative|exact (old names work;
    absent: the serve's sched_default), dry_run?, run?,
    verify?, sb_scope?, on_pressure?, pred_live_out?, expect}; serve/op_schemas.py
    documents each).  ``expect`` is checkout's working-state token, required
    unless dry_run: a patch lands only on the state it was asked for.  A pass
    activates an immutable inline-sass history node; every engine refusal
    comes back with its code and stage and the engine's own words (a
    scheduling refusal its records explain leads with the author's terms,
    see _engine_refusal).  dry_run stops after bind and writes nothing."""
    with op_bracket():
        code, payload = _inline_sass(cfg, body)
    # pin_words' source and diff are the author's own text, which no path shortening may rewrite
    pinned = payload.pop("pinned_words", None) if isinstance(payload, dict) else None
    from .inline_sass_errors import for_operation
    payload = for_operation(cfg, payload)
    # the engine runs in the op's work folder (engine_inputs), and its refusals often start with a path there
    payload = textedit.short_work_paths(payload)
    if pinned is not None:
        payload["pinned_words"] = pinned
    if isinstance(body, dict) and body.get("dry_run") is True and isinstance(payload, dict):
        # every reply to a dry-run intent, refusals included, is preview noise history skips
        payload.setdefault("op", "dry_run")
    return code, payload


def _inline_sass(cfg: _OpConfig, body: dict) -> Reply:
    t0 = time.monotonic()
    req, err = _parse_request(body)
    if err is not None:
        return err
    base_path = _find_cubin(cfg, req.name)
    if base_path is None:
        return _no_cubin_refusal(req.name, cfg)
    _artifact, dir_err = _artifact_dir(cfg.workdir, req.name)
    if dir_err is not None:
        return 200, {"ok": False, "stage": "persist", "error": dir_err}
    if not req.dry_run:
        # checked again under the kernel's write lock (inline_sass_apply); this early read spares a stale
        # request the engine and the GPU run it would start
        from .checkout_ops import expect_guard
        err = expect_guard(cfg, req.name, req.expect, stage="history")
        if err is not None:
            return err
    base, err = _snapshot_base(cfg, req.name, base_path, t0)
    if err is not None:
        return err
    try:
        return _bind_and_patch(cfg, req, base, t0)
    finally:
        with contextlib.suppress(OSError):
            os.unlink(base.snap)


def _snapshot_base(cfg: _OpConfig, name: str, base_path: str,
                   t0: float) -> Tuple[Optional[BaseSnapshot], Optional[Reply]]:
    """Read the base cubin once and give the engine a private copy: a concurrent recompile can then
    never stamp base A on work done against base B.

    The compile generation is read before the bytes. A recompile landing between the two reads
    leaves the old generation with old bytes, which the history write refuses; the other order
    would pair the new generation with old bytes.
    """
    stages.progress("snapshotting", "base cubin")
    with stages.span("history.load"):
        pj = _load_patches(cfg.workdir, name)
        generation = _generation(pj)
    with stages.span("base_copy"):
        try:
            with open(base_path, "rb") as f:
                base_bytes = f.read()
        except OSError as e:
            return None, (200, {"ok": False, "stage": "read", "name": name,
                                "error": f"cannot read base cubin: {e}",
                                "elapsed_ms": _ms(t0)})
        sha = sha256_bytes(base_bytes)
        art_dir = os.path.dirname(base_path) or "."
        _sweep_stale(art_dir, ".isb.", ".cubin", dirs=False)
        snap = _write_private_copy(art_dir, base_bytes)
    return BaseSnapshot(path=base_path, snap=snap, sha256=sha, generation=generation), None


def _sweep_stale(directory: str, prefix: str, suffix: str = "", *, dirs: bool) -> None:
    with contextlib.suppress(OSError):
        for fn in os.listdir(directory):
            path = os.path.join(directory, fn)
            with contextlib.suppress(OSError):
                if not (fn.startswith(prefix) and fn.endswith(suffix) and os.path.isdir(path) == dirs
                        and time.time() - os.path.getmtime(path) > _STALE_AFTER_S):
                    continue
                if dirs:
                    shutil.rmtree(path, ignore_errors=True)
                else:
                    os.unlink(path)


def _write_private_copy(directory: str, data: bytes) -> str:
    # the wrapper owns the descriptor from creation, so no failure path can leak it
    f = tempfile.NamedTemporaryFile(dir=directory, prefix=".isb.", suffix=".cubin", delete=False)
    try:
        with f:
            f.write(data)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(f.name)
        raise
    return f.name


@dataclass(frozen=True)
class StampedStore:
    """The promoted manifest store, proven to describe the snapshot's build."""
    manifests: list
    blocks: int
    sha256: str              # of the stored bytes: the reply's and record's manifest_sha256
    arch: str
    nvcc_flags: Optional[list] = None   # the build's own nvcc flags (None: a store from before the reported case)
    nvcc_env_flags: Optional[dict] = None   # NVCC_PREPEND_FLAGS and NVCC_APPEND_FLAGS around them (nvtools.env_flags)


@dataclass(frozen=True)
class EngineInputs:
    """What the engine reads for one base snapshot besides its bytes: the promoted manifest store stamped for
    the snapshot, the marked-to-split line translation, the artifact's inline SASS directory, and a private
    work dir in it (``work``), which the caller removes unless the deferred tail took it over."""
    store: StampedStore
    translation: Optional[dict]
    is_dir: str
    work: "_OpDir"


def engine_inputs(cfg: _OpConfig, name: str, base: BaseSnapshot, t0: float,
                  ledger: Optional["_Ledger"] = None) -> Tuple[Optional[EngineInputs], Optional[Reply]]:
    """The engine's inputs for ``base`` (:class:`EngineInputs`), read as an apply reads them, or the refusal of
    the first that cannot be read: the store (``no_manifest`` when the build recorded no blocks), its stamp,
    the line translation, the directory and the work dir. An apply and a sweep's variant share it."""
    stages.progress("loading", "manifest store")
    with stages.span("store_load"):
        loaded, err = _load_manifest_store(cfg, name)
    if err is not None:
        return None, err
    if ledger is not None:
        ledger.lap("store_load")
    store, err = _stamped_store(name, *loaded, base.sha256, cfg.arch, t0)
    if err is not None:
        return None, err
    stages.progress("loading", "line translation")
    with stages.span("line_translation"):
        translation, err = _split_line_translation(cfg, name)
    if err is not None:
        err[1]["elapsed_ms"] = _ms(t0)
        return None, err
    is_dir, dir_err = _artifact_subdir(cfg.workdir, name, INLINE_SASS_SUBDIR)
    if dir_err is not None:
        return None, (200, {"ok": False, "stage": "persist", "name": name,
                            "error": dir_err, "elapsed_ms": _ms(t0)})
    # A private work dir per op: deferred verification keeps the dump trees alive after the reply,
    # so two ops must never share them (the dump-bundle cache is content-keyed, so a fresh path
    # still hits).
    _sweep_stale(is_dir, ".op.", dirs=True)
    try:
        work = _OpDir(tempfile.mkdtemp(prefix=".op.", dir=is_dir))
    except OSError as e:
        return None, (200, {"ok": False, "stage": "persist", "name": name,
                            "error": f"cannot create the op work dir: {e}",
                            "elapsed_ms": _ms(t0)})
    return EngineInputs(store=store, translation=translation, is_dir=is_dir, work=work), None


def _bind_and_patch(cfg: _OpConfig, req: InlineSassRequest, base: BaseSnapshot, t0: float) -> Reply:
    ledger = _Ledger()
    inputs, err = engine_inputs(cfg, req.name, base, t0, ledger)
    if err is not None and err[1].get("code") == "no_manifest":
        return _without_store(cfg, req.name, base.sha256, err, t0)
    if err is not None:
        return err      # _op_inline_sass tags a dry run's refusal
    try:
        code, payload = _patch(cfg, req, base, inputs, ledger, t0)
        from .inline_sass_errors import for_operation
        return code, for_operation(cfg, payload, manifests=inputs.store.manifests)
    finally:
        inputs.work.remove_unless_handed_off()


class _OpDir:
    """This op's work dir: the deferred tail takes it over, every other exit removes it."""

    def __init__(self, path: str):
        self.path = path
        self.handed_off = False

    def remove_unless_handed_off(self) -> None:
        if not self.handed_off:
            shutil.rmtree(self.path, ignore_errors=True)


class _Ledger:
    """Where the op's wall went outside the engine's own ledger: the reply's ``serve_ms``."""

    def __init__(self):
        self.ms: dict = {}
        self._since = time.monotonic()

    def restart(self) -> None:
        self._since = time.monotonic()

    def lap(self, key: str) -> None:
        now = time.monotonic()
        self.ms[key] = round((now - self._since) * 1000, 1)
        self._since = now

    def until_now(self, key: str) -> dict:
        return {**self.ms, key: round((time.monotonic() - self._since) * 1000, 1)}


def _patch(cfg: _OpConfig, req: InlineSassRequest, base: BaseSnapshot, inputs: EngineInputs, ledger: _Ledger,
           t0: float) -> Reply:
    """Run the engine and answer with its refusal, its dry-run report, or the activated patch."""
    store = inputs.store
    force, force_note = _resolve_force(req.force, base.sha256)
    # the request's mode, else the serve's setting or KG_SCHED_DEFAULT, else the built-in default; a
    # block's sched(...) still beats all of them inside the engine
    from ..inline_sass.modes import ModeLevel
    try:
        sched, source, via = sched_setting.resolve(cfg.data_dir, [("request", req.mode)])
    except SchedSpellingError as e:
        return 200, {"ok": False, "stage": "request", "code": "sched_mode", "name": req.name,
                     "error": str(e), "elapsed_ms": _ms(t0)}
    level = ModeLevel(source, via, sched.alias)
    # a dry run carries the ISA atlas's reading of every block row, computed beside the engine
    atlas = None
    if req.dry_run:
        from .inline_sass_atlas import AtlasJob
        atlas = AtlasJob(store.arch, store.manifests)

    def dry_keys() -> dict:
        return {"op": "dry_run", "atlas": atlas.reply()} if req.dry_run else {}
    ledger.restart()
    settings = EngineSettings(mode=sched.spelling, functions=[req.function] if req.function else None,
                              sb_scope=req.sb_scope, on_pressure=req.on_pressure, pred_live_out=req.pred_live_out)

    def values_and_patch():
        # a failure finding the values refuses here, in its own words, like an engine failure
        sass_values, planned = _sass_values(cfg, req.name, store, base)
        stages.progress("patching", "match, bind, assemble, schedule, cuda-edit apply")
        with stages.span("inline_sass"):
            return _apply_engine_patch(
                cfg, cubin_path=base.snap, manifests=store.manifests, arch=store.arch, mode_level=level,
                dry_run=req.dry_run, workdir=inputs.work.path, line_translation=inputs.translation,
                verify=req.verify, force=bool(force),      # with dry_run: a preview of what the build would bypass
                sass_values=sass_values, **settings.engine_args()), planned
    got, raised = engine_call(values_and_patch)
    if raised is not None:
        # an environment failure, not an engine refusal: still a structured 200
        return 200, {"ok": False, "stage": "engine", "name": req.name, "error": raised,
                     **dry_keys(), "elapsed_ms": _ms(t0)}
    res, planned = got

    ok = bool(getattr(res, "ok", False))
    mode = sched.spelling
    if force and not req.dry_run and not ok:
        force_note, mode = _forced_refusal_note(res, mode)
    unverified = (getattr(res, "unverified_schedule", None) or None) if ok else None
    if unverified and unverified.get("kind") == "forced" and unverified.get("shipped_mode"):
        mode = str(unverified["shipped_mode"])      # a forced floor ships in exact
    verdict = getattr(res, "verdict", None) if ok else None
    if isinstance(verdict, dict) and verdict.get("state") == "unverified" \
            and not verdict.get("pending"):
        verdict = noted_verdict(res, unverified_guidance(verdict, forced=bool(unverified)))
    ledger.lap("engine")
    timings = dict(getattr(res, "timings_ms", None) or {})
    # a function-scoped build: the other kernels whose blocks stay marker loops (runs of them refuse)
    left = dict(getattr(res, "unpatched_functions", None) or {}) if ok else {}
    common = {
        "name": req.name, "arch": store.arch, "mode": mode, "sb_scope": req.sb_scope,
        "pred_live_out": req.pred_live_out,
        "scratch_syntax": SCRATCH_SYNTAX,
        "base_sha256": base.sha256, "manifest_sha256": store.sha256,
        **({"function": req.function} if req.function else {}),
        **({"unpatched_functions": left} if left else {}),
        **({"timings_ms": timings} if timings else {}),
        # on every payload of a forced build, absent on a verified one
        **({"unverified_schedule": unverified} if unverified else {}),
        # KernelBox's verdict store on the patched bytes: the badge's source
        **({"schedule_verdict": verdict} if verdict else {}),
        **({"force": force_note} if force_note else {}),
    }
    if not ok:
        return 200, _engine_refusal(res, mode, store, common, dry_keys(), t0)
    from ..inline_sass.ftz_notes import add_notes
    add_notes(res, store.manifests, store.arch, store.nvcc_flags, store.nvcc_env_flags or {})

    bind = bind_report(res, store.blocks, mode, req.sb_scope,
                       None if mode != sched.spelling else sched.report(source, via))
    if req.dry_run:
        # the dry run's product is the bind report: nothing below runs
        return 200, {"ok": True, "stage": "done", "op": "dry_run", **bind, "atlas": atlas.reply(),
                     **common, "elapsed_ms": _ms(t0)}
    return apply_patch(ApplyInputs(
        cfg=cfg, req=req, mode=mode, base=base, store=store, res=res, unverified=unverified,
        verdict=verdict, common=common, bind=bind, is_dir=inputs.is_dir, op_dir=inputs.work, ledger=ledger,
        t0=t0, sass_bound=_sass_bound(res, planned), settings=settings.entry()))


def _sass_values(cfg: _OpConfig, name: str, store: StampedStore, base: BaseSnapshot) -> Tuple[Optional[dict], dict]:
    """``(values, planned)`` for each kernel's ``#NAME`` rows (plan_build_defines.kernel_sass_values), or
    ``(None, {})`` when no row's code reads a define (a comment's ``#`` never counts), a check of the
    stored rows before anything is read, so an apply with no defines runs exactly as before
    (docs/PLAN_DEFINES.md §4)."""
    from ..inline_sass.sass_defines import reads_defines
    blocks = [[r.get("text") or "" for r in b.get("body") or [] if isinstance(r, dict)]
              for m in store.manifests if isinstance(m, dict)
              for b in m.get("blocks") or [] if isinstance(b, dict)]
    if not any(reads_defines(rows) for rows in blocks):
        return None, {}
    from .plan_build_defines import kernel_sass_values
    from .run import cubin_function_names
    return kernel_sass_values(cfg, name, cubin_function_names(base.snap))


def _sass_bound(res, planned: dict) -> dict:
    """``{symbol: {NAME: value}}`` of the ``[sass_defines]`` values the bind read, which the patch's history
    entry keeps and a run's plan is held to (plan_build_defines.sass_bound_mismatch); a C++ define's value
    came with the build itself, so it is not kept."""
    read = getattr(res, "sass_defines", None) or {}
    bound = {sym: {nm: v for nm, v in names.items() if nm in planned.get(sym, ())}
             for sym, names in read.items() if isinstance(names, dict)}
    return {sym: names for sym, names in bound.items() if names}


def _resolve_force(force: Union[bool, str], base_sha: str) -> Tuple[Union[bool, str], Optional[dict]]:
    """A force naming another build's refusal is dropped: never force a build nobody saw refuse."""
    if isinstance(force, str) and force != base_sha:
        return False, {"applied": False,
                       "note": f"force named another build (base {force[:12]}...); this is "
                               f"{base_sha[:12]}..., so it was not forced: build again and decide on this "
                               "build's own refusal"}
    return force, None


def _forced_refusal_note(res, mode: str) -> Tuple[dict, str]:
    """Why a forced build still refused -> ``(force note, the mode the reply names)``."""
    detail = getattr(res, "detail", None) or {}
    floor = detail.get("forced_floor")
    if isinstance(floor, dict):
        # the refusal was forced and exact refused on its own, or a pair's block was not forced (no re-run)
        return {"applied": False, "refused_mode": floor.get("refused_mode"),
                "note": str(floor.get("note") or "")}, (mode if floor.get("reran") is False else "exact")
    if getattr(res, "code", None) == "REFUSED_SCHED":
        # the explain's own reason, so a scheduling refusal says why this one is not forceable
        from ..inline_sass.sched_explain import explain_refusal
        why = (explain_refusal(detail, mode=mode) or {}).get("unforceable")
        if why:
            return {"applied": False, "note": f"force did not apply: {why}; the refusal stands"}, mode
    return {"applied": False,
            "note": "force bypasses only the forceable refusals help {topic: \"inline_sass\"} lists; this one is not among them, "
                    "so it stands"}, mode


def _explained_lead(ex: dict) -> str:
    """A scheduling refusal's ``error`` in the author's terms: the first pair, its cause, and how many more
    pairs failed. It names no other field, since a caller that keeps one string keeps only this one."""
    from ..inline_sass.sched_explain import pair_count
    deps = [d for d in ex.get("deps") or [] if isinstance(d, dict)]
    first = (deps[0].get("sentence") if deps else None) or ex.get("headline")
    # counted in pairs of rows, as the hint counts them
    more = pair_count(deps) - 1
    return (f"{first or ''} {ex.get('cause') or ''}".strip()
            + (f" ({more} more pair{' fails' if more == 1 else 's fail'} too.)" if more > 0 else ""))


def _engine_refusal(res, mode: str, store: StampedStore, common: dict, dry: dict, t0: float) -> dict:
    """The engine's code, stage and own words. A scheduling refusal its records explain leads with the
    author's terms (a reply that opened on 6 KB of the engine's pairs left the cause and the fix
    behind get_page): ``error`` is the first pair and its cause, ``hint`` the fix, and the engine's words
    stay verbatim in ``detail.error``. Any other refusal keeps the engine's words in ``error``, and the fix it
    names itself, if any, as ``hint``."""
    code = str(getattr(res, "code", "") or "")
    # REFUSED_<X> is refused at stage <x>; an unavailable engine is the engine's own stage
    unavailable = code == "REFUSED_UNAVAILABLE" or not code.startswith("REFUSED_")
    stage = "engine" if unavailable else code[len("REFUSED_"):].lower()
    detail = getattr(res, "detail", None)
    reason = str(getattr(res, "reason", "") or "inline-SASS engine refusal")
    explain = None
    if code == "REFUSED_SCHED":
        # a scheduling refusal also in the author's terms
        from ..inline_sass.sched_explain import explain_refusal
        explain = explain_refusal(detail, reason, mode=mode, manifests=store.manifests)
    hint = None
    if isinstance(detail, dict) and detail.get("hint"):
        # the fix the engine's refusal names itself (InlineSassError.hint), said once, as the hint
        detail = dict(detail)
        hint = str(detail.pop("hint"))
    if explain:
        detail = dict(detail or {})
        detail.setdefault("error", reason)
        reason, hint = _explained_lead(explain), explain.get("fix") or hint
    if code in ("REFUSED_SCHED", "REFUSED_MATCH"):
        reason = reason.rstrip() + "\n" + PROBE_POINTER
    warnings = getattr(res, "warnings", None)
    # the preset the build resolved before it refused, and where it came from
    sched = getattr(res, "sched", None)
    return {"ok": False, "stage": stage, "code": code or "REFUSED",
            "error": reason,
            **({"hint": hint} if hint else {}),
            **({"explain": explain} if explain else {}),
            **({"detail": detail} if detail else {}),
            **({"warnings": list(warnings or [])} if warnings else {}),
            **({"sched": dict(sched)} if isinstance(sched, dict) and sched else {}),
            **dry,
            **common, "elapsed_ms": _ms(t0)}


# ── what the build stored for the op ─────────────────────────────────────────

def _split_line_translation(cfg: _OpConfig, name: str):
    """Marked-file -> split-file line translation: ``{basename: {marked_line: [compiled_line, ...]}}``.

    The op patches the split cubin, whose line table is in split coordinates while the manifests
    carry marked ones; the bridge is the artifact's ``line_map`` plus the ``#line`` simulation of
    the split source. A verbatim mirror maps to None (identity). One marked line can have several
    split images; a basename two files share maps to False, ambiguous (the engine refuses a block
    in it by name, and reads its rows as unmapped). -> ``(translation, None)`` or
    ``(None, refusal)`` when the record is unreadable.
    """
    from .. import versions
    try:
        art = versions.read_artifact(cfg.data_dir, name)
    except (OSError, ValueError):
        art = None
    if not isinstance(art, dict) or art.get("schema") != "lineinfo-split/artifact@1":
        return None, _store_refusal(
            name, "no_line_translation",
            f"cannot build the marked->split line translation: the artifact record {name}.json "
            "is missing or unreadable, so the stored manifests' line numbers cannot be aligned with the "
            "split cubin's line table. Rebuild (POST /api/recompile) and retry.")
    return split_line_translation_of(art), None


def split_line_translation_of(art: dict) -> dict:
    """:func:`_split_line_translation` of an artifact record already read: ``{basename: {marked_line:
    [compiled_line, ...]} | None (identity) | False (a basename two files share)}``. The SASS trace's
    ``sass_blocks`` matches the apply's rows through it (serve/sasstrace_blocks.py). A quick build's
    cubin carries nvcc's lines of the marked file as written (pipeline_rows.cubin_lines_are_nvccs),
    so its every file is the identity."""
    from ..pipeline_rows import cubin_lines_are_nvccs
    out: dict = {}
    ambiguous = set()
    quick = cubin_lines_are_nvccs(art)
    for f in art.get("files") or []:
        if not isinstance(f, dict):
            continue
        base = os.path.basename(str(f.get("path") or ""))
        if not base:
            continue
        if base in out or base in ambiguous:
            ambiguous.add(base)
            out.pop(base, None)
            continue
        line_map = f.get("line_map")
        out[base] = (None if line_map is None or quick    # verbatim mirror, or nvcc's own lines
                     else _marked_to_split(line_map, str(f.get("split_source") or "")))
    out.update(dict.fromkeys(ambiguous, False))
    return out


def _marked_to_split(line_map: list, split_source: str) -> dict:
    # build_line_src's rule inverted: a logical line resolves to the marked line of its first
    # physical carrier, so it joins only the image list the artifact would render it back as
    back: dict = {}
    for phys, logical in enumerate(logical_line_numbers(split_source), 1):
        if logical is None or phys > len(line_map):
            continue
        back.setdefault(int(logical), int(line_map[phys - 1]))
    fwd: dict = {}
    for logical, marked in back.items():
        fwd.setdefault(marked, []).append(logical)
    return {marked: sorted(v) for marked, v in fwd.items()}


def _store_refusal(name: str, code: str, error: str, **extra) -> Reply:
    return 200, {"ok": False, "stage": "request", "name": name, "code": code, "error": error, **extra}


def _without_store(cfg: _OpConfig, name: str, base_sha: str, no_blocks: Reply, t0: float) -> Reply:
    """The answer when the build stored no manifests, which its artifact record explains.

    A build whose blocks all sat in a preprocessor branch that is off is a plain build with no store
    (inline_sass_build.mark_compiled_out): it answers ok with nothing patched. A build that counted
    blocks but lost its store says so. Any other build recorded no blocks: ``no_blocks`` stands.
    """
    from .. import versions
    try:
        art = versions.read_artifact(cfg.data_dir, name)
    except (OSError, ValueError):
        return no_blocks
    info = art.get("inline_sass") if isinstance(art, dict) else None
    if not isinstance(info, dict) or art.get("cubin_sha256") != base_sha:
        return no_blocks        # the record is not this cubin's build, so it cannot say more
    gone = int(info.get("compiled_out") or 0)
    if gone and not int(info.get("blocks") or 0):
        spans = {f: [list(map(int, s)) for s in v] for f, v in (info.get("spans") or {}).items() if v}
        where = "; ".join(f"{os.path.basename(f)} " + ", ".join(line_span(a, b) for a, b in v)
                          for f, v in spans.items())
        return 200, {
            "ok": True, "stage": "done", "name": name, "patch_id": None, "blocks": 0, "compiled_out": gone,
            **({"compiled_out_spans": spans} if spans else {}), "base_sha256": base_sha,
            "message": (f"Every __sass__ block in this build ({gone} block(s)"
                        + (f", at {where}" if where else "") + ") is compiled out: it sits in a "
                        "preprocessor branch that is off. So there is nothing to patch, nothing was "
                        "patched or run, and the build runs as it is (run {name, function})."),
            "elapsed_ms": _ms(t0)}
    if int(info.get("blocks") or 0):
        return _store_refusal(
            name, "no_manifest",
            f"The current build of {name!r} has {int(info['blocks'])} __sass__ block(s) but kept no "
            "manifest store for them, because the build dropped it (its reply's "
            "inline_sass_store_warning says why).", hint="Build again.", elapsed_ms=_ms(t0))
    return no_blocks


def _load_manifest_store(cfg: _OpConfig, name: str):
    """The stored pre-pass manifests: ``((store, raw_bytes), None)`` or ``(None, refusal)``."""
    mpath = inline_sass_manifest_path(cfg.workdir, name)
    no_blocks = _store_refusal(
        name, "no_manifest", f"The current build of {name!r} recorded no __sass__ blocks, so there is "
        "nothing to patch.", hint="Add a __sass__ block to the source and build again.")
    try:
        with open(mpath, "rb") as f:
            raw = f.read()
        store = json.loads(raw.decode("utf-8"))
    except FileNotFoundError:
        return None, no_blocks
    except (OSError, ValueError) as e:
        return None, _store_refusal(name, "bad_manifest",
                                    f"the stored inline-SASS manifest is unreadable ({type(e).__name__}: "
                                    f"{e}) — rebuild the artifact (POST /api/recompile) to regenerate it")
    if not isinstance(store, dict) or store.get("schema") != INLINE_SASS_STORE_SCHEMA:
        return None, _store_refusal(name, "bad_manifest",
                                    f"the stored inline-SASS manifest does not declare schema "
                                    f"{INLINE_SASS_STORE_SCHEMA!r} — rebuild the artifact "
                                    "(POST /api/recompile) to regenerate it")
    manifests = store.get("manifests")
    if not isinstance(manifests, list) or not manifests or not int(store.get("blocks") or 0):
        return None, no_blocks
    return (store, raw), None


def _stamped_store(name: str, store: dict, raw: bytes, base_sha: str, default_arch: str,
                   t0: float) -> Tuple[Optional[StampedStore], Optional[Reply]]:
    """Bind the store to the snapshot's build generation; dry runs included.

    The build stamps the store with the sha256 of the cubin it persisted, on the same success path
    that swaps the cubin. A missing or different stamp means store and cubin are not one
    generation, and matching them could patch a hybrid.
    """
    stamped = store.get("cubin_sha256")
    if not isinstance(stamped, str) or not stamped:
        return None, _store_refusal(
            name, "unstamped_manifest",
            "the stored inline-SASS manifest carries no cubin_sha256 stamp — no successful build "
            "promoted it (a failed or interrupted rebuild, or a store from before the generation "
            "stamp existed). Rebuild (POST /api/recompile) and retry.", elapsed_ms=_ms(t0))
    if stamped != base_sha:
        return None, _store_refusal(
            name, "manifest_cubin_mismatch",
            f"the stored inline-SASS manifest is stamped for cubin sha256 {stamped[:12]}... but the "
            f"artifact's cubin is {base_sha[:12]}... — the store and the cubin are not one build generation "
            "(a failed or concurrent rebuild left them split). Rebuild (POST /api/recompile) and retry.",
            manifest_cubin_sha256=stamped, base_sha256=base_sha, elapsed_ms=_ms(t0))
    bad = [i for i, m in enumerate(store["manifests"])
           if not isinstance(m, dict) or m.get("cubin_sha256") != stamped]
    if bad:
        return None, _store_refusal(
            name, "bad_manifest",
            f"manifest(s) {bad} in the stored inline-SASS store carry a cubin_sha256 that differs "
            "from the store's own stamp — the store is not one build's output. Rebuild (POST "
            "/api/recompile) to regenerate it.", elapsed_ms=_ms(t0))
    return StampedStore(manifests=store["manifests"], blocks=int(store.get("blocks") or 0),
                        sha256=sha256_bytes(raw), arch=str(store.get("arch") or default_arch),
                        nvcc_flags=store.get("nvcc_flags"), nvcc_env_flags=store.get("nvcc_env_flags")), None
