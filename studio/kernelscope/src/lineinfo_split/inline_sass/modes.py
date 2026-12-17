"""Which scheduling preset a build runs in, and the build-wide checks a preset implies: one preset per build,
a block's ``sched(...)`` beating the request, exact only where exact laws exist, raw words only in exact.

Preset names are rsi_core.sched_presets' canonical spellings. A build reports what ran and where the setting
came from (``sched_source``): a block's own ``sched(...)`` (``block``), the forced exact rerun of a floor
refusal (``force``), else the level the caller resolved (``request``, ``global`` with ``via``, ``default``)."""
from __future__ import annotations

import dataclasses
import os
from typing import Dict, List, Optional, Tuple

from rsi_core import sched_presets as _presets

from . import force as _force
from .errors import InlineSassError, exact_refusal, hardware_refusal
from .manifest import Manifest
from .syntax import (BELOW_CONTRACT_MODES, BLOCK_SCHED_MODES, DEFAULT_SCHED_MODE, EXACT_SCHED_MODE,
                     HARDWARE_SCHED_MODE, SCHED_MODES, canonical_mode, global_sched, sched_spelling)


def mode_diff_partner(mode: str) -> str:
    """The preset ``mode_diff`` fills the same rows with: exact for a floor-carrying preset, the default
    (nvidia_mimicry) for exact."""
    return DEFAULT_SCHED_MODE if canonical_mode(mode) == EXACT_SCHED_MODE else EXACT_SCHED_MODE


@dataclasses.dataclass(frozen=True)
class ModeLevel:
    """The level a caller's mode came from: ``source`` is request, global or default (``via`` names a global
    setting), ``spelled`` the old name it was typed as."""
    source: str = "request"
    via: Optional[str] = None
    spelled: Optional[str] = None


def request_mode(mode: Optional[str], level: Optional[ModeLevel] = None,
                 env: Optional[Dict[str, str]] = None) -> Tuple[str, ModeLevel]:
    """``(canonical mode, its level)`` for a caller's mode: an old name resolves (and is kept as ``spelled``);
    None reads the global default (``KG_SCHED_DEFAULT``), then the built-in default. A spelling KernelScope
    does not run raises ``InlineSassError`` naming it, never falls back. A below-contract spelling passes
    here: every block must name it itself (``_effective_mode``)."""
    level = level or ModeLevel()
    if mode is None:
        value = ((os.environ if env is None else env).get(_presets.ENV) or "").strip()
        if not value:
            return DEFAULT_SCHED_MODE, ModeLevel("default")
        try:
            sched = global_sched(value, where=_presets.ENV)
        except _presets.SchedSpellingError as e:
            raise InlineSassError("sched_mode", str(e), detail={"env": _presets.ENV}) from e
        return sched.spelling, ModeLevel("global", _presets.ENV, sched.alias)
    try:
        sched = sched_spelling(str(mode), allowed=SCHED_MODES + BELOW_CONTRACT_MODES,
                               where=level.via or f"the {level.source} mode")
    except _presets.SchedSpellingError as e:
        raise InlineSassError("sched_mode", str(e), detail={"mode": mode}) from e
    return sched.spelling, dataclasses.replace(level, spelled=level.spelled or sched.alias)


def sched_source(manifest: Manifest, eff: str, why: str, level: ModeLevel) -> Dict[str, str]:
    """The result's ``sched`` keys for a build in ``eff`` (``Sched.report``): ``force`` for the forced exact
    rerun, ``block`` when every block names its own sched(...), else the caller's level. ``spelled`` is the
    old name typed, when every block that named the preset wrote the same one."""
    if why == "forced":
        return _presets.parse(eff).report("force")
    blocks = manifest.blocks
    if blocks and all(_block_sched(b) for b in blocks):
        spelled = {_block_spelled(b) for b in blocks}
        sched = _presets.parse(spelled.pop() if len(spelled) == 1 and None not in spelled else eff)
        return sched.report("block")
    sched = _presets.parse(level.spelled or eff)
    return sched.report(level.source, level.via)


def _block_sched(b) -> Optional[str]:
    """A block's own preset in today's spelling, or None: a Manifest built in memory (not read back from
    JSON, which normalizes) may still say exact_safe."""
    return canonical_mode((b.options or {}).get("sched")) or None


def _block_spelled(b) -> Optional[str]:
    """The old name a block wrote, if any."""
    o = b.options or {}
    return o.get("sched_spelled") or (o.get("sched") if o.get("sched") in _presets.ALIASES else None)


def _check_mode_arch(mode: str, arch: str) -> None:
    """Refuse an effective ``exact`` on an arch without exact laws, unless forced (``exact_without_laws``),
    and ``hardware`` on an arch its timing law does not cover; neither falls back to another preset."""
    mode = canonical_mode(mode)
    why = (exact_refusal(arch) if mode == EXACT_SCHED_MODE else
           hardware_refusal(arch) if mode == HARDWARE_SCHED_MODE else None)
    if why is not None and not (mode == EXACT_SCHED_MODE and exact_forced(arch)):
        raise InlineSassError("sched_mode", why, detail={"arch": arch, "mode": mode})


def exact_forced(arch: str) -> bool:
    """True when force ships ``exact`` on ``arch`` although it has no measured laws there: the bypass is
    recorded (force.py ``exact_without_laws``) and the caller goes on in exact."""
    return _force.allow("exact_without_laws", f"{exact_refusal(arch, advice=False)}; the build ran in exact "
                        "anyway, so the rows you left to the scheduler took NVIDIA's predicted spacing, "
                        "which no measured law checked")


def _blocks_ask(manifest: Manifest, mode: str) -> bool:
    """Every block names the block-only preset (``nvidia_mimicry+rows``, ``hardware``) itself."""
    return mode in BELOW_CONTRACT_MODES and bool(manifest.blocks) and all(
        _block_sched(b) == mode for b in manifest.blocks)


def _effective_mode(manifest: Manifest, mode: str) -> Tuple[str, str]:
    """(preset, why): a block's ``sched(...)`` overrides the request; two presets in one build refuse, since
    one apply fills one preset. An old name resolves to its preset."""
    mode = canonical_mode(mode)
    if mode not in SCHED_MODES and not _blocks_ask(manifest, mode):
        # nvidia_mimicry+rows and hardware are block options only, possibly handed back as every block's
        lead = (f"the scheduling preset {mode!r} is not a request's" if mode in BLOCK_SCHED_MODES
                else f"unknown scheduling preset {mode!r}")
        raise InlineSassError(
            "sched_mode",
            f"{lead}: want one of {', '.join(SCHED_MODES)} (risky/ultra are import-time env postures, "
            f"research options only, contract D2; {' and '.join(BELOW_CONTRACT_MODES)} go below NVIDIA's "
            "own spacing, so each block names them in its own sched(...))")
    wanted: Dict[str, List[int]] = {}
    for b in manifest.blocks:
        eff = _block_sched(b) or mode
        wanted.setdefault(eff, []).append(b.id)
    if len(wanted) > 1:
        asks = "; ".join(f"{m} for block(s) {', '.join(map(str, ids))}" for m, ids in wanted.items())
        raise InlineSassError(
            "sched_mode",
            f"blocks ask for different scheduling presets in one build ({asks}); one apply fills one "
            "preset today, so give every block the same sched(...) or split the kernels",
            detail={"presets": {m: ids for m, ids in wanted.items()}})
    eff = next(iter(wanted)) if wanted else mode
    why = "block override" if eff != mode else "default"
    return eff, why


def override_note(eff: str, mode: str, level: ModeLevel) -> str:
    """The sentence a page shows for a block override: the preset the blocks named, and the preset of the level
    it beat. The page sends no preset with an inline patch, so the serve's level is its saved setting."""
    if level.source == "request":
        beat = "this request's mode"
    elif level.source == "global" and level.via == "serve setting":
        beat = "Stall & Scoreboard Scheduling (Edit loop › Scheduling)"
    elif level.source == "global":
        beat = f"the default {level.via or 'setting'} names"
    else:
        beat = "the built-in default"
    mode = canonical_mode(mode)
    return (f"Your __sass__ blocks ask for sched({eff}), and a block's sched(...) beats {beat}, {mode}. "
            f"Take sched(...) out of the blocks to build in {mode}.")


def _lenient_mode(manifest: Manifest, mode: str) -> str:
    """The preset to prewarm before the match knows the blocks: the one every block agrees on, else
    ``mode``."""
    mode = canonical_mode(mode)
    if mode not in SCHED_MODES and not _blocks_ask(manifest, mode):
        return _effective_mode(manifest, mode)[0]   # raises sched_mode
    try:
        return _effective_mode(manifest, mode)[0]
    except InlineSassError:
        return mode


def raw_blocks(manifest: Manifest) -> List[int]:
    """Ids of the blocks holding raw words: exactly those with ``arch(...)`` (INLINE_SASS_RAW.md R1a)."""
    return [b.id for b in manifest.blocks if (b.options or {}).get("arch") is not None]


def _selected_blocks(manifest: Manifest, block_ids) -> Manifest:
    """``manifest`` cut to the blocks a ``functions=[...]`` build matched, so an unselected block cannot
    refuse the build."""
    keep = set(block_ids)
    return dataclasses.replace(manifest, blocks=[b for b in manifest.blocks if b.id in keep])


def _force_blocks(manifest: Manifest) -> None:
    """Every block whose ``force`` option is set joins the build's force context."""
    _force.join_blocks(b.id for b in manifest.blocks if (b.options or {}).get("force"))


def _raw_build_checks(manifest: Manifest, eff_mode: str, sb_scope: str,
                      arch: str) -> None:
    """A raw-word build ships its words pinned: it must ask for exact itself, keep ``block`` scope and
    target the words' arch (INLINE_SASS_RAW.md R1a, R4a)."""
    ids = raw_blocks(manifest)
    if not ids:
        return
    if eff_mode != EXACT_SCHED_MODE:
        _force.check(InlineSassError(
            "raw_needs_exact",
            f"block(s) {ids} hold raw words, which ship pinned as written, and this build "
            f"schedules in {eff_mode!r}, whose floors would judge them. Ask for exact yourself: "
            "--mode exact, or sched(exact) on every block (one preset per build, so it covers "
            "the build's other blocks too)", detail={"blocks": ids}))
    if sb_scope != "block":
        raise InlineSassError(
            "raw_sb_scope",
            f"block(s) {ids} hold raw words, and sb_scope {sb_scope!r} "
            "regenerates barriers around words it may not change; use "
            "sb_scope block", detail={"blocks": ids})
    from .rawword import canonical_arch
    for b in manifest.blocks:
        want = (b.options or {}).get("arch")
        if want is not None and canonical_arch(want) != canonical_arch(arch):
            raise InlineSassError(
                "raw_arch_mismatch",
                f"block {b.id}'s raw words are written for {want}, and this build is for {arch}; the "
                f"same bits decode differently on each arch. Build for {want}, or rewrite the words",
                detail={"block": b.id, "block_arch": want, "arch": arch})
