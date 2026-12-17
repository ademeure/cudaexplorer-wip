"""Scheduling preset constants, resolution, and reporting helpers for kerneltools.sassedit.sched."""
from __future__ import annotations

import dataclasses
import os
from typing import Optional

from kerneltools.sassedit import reuse_auto as _reuse_auto
from kerneltools.sassedit import reuse_cache as _reuse

from rsi_core import sched_presets as _presets


# The scheduling presets come from one table (rsi_core.sched_presets, docs/sched/SCHED_MODES.md).
# Inside this package a mode is a preset's canonical spelling: an old name (exact_safe,
# unsafe_measured) becomes its new one where it enters (parse_mode), and the engine is loaded by the
# table's engine string, so one schedule never builds two engines. nvidia_mimicry, the default, adds
# sass_sched's raise-only floors to NVIDIA's predicted spacing; exact has no floor layer and is opt-in.
# A lowering goes below NVIDIA's own spacing, so only an inline block's sched(...) or one edit may name
# it, and every build it fills is labelled below_contract: nvidia_mimicry+rows (D147) runs the measured
# rows, and hardware (sass-isa tools/stall/HARDWARE_MODE.md) fills in nvidia_mimicry, then hardware.py
# lowers the filled rows to the timing law's silicon floors.
DEFAULT_SCHED_MODE = _presets.DEFAULT
UNSAFE_MODE = "nvidia_mimicry+rows"
HARDWARE_MODE = "hardware"
# the lowering options no product fill path runs yet, each with the reason a spelling that names one
# refuses
_UNRUN_OPTIONS = {"throughput": "no KernelBox or KernelScope fill path runs it today"}
_OFFERED = tuple(s for s in _presets.spellings()
                 if not set(_presets.parse(s).options) & set(_UNRUN_OPTIONS))
SCHED_MODES = tuple(s for s in _OFFERED if not _presets.parse(s).lowerings)
BELOW_CONTRACT_MODES = tuple(s for s in _OFFERED if _presets.parse(s).lowerings)
ENGINE_MODES = SCHED_MODES + BELOW_CONTRACT_MODES
# sass_sched takes a grant for this engine only (unsafe_rows.POSTURE)
_UNSAFE_ENGINE = _presets.parse(UNSAFE_MODE).engine
# the levels that never take a lowering (rsi_core.sched_presets.resolve): only a block or one edit names
# one (the table's tuple where it has it)
_NO_LOWERING = tuple(getattr(_presets, "NO_LOWERING_SOURCES", ("request", "global")))
# the environment postures sass_sched reads once at import: a running engine cannot take them
_RESEARCH_WORDS = ("CONS_RISKY, CONS_ULTRA and the other environment postures in "
                   "rsi_core.sched_presets.RESEARCH_KNOBS are research options, which sass_sched reads once "
                   "at import, not presets, and KernelBox and KernelScope refuse them")


# the preset whose fill apply-project records verified (verdict.POSTURES): NVIDIA's own spacing with the
# raise-only floors, and no lowering
VERIFIED_MODE = "nvidia_mimicry"


# modes whose minimal-pin fill gets the compiler's proved wait windows back
REFERENCE_WAIT_MODES = ("exact", VERIFIED_MODE, UNSAFE_MODE)


def parse_mode(spelling, where: str = "") -> "_presets.Sched":
    """The preset ``spelling`` names, an old name included, or ``SchedSpellingError`` (a ValueError)
    with the reason this package refuses it: an unknown name, a sass-isa-only preset (ultraslow,
    nvidia_mimicry_nocap) or a lowering no product fill path runs (+throughput)."""
    raw = str(spelling if spelling is not None else "").strip()
    at = f" for {where}" if where else ""
    try:
        sched = _presets.parse(raw, where=where)
    except _presets.SchedSpellingError as e:
        # the same refusal again, listing only the spellings this package offers
        try:
            _presets.parse(raw, allowed=ENGINE_MODES, where=where)
        except _presets.SchedSpellingError as offered:
            e = offered
        head = _presets.ALIASES.get(raw, raw).split("+")[0]
        raise _presets.SchedSpellingError(
            str(e) if head in _presets.PRESETS else "%s. %s" % (e, _RESEARCH_WORDS)) from None
    if not sched.preset.product:
        why = ("a sass-isa option only (the sass_sched API, the assembler's --sched and "
               "fill_ctrl.py)")
    else:
        why = next((_UNRUN_OPTIONS[o] for o in sched.options if o in _UNRUN_OPTIONS), None)
    if why:
        raise _presets.SchedSpellingError(
            f"{raw!r}{at} is not offered by KernelBox or KernelScope: {why}; want one of "
            f"{', '.join(ENGINE_MODES)}")
    return sched


def canonical_mode(spelling, where: str = "") -> str:
    """``parse_mode(spelling).spelling``: the new name of a mode this package runs."""
    return parse_mode(spelling, where).spelling


@dataclasses.dataclass(frozen=True)
class SchedChoice:
    """The preset an edit or apply runs and the level it came from (rsi_core.sched_presets)."""

    sched: "_presets.Sched"
    source: str
    via: Optional[str] = None
    note: Optional[str] = None

    @property
    def mode(self) -> str:
        return self.sched.spelling

    def report(self) -> dict:
        """The result's ``sched`` keys: ``preset``, ``source``, and when set ``via``, ``label``,
        ``spelled`` (the old name typed) and ``note``."""
        out = self.sched.report(self.source, self.via)
        if self.note:
            out["note"] = self.note
        return out


def preset_line(rep) -> str:
    """One line for an edit's ``sched`` object: the preset, where it came from, and its label."""
    rep = rep or {}
    where = rep.get("source") or "?"
    if rep.get("via"):
        where += " " + rep["via"]
    if rep.get("note"):
        where += ": " + rep["note"]
    if rep.get("spelled"):
        where += ", spelled %s" % rep["spelled"]
    line = "scheduling preset: %s (%s)" % (rep.get("preset") or "?", where)
    if rep.get("label") == "below_contract":
        line += "; BELOW NVIDIA's contract on purpose, labelled below_contract, not guaranteed"
    elif rep.get("label"):
        line += "; %s" % rep["label"]
    short = sum(len(a.get("infeasibilities") or ()) for a in rep.get("audit") or ())
    if short:
        line += ("; the nvidia_mimicry floor audit found %d window(s) shorter than its floors "
                 "(sched.audit)" % short)
    for note in rep.get("reuse_cleared") or ():
        line += "; " + _reuse.note_line(note, limit=12) + " (sched.reuse_cleared)"
    for note in rep.get("reuse_added") or ():
        line += "; " + _reuse_auto.note_line(note, limit=12) + " (sched.reuse_added)"
    return line


def edit_report(choice: SchedChoice, facts: dict) -> dict:
    """An edit's ``sched`` object from its preset choice and its apply's facts: ``preset``, ``source``
    (``via``, ``label``, ``spelled``, ``note`` when set), and for a lowering the pairs below NVIDIA's
    contract (``below_contract``, one record per kernel), the rows hardware lowered (``hardware``), an
    exact fill's floor-audit findings (``audit``), and for an apply that ran the waiver and the accept rule
    the compiler's own pairs it kept (``accepted``, ``waived``)."""
    out = choice.report()
    # which record ran for each kernel: the kept-words path, or the full record and why
    paths = [p for p in facts.get("sched_record_path") or () if p]
    if paths:
        out["record_path"] = paths
    bcs = [b for b in facts.get("sched_below_contract") or () if b]
    if bcs:
        out["below_contract"] = bcs
    hw = [h for h in facts.get("sched_hardware") or () if h]
    if hw:
        out["hardware"] = hw
    # exact has no floor layer: the read-only nvidia_mimicry audit's findings, one per kernel, are what
    # the edit ships below a floor
    audits = [a for a in facts.get("sched_audits") or () if a]
    if audits:
        out["audit"] = audits
    # a text edit of a compiled input (textedit_cubin's input_compiled): the compiler's own pairs that
    # shipped on its authority, not proven by the verifier (``accepted``), and those the waiver proved the
    # edit covers no worse (``waived``), one record per kernel, as inline SASS's reply lists them
    for key, fact in (("accepted", "sched_accepted"), ("waived", "sched_waived")):
        got = [{"kernel": w.get("kernel") or w.get("label"), "tier": w.get("tier"),
                "pairs": list(w.get("pairs") or [])}
               for w in facts.get(fact) or () if w.get("pairs")]
        if got:
            out[key] = got
    # the .reuse flags the apply cleared before the words shipped (reuse_cache.py), one note per kernel
    cleared = [n for n in facts.get("reuse_cleared") or () if n]
    if cleared:
        out["reuse_cleared"] = cleared
    # the .reuse flags auto_reuse set on the rows that asked (reuse_auto.py), one note per kernel
    added = [n for n in facts.get("reuse_added") or () if n]
    if added:
        out["reuse_added"] = added
    return out


def pinned_choice(choice: SchedChoice, *, all_pinned: bool, gated: bool) -> SchedChoice:
    """The preset of an edit whose changed rows are all pinned: ``exact``, source ``pinned``, when the
    hazard gate judges the pins (``gated``) and the edit named no preset of its own. The pins then ship
    as written and the gate decides, --allow-hazard included, where a floor-carrying ladder would refuse
    first; without the gate the preset stays the check, never exact unchecked. An edit that names its
    preset runs it: the user chose the ladder that judges those pins. The fill's floor check of pinned
    rows (textedit's advisory ``sched_verify``) rides along either way."""
    if all_pinned and gated and choice.source != "edit":
        return SchedChoice(_presets.parse("exact"), "pinned", note="all changed rows pinned")
    return choice


def resolve_mode(edit=None, *, request=None, globals_=(), source: str = "edit",
                 env=None) -> SchedChoice:
    """The preset that wins, most specific first: ``edit`` (an edit's own argument, or a block's when
    ``source`` says so), then ``request``, then each ``(value, via)`` of ``globals_`` in order, then
    ``KG_SCHED_DEFAULT`` (``env``: the environment to read, default os.environ), then the built-in
    default. The winning spelling must be one this package runs, and neither the request nor a global
    level may name a lowering (``sched_presets.check_global``): only one edit or a block may. A bad
    value refuses; it never falls through."""
    env = os.environ if env is None else env
    levels = [(source, edit, None), ("request", request, None)]
    levels += [("global", value, via) for value, via in globals_]
    levels.append(("global", env.get(_presets.ENV), _presets.ENV))
    first = next(((lv, v, via) for lv, v, via in levels if v is not None and str(v).strip()), None)
    if first is not None:
        # the winner's own checks first, so a refusal names the setting that holds it
        level, value, via = first
        sched = parse_mode(value, where=via or level)
        if level == "global":
            # the setting as typed: an old name reads as its new one in the table's words
            _presets.check_global(sched, where="the global default (%s)" % (
                via if not sched.alias else "%s=%r" % (via, sched.alias)) if via
                else "a global default")
        elif level in _NO_LOWERING:
            _presets.check_global(sched, where="the request's preset (apply-project --sched-mode)")
    sched, got = _presets.resolve([(lv, v) for lv, v, _via in levels], allowed=ENGINE_MODES)
    return SchedChoice(sched, got, first[2] if first is not None else None)
