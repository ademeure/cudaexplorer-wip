"""The scheduling presets: the one table of names, aliases, parts and labels that every package reads.

A *spelling* names how the scheduler of record (sass-isa `tools/stall/sass_sched`) spaces the rows it
fills: a preset, optionally followed by lowering options joined with "+", such as
``nvidia_mimicry+rows``. The old mode names stay as aliases, so nothing a user typed breaks.
docs/sched/SCHED_MODES.md explains each part and the decisions behind the table.

A setting can come from four levels, and the most specific one that is set wins: per edit (or per
inline block), then the request, then the global default, then the built-in default (`resolve`). A
global default never names a lowering (`check_global`), so a build goes below NVIDIA's own spacing
only when a block or an edit asks for it by name.

Stdlib only, so request checks and CLIs can read it without loading the scheduler. Whether an arch
can run a lowering is the scheduler's call (`hardware_timing`, `unsafe_rows`, `fast`), not this
table's.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple

#: the built-in default, read by every package
DEFAULT = "nvidia_mimicry"
#: the global default for CLIs and agents (KernelScope's serve setting and KernelBox's MCP setting are
#: the other global sources)
ENV = "KG_SCHED_DEFAULT"
#: the levels that cover more than one block or edit, so never name a lowering (`resolve`): a request's
#: mode reaches every block of an apply, and a global default every build
NO_LOWERING_SOURCES = ("request", "global")
#: what the sass-isa CLIs (the assembler's --sched, fill_ctrl.py) print when they fall back on the
#: default, for one release: before release K their default was conservative
DEFAULT_CHANGE_NOTICE = ("the default schedule is now nvidia_mimicry (it was conservative before "
                         "release K); name conservative to keep the old schedule")


class SchedSpellingError(ValueError):
    """A spelling that names no preset, an option the preset cannot take, or a setting its level refuses."""


@dataclass(frozen=True)
class Preset:
    """One preset. `engine` is the `sass_sched.Scheduler` mode it runs."""

    name: str
    engine: str
    #: where stalls start: NVIDIA's predicted spacing, conservative's padded prediction, or the bare
    #: prediction with no floor layer
    base: str
    #: whether pairs nobody measured get the estimate floor
    estimates: bool
    #: "max_stall" rewrites every stall to 15 and every yield bit to 0 after the schedule
    finish: str
    #: the lowerings the preset carries itself
    lower: Tuple[str, ...]
    #: None, "diagnostic", "unverified" or "below_contract"
    label: Optional[str]
    #: offered by KernelScope and KernelBox (False: the sass-isa API and CLIs only)
    product: bool
    summary: str
    #: whether a whole-kernel verify or schedule, given the compiled kernel's own words, sets aside
    #: the verifier records that sit on ptxas's own untouched spacing (sass_sched/compiled_own.py)
    own_windows: bool = False
    #: the preset that judges ptxas's own untouched rows of an edited kernel (the mixed mode,
    #: the original report); None: the preset itself. It labels each finding of a refused fill "yours" or
    #: "compiled" (sass_sched/ownership.py) and changes no schedule; what the mixed mode accepts
    #: of ptxas's own spacing is ``own_windows``, on a kernel nothing has changed
    compiled: Optional[str] = None


@dataclass(frozen=True)
class Option:
    """A lowering added to a preset with "+". Every lowering sits below NVIDIA's own spacing on purpose,
    from silicon evidence, so a build that uses one carries the ``below_contract`` label."""

    name: str
    summary: str


PRESETS: Dict[str, Preset] = {p.name: p for p in (
    Preset("nvidia_mimicry", "nvidia_mimicry", "nvidia", True, "none", (), None, True,
           "NVIDIA's own spacing, raised only where a floor needs it (the default)",
           own_windows=True),
    Preset("conservative", "conservative", "padded", True, "none", (), None, True,
           "never tighter than NVIDIA's tightest observed spacing for a pair, with FP64 pacing"),
    Preset("conservative_edits", "conservative", "padded", True, "none", (), None, True,
           "the mixed mode: it schedules exactly as conservative, and a verify of a kernel still "
           "word for word as ptxas compiled it sets aside the findings on ptxas's own spacing, as "
           "nvidia_mimicry's does; it labels each finding of a refused fill yours or compiled",
           own_windows=True, compiled="nvidia_mimicry"),
    Preset("exact", "exact", "raw", True, "none", (), "unverified", True,
           "the bare prediction, with no floor layer: the closest bit match with ptxas, unverified",
           own_windows=True),
    Preset("hardware", "hardware", "nvidia", True, "none", ("law",), "below_contract", True,
           "nvidia_mimicry, with every fixed-latency read the timing law answers spaced at its "
           "silicon value, which can be below NVIDIA's", own_windows=True),
    Preset("nvidia_mimicry_nocap", "nvidia_mimicry_nocap", "nvidia", False, "none", (), None, False,
           "nvidia_mimicry without the estimate floor for pairs nobody measured"),
    Preset("ultraslow", "ultraslow", "padded", True, "max_stall", (), "diagnostic", False,
           "a conservative schedule with every stall 15 and every yield bit 0: if a kernel is wrong "
           "even then, its stalls are not the cause"),
)}

OPTIONS: Dict[str, Option] = {o.name: o for o in (
    Option("rows", "the owner-ruled measured pairs run at the spacing silicon was seen to need "
                   "(unsafe_rows.json: sm_120a and sm_103a)"),
    Option("throughput", "a stall that only spaces two ops of one pipe drops to the dependency need, "
                         "on pipes silicon proved to throttle (sm_103a)"),
)}

#: the old names, each the spelling it now means
ALIASES: Dict[str, str] = {
    "exact_safe": "nvidia_mimicry",
    "nvidia_safe": "nvidia_mimicry",
    "exact_safe_nocap": "nvidia_mimicry_nocap",
    "unsafe_measured": "nvidia_mimicry+rows",
    "exact_fast": "nvidia_mimicry+throughput",
}

#: the compositions the scheduler runs today, each one Scheduler posture. A Scheduler holds one
#: lowering hook, so options compose with nothing else yet (SCHED_MODES.md, "What composes").
_COMPOSED: Dict[Tuple[str, Tuple[str, ...]], str] = {
    ("nvidia_mimicry", ("rows",)): "unsafe_measured",
    ("nvidia_mimicry", ("throughput",)): "exact_fast",
}

# The scheduler and the product loaders must agree whether a comma list
# enables every timing rule, including when it names them out of order.
LAW_GROUPS = {
    "FP64LAWS": frozenset(("raw", "iss", "dsetp", "bsync", "store", "r2ur",
                          "ucga", "s2ur")),
    "V3LAWS": frozenset((
        "ug6", "elect11", "r2urpad11", "vote", "masksel7", "unishared2",
        "s2urbar", "phasechk2", "barwl6", "atoms13", "ldc8",
        "ubr12", "r2urbra", "urtc", "tg2",
        "exitk2", "bar8", "b15", "w7", "r2sync15",
        "selwrap9", "electsel9", "burst14", "ffma2rz7", "umovz11",
        "tmanop", "tog12", "ushf4", "nn5",
        "ucga2", "phasechk3", "arrive35", "nopy0ws3", "barwin6",
        "ldgb10", "ldcu12", "bsync3", "depbar4", "r103a", "r5",
        "pad3", "trywait10", "mmtw7",
        "ulealea2", "selwrap103")),
    "V3PLACE": frozenset(("uatoms",)),
}

#: the environment postures that weaken or rename the floors, kept as research options
#: (CONSERVATIVE_SAFETY.md §10). The scheduler labels every engine built under one,
#: and KernelBox and KernelScope refuse such an engine by name. The label belongs to the
#: process, not to a preset: a preset that sets its own lift or cap overrides some of them, but no product
#: ships words from a process that set one
RESEARCH_KNOBS: Dict[str, str] = {
    "CONS_RISKY": "conservative without the quantile lift (research only)",
    "CONS_LEAN": "the old name of CONS_RISKY (research only)",
    "CONS_ULTRA": "conservative with unknown pairs capped at the observed ceiling (research only)",
    "CONS_NO_PLUS1": "conservative floors without their +1 over a mined latency (research only)",
    "CONS_NO_PF": "conservative without the quantile lift, as CONS_RISKY (research only)",
    "CONS_NO_REPAIR": "no raise-only floor walk in any preset (research only)",
    "CONS_SETWAIT": "no scoreboard set-to-wait floor in any preset's stall walk (research only)",
    "CONS_EXACT_BASE": ("conservative walking from the exact prediction without its lift, the old "
                        "environment spelling of nvidia_mimicry (research only)"),
    "CONS_NOCAP": ("conservative without the unknown-pair estimate, the old environment half of "
                   "nvidia_mimicry_nocap (research only)"),
    "SAFEFIX": ("the pre-audit floor chain, without the PairFloors repair and verify chain and with the "
                "old floor artifacts (research only)"),
    "EXACT_FLOORS": "no evidence floors in any preset but conservative (research only)",
    "FP64LAWS": "one or more FP64 timing rules disabled (research only)",
    "V3LAWS": "one or more V3 timing rules disabled (research only)",
    "V3PLACE": "nonstandard placement of V3 timing delays (research only)",
    "SASS_SCHED_CEILING": "clamp estimates even on less certain timing evidence (research only)",
    "SASS_WAR_ELISION_CANDIDATES": "allow unproven write-after-read exceptions (research only)",
    "SASS_RW_ALLOW_GUESS": "allow guessed register reads and writes (research only)",
    "FLOORS_CALIB": "use a calibration overlay that can lower timing floors (research only)",
}
#: the knobs that are research at one value only: CONS_SETWAIT=0, SAFEFIX=0 and EXACT_FLOORS=0 each turn a
#: floor layer off, and any other value of SAFEFIX or EXACT_FLOORS keeps it, as CONS_SETWAIT=2 does. Every
#: other CONS_* knob is on at any value but the empty string, as sass_sched reads them
_RESEARCH_AT: Dict[str, str] = {"CONS_SETWAIT": "0", "SAFEFIX": "0", "EXACT_FLOORS": "0",
                                "SASS_SCHED_CEILING": "likely", "SASS_RW_ALLOW_GUESS": "1"}


def research_knobs(env: Optional[Mapping[str, str]] = None) -> Tuple[str, ...]:
    """The research settings active in `env` (default os.environ), in `RESEARCH_KNOBS` order.

    An engine also remembers the settings in effect at import and construction.
    """
    env = os.environ if env is None else env

    def on(knob: str) -> bool:
        value = env.get(knob)
        if knob == "SASS_WAR_ELISION_CANDIDATES":
            return value not in (None, "", "0")
        if knob == "SASS_SCHED_CEILING":
            value = (value or "safe").strip().lower()
        if knob in LAW_GROUPS:
            if value in (None, "all", "1"):
                return False
            return frozenset(part.strip() for part in value.split(",")) != LAW_GROUPS[knob]
        return value == _RESEARCH_AT[knob] if knob in _RESEARCH_AT else bool(value)

    return tuple(knob for knob in RESEARCH_KNOBS if on(knob))


def research_setting(knob: str) -> str:
    """A research knob as refusal words name it: the bare name, or ``NAME=VALUE`` for a knob that is
    research at one value only (``CONS_SETWAIT=0``)."""
    return f"{knob}={_RESEARCH_AT[knob]}" if knob in _RESEARCH_AT else knob


@dataclass(frozen=True)
class Sched:
    """A parsed spelling."""

    preset: Preset
    options: Tuple[str, ...] = ()
    #: the old name it was spelled as, if any; not part of equality, so an old name and its new one
    #: compare equal
    alias: Optional[str] = field(default=None, compare=False)

    @property
    def spelling(self) -> str:
        return "+".join((self.preset.name,) + self.options)

    @property
    def engine(self) -> str:
        """The `sass_sched.Scheduler` mode that runs this spelling."""
        if not self.options:
            return self.preset.engine
        return _COMPOSED[(self.preset.name, self.options)]

    @property
    def lowerings(self) -> Tuple[str, ...]:
        return self.preset.lower + self.options

    @property
    def label(self) -> Optional[str]:
        return "below_contract" if self.lowerings else self.preset.label

    def report(self, source: str, via: Optional[str] = None) -> Dict[str, str]:
        """What a result says about its schedule: always `preset` (the spelling, options included) and
        `source` (the level it came from); `via`, `label` and `spelled` (the old name typed) only when
        set."""
        out = {"preset": self.spelling, "source": source}
        if via:
            out["via"] = via
        if self.label:
            out["label"] = self.label
        if self.alias:
            out["spelled"] = self.alias
        return out


def spellings(*, product: bool = True, lowerings: bool = True) -> Tuple[str, ...]:
    """Every spelling, default first: presets, then each preset with an option the scheduler composes.
    `product` keeps only what KernelScope and KernelBox offer; `lowerings` False drops every spelling
    that goes below NVIDIA's spacing."""
    out = []
    for p in PRESETS.values():
        if product and not p.product:
            continue
        if lowerings or not p.lower:
            out.append(p.name)
    if lowerings:
        for (name, opts) in _COMPOSED:
            if not product or PRESETS[name].product:
                out.append("+".join((name,) + opts))
    return tuple(out)


def parse(spelling: str, *, allowed: Optional[Iterable[str]] = None, where: str = "") -> Sched:
    """The `Sched` a spelling names. An alias resolves to its new spelling. `allowed` (canonical
    spellings) limits what the caller can run, and `where` names the caller in the refusal."""
    raw = (spelling or "").strip()
    text = ALIASES.get(raw, raw)
    alias = raw if raw in ALIASES else None
    name, *opts = text.split("+") if text else [""]
    at = f" for {where}" if where else ""
    preset = PRESETS.get(name)
    if preset is None:
        raise SchedSpellingError(
            f"unknown scheduling preset {raw!r}{at}: want one of {', '.join(_allowed_or_all(allowed))}"
            f" (old names still work: {', '.join(sorted(ALIASES))})")
    bad = [o for o in opts if o not in OPTIONS]
    if bad:
        raise SchedSpellingError(
            f"unknown option{'s' if len(bad) > 1 else ''} {', '.join('+' + o for o in bad)} in {raw!r}{at}:"
            f" the options are {', '.join('+' + o for o in OPTIONS)}")
    options = tuple(dict.fromkeys(opts))
    if options and (name, options) not in _COMPOSED:
        runs = ", ".join("+".join((n,) + o) for (n, o) in _COMPOSED)
        raise SchedSpellingError(
            f"{raw!r}{at} does not compose yet: a schedule carries one lowering today, as one of {runs}."
            " Each new combination needs a whole-kernel GPU check per arch first. See docs/optimization.md.")
    sched = Sched(preset, options, alias)
    if allowed is not None:
        allowed = tuple(allowed)
        if sched.spelling not in allowed:
            raise SchedSpellingError(
                f"{raw!r}{at} is not offered here: want one of {', '.join(allowed)}")
    return sched


def _allowed_or_all(allowed: Optional[Iterable[str]]) -> Sequence[str]:
    return tuple(allowed) if allowed is not None else spellings(product=False)


def check_global(sched: Sched, where: str = "a global default") -> Sched:
    """Refuse a lowering in a setting that covers more than one block or edit: a build goes below
    NVIDIA's spacing only when a block or an edit names the lowering itself (owner decision,
    2026-10-18)."""
    if sched.lowerings:
        raise SchedSpellingError(
            f"{sched.spelling!r} cannot be {where}: it goes below NVIDIA's own spacing "
            f"({', '.join(sched.lowerings)}), which only a block's sched(...) or one edit may ask for")
    return sched


def global_default(env: Optional[Mapping[str, str]] = None, *,
                   allowed: Optional[Iterable[str]] = None) -> Optional[Sched]:
    """The `KG_SCHED_DEFAULT` setting, or None when it is unset. A bad value raises
    `SchedSpellingError` naming the variable, never falls back: a lowering says so first, then a
    preset outside `allowed` (what this caller runs)."""
    value = (os.environ if env is None else env).get(ENV, "").strip()
    if not value:
        return None
    sched = check_global(parse(value, where=ENV), where=ENV)
    if allowed is not None:
        parse(value, allowed=allowed, where=ENV)
    return sched


def resolve(levels: Sequence[Tuple[str, Optional[str]]], *,
            allowed: Optional[Iterable[str]] = None) -> Tuple[Sched, str]:
    """The setting that wins and the level it came from. `levels` runs from the most specific to the
    least, as (source, spelling or None); the built-in default closes the list. The sources are
    "edit", "block", "request", "global" and "default" (`Sched.report`). A spelling that does not
    parse raises rather than falling through to a less specific level, a level of
    `NO_LOWERING_SOURCES` refuses a lowering (`check_global`), and `allowed` binds the default too."""
    for source, value in levels:
        if value is not None and str(value).strip():
            sched = parse(str(value), allowed=allowed, where=source)
            if source in NO_LOWERING_SOURCES:
                check_global(sched, where=f"a {source} setting")
            return sched, source
    return parse(DEFAULT, allowed=allowed, where="the built-in default"), "default"


def canonical(spelling: str) -> str:
    """The new spelling of `spelling` (an alias resolves), or ValueError."""
    return parse(spelling).spelling
