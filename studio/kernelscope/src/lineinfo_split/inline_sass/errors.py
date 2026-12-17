"""The one refusal type of the inline-SASS engine: a short machine-readable ``code``
(docs/INLINE_SASS_CONTRACT.md §4.1, §7, §8), a message naming cause and fix, structured ``detail``, and the
fix alone as ``hint`` when the refusal knows one the author can follow."""
from __future__ import annotations

from typing import Any, Dict, Optional


class InlineSassError(ValueError):
    """A named, fail-closed refusal. Never a silent fallback."""

    def __init__(self, code: str, message: str, *, line: Optional[int] = None,
                 col: Optional[int] = None, detail: Optional[Dict[str, Any]] = None,
                 hint: Optional[str] = None):
        self.code = str(code)
        self.hint = hint
        self.line = line
        self.col = col
        self.detail: Dict[str, Any] = dict(detail or {})
        where = ""
        if line is not None:
            where = f"line {line}" + (f":{col}" if col is not None else "") + ": "
        super().__init__(f"{where}{message}")
        self.message = str(message)

    def to_payload(self) -> Dict[str, Any]:
        """Wire shape for CLI/serve reports."""
        out: Dict[str, Any] = {"code": self.code, "error": str(self)}
        if self.line is not None:
            out["line"] = self.line
        if self.col is not None:
            out["col"] = self.col
        if self.detail:
            out["detail"] = self.detail
        if self.hint:
            # the serve's reply carries it as its own hint (inline_sass_ops._engine_refusal)
            out["hint"] = self.hint
        return out


# stage -> InlineSassResult.code (§9)
STAGE_CODES = {
    "syntax": "REFUSED_SYNTAX",
    "compile": "REFUSED_COMPILE",
    "match": "REFUSED_MATCH",
    "bind": "REFUSED_BIND",
    "patch": "REFUSED_PATCH",
    "sched": "REFUSED_SCHED",
    "oracle": "REFUSED_ORACLE",
    "accept": "REFUSED_ACCEPT",
    "unavailable": "REFUSED_UNAVAILABLE",
    # a block without an `else { ... }` has no reference twin (docs/INLINE_SASS.md §14)
    "ref": "REFUSED_REF",
    # answered before anything compiles, and the fix is a build flag, not the block
    "arch": "REFUSED_ARCH",
}

# From sm_90 the global-memory descriptor is a named desc[URn] operand. Below it only the hidden-descriptor
# arches (sm_80/86/87/89) are served, with the limits of docs/INLINE_SASS.md §22.
MIN_SM = 90
MIN_HIDDEN_DESC_SM = 80


def _hidden_desc_served(arch):
    """``(ok, why)`` below ``MIN_SM``: served when regflow calls it a hidden-descriptor arch and sass-isa's
    fleet serves it. The regflow import happens only for such a build."""
    from rsi_core.arches import ALL_ARCHS, canonical_arch
    from . import regflow_edge as _rf
    canon = canonical_arch(arch)
    try:
        # the raw spelling is what reaches regflow downstream, so it must be recognised too
        hidden = _rf.is_hidden_desc_arch(arch)
        canon_hidden = bool(canon) and _rf.is_hidden_desc_arch(canon)
    except InlineSassError as e:
        return False, (f"inline SASS on {arch} needs regflow to decode the "
                       f"hidden global-memory descriptor, and it is not available: {e}")
    fleet = [a for a in ALL_ARCHS if _rf.is_hidden_desc_arch(a)]
    if canon_hidden and not hidden:
        return False, (f"inline SASS: spell the arch {canon}, not {arch!r}: "
                       f"below sm_90 the register model reads the hidden "
                       f"descriptor only under the fleet spelling.")
    if hidden and canon in ALL_ARCHS:
        return True, None
    served = ", ".join(fleet + ["sm_90a or newer"])
    if hidden:
        return False, (f"inline SASS is not supported on {arch}: it is not "
                       "in the sass-isa fleet (rsi_core.arches), so there is no schema, R/W "
                       f"tier, or scheduler floors and laws for it. Build for {served}.")
    return False, (f"inline SASS is not supported on {arch}. Build for "
                   f"{served}.")


def arch_supported(arch):
    """``(ok, why)``: is inline SASS available on ``arch``? Asked before nvcc runs."""
    from rsi_core.distribution import advanced_refusal
    if why := advanced_refusal(arch):
        return False, why
    if not arch or not isinstance(arch, str):
        return False, "inline SASS needs a target arch; none was given"
    digits = "".join(c for c in arch.split("_", 1)[-1] if c.isdigit())
    if not digits:
        return False, f"inline SASS: {arch!r} is not an sm_NN target"
    if int(digits) < MIN_HIDDEN_DESC_SM:
        return False, (f"inline SASS is not supported before sm_80 "
                       f"(this build targets {arch}). Build for sm_80 or newer.")
    if int(digits) < MIN_SM:
        return _hidden_desc_served(arch)
    return True, None


def exact_refusal(arch, *, advice=True):
    """The words ``exact`` gets on ``arch``, or None where it is served; the driver and patch boundary both
    ask it. Exact's law batches cover none of the hidden-descriptor arches (owner ruling, floor-arch
    2026-10-10), so there exact refuses; a regflow that cannot answer refuses it below sm_90 too.
    ``advice=False`` leaves out the modes to use instead, for a caller (force) already in one of them."""
    from rsi_core.distribution import advanced_refusal
    if why := advanced_refusal(arch):
        return why
    from rsi_core.arches import canonical_arch
    canon = canonical_arch(arch) if isinstance(arch, str) else None
    if canon is not None and int("".join(c for c in canon if c.isdigit())) >= MIN_SM:
        return None
    from . import regflow_edge as _rf
    try:
        hidden = canon is None or _rf.is_hidden_desc_arch(canon)
    except InlineSassError:
        hidden = True
    if not hidden:
        return None
    return (f"exact mode has no measured laws on {arch}"
            + ("; use nvidia_mimicry or conservative" if advice else ""))


def hardware_refusal(arch):
    """The words ``sched(hardware)`` gets on ``arch``, or None where it is served. Hardware mode runs only
    where the timing law holds every section it reads (sass-isa tools/stall/hardware_timing.py
    ``supported_arches``), and an inline block also needs NVIDIA's position census, because its label
    names every read the block puts below NVIDIA's contract (``census_arches``). It never falls back
    to another mode."""
    from rsi_core.distribution import advanced_refusal
    if why := advanced_refusal(arch):
        return why
    from rsi_core.arches import canonical_arch
    from ..schedule import stall_modules
    try:
        ht = stall_modules("hardware_timing")["hardware_timing"]
        supported = list(ht.supported_arches())
        served = list(ht.census_arches())
    except Exception as e:      # fail closed: no list, no hardware mode
        return (f"sched(hardware) cannot tell which arches its timing law covers "
                f"({type(e).__name__}: {e}); nothing was built. Use nvidia_mimicry, or fix the "
                "sass-isa checkout (tools/stall, timing/law.json, timing/contract_positions.json)")
    canon = canonical_arch(arch, alias=True) if isinstance(arch, str) else None
    if canon is not None and canon in served:
        return None
    if canon is not None and canon in supported:
        return (f"sched(hardware) is not available on {arch} inline: the block's label must name "
                f"every read it puts below NVIDIA's contract, and only {', '.join(served) or 'no arch'} "
                "has NVIDIA's position census to find them (timing/contract_positions.json). Build for "
                "one of those, or use sched(nvidia_mimicry) (the default)")
    return (f"sched(hardware) is not available on {arch}: the timing law covers hardware mode "
            f"only on {', '.join(served) or 'no arch'}. Build for one of those, or use "
            "sched(nvidia_mimicry) (the default)")


def refusal_words(reply: Any) -> str:
    """An ``inline_sass`` refusal reply as one text, for a caller that passes on a single string
    (kernel_new, propose_version, a checkout's re-apply, reset, the tutorial build): its error, then the
    fix its hint names. It lives outside serve/ so that the tutorial need not import the serve for it."""
    if not isinstance(reply, dict):
        return "refused"
    why = str(reply.get("error") or "refused")
    if not reply.get("hint"):
        return why
    # an error that already holds its fix (the page's words do, the engine's in lower case) does not say it twice
    if str(reply["hint"]).rstrip(". ").lower() in why.lower():
        return why
    # the fix right after the lead's first line, before the error's asides (the probe pointer)
    lead, _nl, rest = why.partition("\n")
    return f"{lead} The fix: {reply['hint']}" + (f"\n{rest}" if rest else "")
