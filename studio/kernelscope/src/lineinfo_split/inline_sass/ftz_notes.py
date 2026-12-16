"""The note a ``__sass__`` row gets when it keeps FP32 denormals in a build that flushes them.

Every build compiles with fast math unless it opts out, and fast math sets ``--ftz=true``, so a block's else body,
compiled with the kernel's flags, uses the ``.FTZ`` forms of its FP32 arithmetic (``FFMA.FTZ``, ``FMNMX.FTZ``). A
block row of such an instruction written without ``.FTZ`` keeps denormals, so the patch can differ from that CUDA on
denormal inputs, and a compare whose inputs hold none never shows it. Writing the row that way on purpose is legal,
so this is a note, never a refusal. Only a block with an else is noted: one without states no reference of its own,
and is often an experiment (the SASS playground keeps denormals on purpose), so a note there would teach agents to
skip notes. The else twin is built only when every block in the file has an else, so the note speaks of the else
body's CUDA, never of a twin that may not exist.

Whether the build flushes comes from the flags nvcc compiled it with: the build's own (the store's ``nvcc_flags``)
with the serve's NVCC_PREPEND_FLAGS and NVCC_APPEND_FLAGS around them (``nvtools.applied_flags``). The note always
names the switch that decided the flush, as written, and where it was set (the default, your nvcc_flags or the
serve's variable). Adding ``.FTZ`` to the rows always works, so the note offers it first. It offers adding ``"--no-
fast-math"`` to the author's own nvcc_flags only for the plain default build, whose own flags and the serve's
variables carry no math switch, and only when adding it stops the flush (``_why_and_fix``). The twin's compiled rows
would say it exactly, but the twin is built only after the patch commits, as a separate build, so they are not there
when the patch's notes are made.

Which rows count: the FP32 arithmetic roots FADD, FMUL, FFMA, FMNMX, FSETP and FSET, their packed two-lane forms
(FADD2, FMUL2, FFMA2), the three-input FMNMX3 and their uniform forms (UFADD, UFFMA, ...), each only where the
arch's ISA data (``sass-isa/schemas/<arch>/modifier_names.json``) lists it with an ``FTZ`` modifier. Builds on
sm_100a (nvcc 13.5), once with ``--use_fast_math`` and once with ``--no-fast-math``, chose them: fast
math gave FADD, FMUL, FFMA, FMNMX, FSETP, FSET, FADD2, FMUL2, FFMA2 and FMNMX3 their ``.FTZ`` form. No quick build
emitted the uniform forms, but a uniform FP32 row keeps denormals just as a vector one does. Fast math did not
choose ``.FTZ`` for the conversions and roundings: ``__double2float_rn`` and ``(double)x`` stayed plain ``F2F``,
``__float2half`` became ``F2FP``, ``rintf`` stayed plain ``FRND``, and an F64 source kept ``F2I`` and ``FRND``
plain. ``floorf`` and the FP32 ``F2I`` forms did take ``.FTZ``, but those differ only when rounding a denormal up or
down, so F2F, F2I and FRND are left out rather than noted wrongly. None of the counted roots takes an F64, F16 or
BF16 type, so every such row is FP32.
"""
from __future__ import annotations

import functools
import json
import os
import re
from typing import Dict, FrozenSet, Iterable, List, Optional, Tuple

from rsi_core.mathmode import NO_FAST_MATH, flush_switch, flushes_denormals, math_mode, with_default_math

from .. import _extern
from ..nvtools import NVCC_ENV_FLAGS, applied_flags
from .conditionals import within, written_rows
from .rawword import canonical_arch

# an FP32 arithmetic root, with a trailing digit (packed FFMA2, three-input FMNMX3) or a leading U (uniform)
_FTZ_ROOT = re.compile(r"U?(?:FADD|FMUL|FFMA|FMNMX|FSETP|FSET)\d?")
# the rows a note names before it counts the rest, so the fix stays in the first 400 characters a brief keeps
ROWS_NAMED = 4


@functools.lru_cache(maxsize=None)
def ftz_roots(arch: str) -> FrozenSet[str]:
    """The counted roots (``_FTZ_ROOT``) that ``arch``'s ISA data lists with an ``FTZ`` modifier; empty when the
    data is not there, so no note is made from a guess."""
    try:
        path = os.path.join(_extern.solver_root(), "schemas", canonical_arch(arch), "modifier_names.json")
        with open(path, "rb") as f:
            data = json.loads(f.read())
    except (_extern.Unresolved, OSError, ValueError):
        return frozenset()
    return frozenset(root for root, rec in data.items()
                     if _FTZ_ROOT.fullmatch(root)
                     and any("FTZ" in (v.get("modifiers") or []) for v in (rec.get("by_variant") or {}).values()))


def _own_flags(nvcc_flags: List[str]) -> Tuple[List[str], bool]:
    """``(the author's own flags, whether the default added fast math)``. The store keeps a build's flags as
    ``with_default_math`` resolved them, so a leading ``--use_fast_math`` the default would have added counts as
    the default's. An author who wrote exactly that first is read the same way, with two effects: the note calls
    their switch "the default", and the fix it offers, their request with ``--no-fast-math`` added, refuses, naming
    the contradiction (rsi_core.mathmode.with_default_math)."""
    if nvcc_flags[:1] == ["--use_fast_math"] and with_default_math(nvcc_flags[1:]) == nvcc_flags:
        return nvcc_flags[1:], True
    return nvcc_flags, False


def _why_and_fix(nvcc_flags: List[str], env: Dict[str, List[str]]) -> Tuple[str, Optional[str]]:
    """``(why, fix)`` for a build that flushes. ``why`` always names the switch that decides it (``flush_switch``:
    the last ``--ftz``, else fast math), as written, and where it was set, and beside it any other source that
    flushes on its own: the author's switch beside a serve's that decides, a serve's beside the default.
    ``fix`` adds ``--no-fast-math`` to the author's own flags, offered only for the plain default build, whose
    own flags and the serve's NVCC_PREPEND_FLAGS and NVCC_APPEND_FLAGS carry no math switch, and only when
    adding it, as the serve applies flags, stops the flush; else None, and ``.FTZ`` on the rows is the way out."""
    pre, post = (env.get(var) or [] for var in NVCC_ENV_FLAGS)
    at, written = flush_switch(applied_flags(nvcc_flags, env))
    own, defaulted = _own_flags(nvcc_flags)
    if at < len(pre) or at >= len(pre) + len(nvcc_flags):
        why = f"{written} in the serve's {NVCC_ENV_FLAGS[0] if at < len(pre) else NVCC_ENV_FLAGS[1]}"
        if flushes_denormals(own):
            why += f", and {flush_switch(own)[1]} in your nvcc_flags"
    elif defaulted and at == len(pre):
        why = "--use_fast_math, the default"
        # a serve variable that flushes on its own is why no flag recipe follows
        for var, flags in zip(NVCC_ENV_FLAGS, (pre, post)):
            if flushes_denormals(flags):
                why += f", and {flush_switch(flags)[1]} in the serve's {var}"
    else:
        why = f"{written} in your nvcc_flags"
    if any(math_mode(flags)["flags"] for flags in (own, pre, post)):
        return why, None
    stops = flushes_denormals(applied_flags(with_default_math(own + [NO_FAST_MATH]), env)) is False
    return why, (f'add "{NO_FAST_MATH}" to your nvcc_flags' if stops else None)


def ftz_notes(manifests: List[Dict], arch: str, nvcc_flags, blocks: Iterable[int],
              env: Optional[Dict[str, List[str]]] = None) -> Dict[int, str]:
    """``{block id: note}`` for each of ``blocks`` (the ones this patch patched) whose rows keep FP32 denormals
    while the build flushes them: ``nvcc_flags`` with ``env`` (``nvtools.env_flags``'s shape, none by default)
    around them. Empty when the build keeps denormals or its flags are unknown."""
    notes = _copy_notes(manifests, arch, nvcc_flags, [(block, ()) for block in blocks], env)
    return {block: note for (block, _dropped), note in notes.items()}


def _copy_notes(manifests: List[Dict], arch: str, nvcc_flags, copies: Iterable[Tuple[int, Tuple]],
                env: Optional[Dict[str, List[str]]] = None) -> Dict[Tuple[int, Tuple], str]:
    """``ftz_notes`` of each of ``copies``, a block and the lines the preprocessor dropped from one copy of it."""
    env = env or {}
    if not isinstance(nvcc_flags, (list, tuple)) or flushes_denormals(applied_flags(nvcc_flags, env)) is not True:
        return {}
    why, fix = _why_and_fix(list(nvcc_flags), env)
    roots, wanted = ftz_roots(arch), list(dict.fromkeys(copies))
    notes = {}
    for man in manifests or []:
        for block in (man or {}).get("blocks") or []:
            for copy in wanted if block.get("ref") else ():
                if copy[0] != block.get("id"):
                    continue
                note = _block_note(block, copy[1], roots, man.get("file"), why, fix)
                if note:
                    notes[copy] = note
    return notes


def _block_note(block: Dict, dropped: Iterable, roots: FrozenSet[str], file: Optional[str], why: str,
                fix: Optional[str]) -> Optional[str]:
    try:
        rows = written_rows([(int(r["line"]), str(r["text"])) for r in block.get("body") or []],
                            block.get("segments") or [])
    except Exception:                   # noqa: BLE001  the build parsed it; a note is never worth a refusal
        return None
    keep = [r for r in rows
            if r.kind == "insn" and r.word is None and r.opcode
            and r.opcode.split(".")[0] in roots and "FTZ" not in r.opcode.split(".")[1:]
            and not within(dropped, r.line)]
    if not keep:
        return None
    where = f"{file}:{block.get('line')}" if file else f"line {block.get('line')}"
    forms = ", ".join(dict.fromkeys(r.opcode.split(".")[0] + ".FTZ" for r in keep))
    said = [f"line {r.line} `{r.source_text or r.text}`" for r in keep[:ROWS_NAMED]]   # as written, parts too
    if len(keep) > ROWS_NAMED:
        said.append(f"{len(keep) - ROWS_NAMED} more")
    named = said[0] if len(said) == 1 else ", ".join(said[:-1]) + " and " + said[-1]
    # the fix first: a build's brief keeps only a note's first 400 characters
    return (f"block {block.get('id')} at {where}: add .FTZ ({forms}){f' or {fix}' if fix else ''}, unless you "
            f"mean it: {named} "
            f"keep{'s' if len(keep) == 1 else ''} FP32 denormals, but this build flushes them ({why}), so the "
            "block's else CUDA compiles to the .FTZ forms and the patch can differ from it on denormal inputs")


def add_notes(res, manifests: List[Dict], arch: str, nvcc_flags, env: Optional[Dict[str, List[str]]] = None) -> None:
    """Put the notes of ``res``'s patched blocks (``ftz_notes``) in its warnings and in each instance report of
    the block, where a build's reply reads the blocks' own warnings (serve/catalog_ops.py:block_warnings)."""
    instances = [i for i in getattr(res, "instances", None) or [] if isinstance(i, dict)]
    copies = [(i.get("block"), tuple((first, last) for first, last in i.get("dropped_lines") or ())) for i in instances]
    notes = _copy_notes(manifests, arch, nvcc_flags, copies, env)
    if not notes:
        return
    if not isinstance(getattr(res, "warnings", None), list):
        res.warnings = []
    res.warnings.extend(dict.fromkeys(notes.values()))      # in place: a deferred mode diff appends to this same list
    for inst, copy in zip(instances, copies):
        if copy in notes:
            inst.setdefault("warnings", []).append(notes[copy])
