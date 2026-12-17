"""Virtual SASS for a whole-function text edit: expand, allocate, and stamp the register count.

The one implementation behind KernelScope's ``sass_textedit``, ``kbox sass text-edit`` and the KernelBox
MCP's ``sass_textedit`` (studio/kernelscope/docs/VSASS.md). ``preprocess`` turns text with virtual
registers into concrete SASS for ``kerneltools.sassedit.textedit_cubin``: the pool first, then precise
live-union holes, then growth. ``stamp_regcount`` raises the declared count an allocation needs after the
apply.
"""
from __future__ import annotations

import re
from typing import Callable, Optional

__all__ = ["sass_rw_parsers", "cuobjdump_regcount", "preprocess", "ladder", "stamp_regcount",
           "OPTION_KEYS", "PRESSURE_MODES", "check_options", "NO_OCCUPANCY"]

#: the options a caller may pass (the serve's ``vsass`` object; kbox's flags)
OPTION_KEYS = ("on_pressure", "precise", "dry_run", "block_threads")
PRESSURE_MODES = ("strict", "grow", "fail", "rename")

#: the occupancy advice of a caller that knows no launch: a regcount raise reports this
NO_OCCUPANCY = {"unknown": "no launch is known here, so the occupancy change is not computed"}

_HSASS_ORIGIN_RE = None     # lazy: compiled in sass_rw_parsers

# A label and an instruction on one line (`.L_x_22: [0x10] IADD3 ...`, `[0x10] .L_x_22: IADD3 ...` or
# `.L_x_22: /*0010*/ IADD3 ...`, pasted from an nvdisasm listing), read with its block comments blanked.
# nvdisasm prints a label on its own line and the editable text reads one only there, so the footprint
# parsers would count the instruction as touching no register, and the allocator could hand its
# registers to a virtual one.
_LABEL_THEN_CODE = re.compile(
    r"^\s*(?:\[(?:NEW|new|0x[0-9a-fA-F]+|\d+)\]\s*(?:\{[^{}]*\}\s*)?)?"    # an origin tag, a control span
    r"[A-Za-z_.$][\w.$]*:\s*[^\s/]")


def _without_block_comments(line: str) -> str:
    """``line`` with each closed ``/* ... */`` blanked, in one pass (a regex retried at every
    unclosed ``/*`` takes time quadratic in the line)."""
    out, at = [], 0
    while True:
        start = line.find("/*", at)
        end = line.find("*/", start + 2) if start >= 0 else -1
        if end < 0:
            return "".join(out) + line[at:]
        out += [line[at:start], " "]
        at = end + 2


def _refuse_label_with_code(line: str, masked: Optional[str] = None) -> None:
    """``masked``: the line with the whole text's block comments blanked, when the caller has the text."""
    from . import vsass as _vs
    if _LABEL_THEN_CODE.match(_without_block_comments(line)):
        raise _vs.VsassError(
            f"{_vs.show_code(line, masked).strip()!r} holds a label and an instruction: put the label on a line of "
            "its own")


def check_options(opts) -> Optional[str]:
    """Why ``opts`` is not a valid options object, or None."""
    if not isinstance(opts, dict):
        return ("'vsass' must be an object ({on_pressure: strict|grow|fail|rename, precise: bool, "
                "dry_run: bool, block_threads: int}) or absent")
    unknown = sorted(set(opts) - set(OPTION_KEYS))
    if unknown:
        return f"unknown 'vsass' option(s) {unknown} — known: {', '.join(OPTION_KEYS)}"
    checks = (
        ("dry_run", lambda v: isinstance(v, bool),
         "'vsass.dry_run' must be a boolean (true runs expansion + the allocation ladder and returns "
         "the report WITHOUT touching the cubin)"),
        ("on_pressure", lambda v: v in PRESSURE_MODES,
         "'vsass.on_pressure' must be one of strict|grow|fail|rename"),
        ("precise", lambda v: isinstance(v, bool), "'vsass.precise' must be a boolean"),
        ("block_threads", lambda v: isinstance(v, int) and not isinstance(v, bool) and 1 <= v <= 1024,
         "'vsass.block_threads' must be an integer in 1..1024"),
    )
    for key, accepts, error in checks:
        if key in opts and not accepts(opts[key]):
            return error
    return None


def sass_rw_parsers():
    """Register and predicate footprint parsers over one memoized
    sass_rw.classify call. Virtual registers are masked to RZ/URZ/PT/UPT
    (predicates first, so register matching cannot eat their sentinels), and an
    unknown opcode refuses rather than allocating on guessed liveness."""
    import re as _re
    global _HSASS_ORIGIN_RE
    if _HSASS_ORIGIN_RE is None:
        # the origin token and an optional control span: not SASS
        _HSASS_ORIGIN_RE = _re.compile(
            r"^\s*\[(?:NEW|new|0x[0-9a-fA-F]+|\d+)\]\s*(?:\{[^{}]*\}\s*)?")
    import kerneltools.sassedit as se
    rw = se.load_sass_rw()
    from . import vsass as _vs
    num = _re.compile(r"^(UR|R)(\d+)$")
    pnum = _re.compile(r"^(UP|P)(\d+)$")
    memo: dict = {}

    def _footprint(line):
        hit = memo.get(line)
        if hit is not None:
            return hit
        _refuse_label_with_code(line)
        code = _HSASS_ORIGIN_RE.sub("", line.split("//")[0]).strip()
        if (not code or code.startswith("#") or code.startswith(".")
                or code.endswith(":")):
            memo[line] = empty = (set(), set(), set(), set())
            return empty
        code = _vs.VPRED_RE.sub(
            lambda m: "UPT" if m.group(1) == "UVP" else "PT", code)
        code = _vs.VREG_RE.sub(
            lambda m: "URZ" if _vs.CLASS_FILE[m.group(1)] == "UR" else "RZ",
            code)
        cls = rw.classify(code)
        if cls.unknown:
            # GPR-free control ops missing from RULES touch only B-registers and
            # a guard predicate, so an empty GPR footprint is exact
            root = code.split()[0].lstrip("@!").split(".")[0] \
                if code.split() else ""
            if root.lstrip("UP0123456789") == "" and len(code.split()) > 1:
                root = code.split()[1].split(".")[0]   # guarded: @!P1 BSYNC…
            if root not in ("BSYNC", "BREAK", "KILL"):
                raise _vs.VsassError(
                    f"cannot prove the free pool: sass_rw does not know "
                    f"{code.split()[0] if code.split() else code!r} — "
                    "allocation refused (fail-closed)")
        rs, urs, ps, ups = set(), set(), set(), set()
        for nm in (cls.reads | cls.writes):
            m = num.match(nm)
            if m is not None:
                (urs if m.group(1) == "UR" else rs).add(int(m.group(2)))
                continue
            m = pnum.match(nm)
            if m is not None:
                # guard predicates count as reads (@!P3 …): the whole-row footprint
                (ups if m.group(1) == "UP" else ps).add(int(m.group(2)))
        memo[line] = out = (rs, urs, ps, ups)
        return out

    # copies, so a caller mutating a set cannot break a pool built by union
    def parse(line):
        rs, urs, _ps, _ups = _footprint(line)
        return set(rs), set(urs)

    def parse_preds(line):
        _rs, _urs, ps, ups = _footprint(line)
        return set(ps), set(ups)

    return parse, parse_preds


def cuobjdump_regcount(base: str, function: str) -> "Optional[int]":
    """The resource-usage register count from cuobjdump, or None."""
    import re as _re
    import subprocess
    try:
        import kerneltools.sassedit as se
    except ImportError:
        return None
    # locate_cuobjdump refuses with SystemExit when no cuobjdump resolves, and that refusal
    # stands: an unknown count would leave the top registers unreserved
    cu = str(se.locate_cuobjdump())
    try:
        p = subprocess.run([cu, "--dump-resource-usage", base],
                           capture_output=True, text=True, timeout=30)
        if p.returncode != 0:
            return None
        cur_fn = None
        for ln in p.stdout.splitlines():
            fm = _re.search(r"Function\s*:?\s*(\S+)", ln)
            if fm:
                cur_fn = fm.group(1).rstrip(":")
            rm = _re.search(r"\bREG\s*:\s*(\d+)", ln)
            if rm and cur_fn == function:
                return int(rm.group(1))
        return None
    except (OSError, subprocess.SubprocessError):   # the tool could not run, or timed out
        return None


def _own_tiers(arch: str):
    """The solver's sass_rw with ``arch``'s R/W tiers loaded (the caller holds ``vsass_rw.LOCK``)."""
    from . import vsass_rw as _rw
    rw = _rw.sass_rw()
    _rw.load_tiers(arch, rw)
    return rw


def preprocess(base: str, function: str, text: str, opts: dict, *,
               parsers: Optional[Callable] = None,
               regcount_reader: Optional[Callable] = None,
               occupancy: Optional[Callable] = None,
               tiers: Optional[Callable] = None):
    """Expand and allocate virtual SASS -> (text, report, wanted regcount). A
    raise must reach both regcount sites before the oracle. VsassError carries
    the line. ``parsers`` (default :func:`sass_rw_parsers`) and ``regcount_reader``
    (default :func:`cuobjdump_regcount`) are the caller's seams;
    ``occupancy(base, function, before, after, opts)`` advises on a regcount raise
    (default :data:`NO_OCCUPANCY`); ``tiers(arch)`` loads the arch's R/W tiers under
    ``vsass_rw.LOCK`` and returns the sass_rw module that holds them, which the width
    model then reads (a ``vsass_rw.TierError`` when they do not load)."""
    from . import vsass, vsass_expand
    file_opts: dict = {}
    masked: list = []
    lines, env = vsass_expand.expand(text, options=file_opts, masked=masked)
    # named vregs are allocator input, not file options
    aliases = file_opts.pop("vreg_aliases", None)
    joined = "\n".join(lines)
    report = {"env": env, "expanded_lines": len(lines)}
    if file_opts:
        report["file_options"] = dict(file_opts)
    code_only = "\n".join(ln.split("//")[0] for ln in lines)
    if not (vsass.VREG_RE.search(code_only)
            or vsass.VPRED_RE.search(code_only)):
        # predicate-only virtual edits allocate too; expansion-only text does not
        report["mapping"] = {}
        return joined, report, None
    import kerneltools.sassedit as se
    with open(base, "rb") as f:
        cub = f.read()
    regcount = se.declared_regcount(cub, kernel=function) or None
    if regcount is None:
        # EIATTR-backed
        regcount = (regcount_reader or cuobjdump_regcount)(base, function)
    # precedence: explicit API option > in-file directive > default
    mode = str(opts.get("on_pressure")
               or file_opts.get("on_pressure") or "strict")
    if mode not in PRESSURE_MODES:
        raise vsass.VsassError(f"on_pressure {mode!r} not in "
                               "strict/grow/fail/rename")
    want_precise = (opts.get("precise") if "precise" in opts
                    else file_opts.get("precise", True)) is not False
    if mode == "rename" and not want_precise:
        # rename evicts webs through precise regflow, so it needs precise
        raise vsass.VsassError(
            "on_pressure='rename' frees a register by evicting an existing "
            "web through the precise (regflow) stage, but precise is "
            "disabled — enable precise, or use strict/grow/fail")
    # a refusal no tier of the ladder may take as pressure: the precise tier reads lines its own way
    for line, code in zip(lines, masked):
        _refuse_label_with_code(line, code)
    # pool, then precise live-union holes, then growth, with one parser pair
    parse, parse_preds = (parsers or sass_rw_parsers)()
    # operand widths (pairs, quads, MMA, TMA coordinates) come from the arch
    # model under the tier lock: suffixes alone under-claim
    from pathlib import Path as _P
    try:
        arch = se.sched_arch_for_sm(se.sm_from_cubin(_P(base)))
    except Exception:
        arch = None
    if not arch:
        raise vsass.VsassError(
            "unknown operand width: the cubin's SM arch is unreadable, so no "
            "R/W model can size the virtual registers' operands — "
            "allocation refused (fail-closed)", code="unknown_operand_width")
    from . import vsass_rw as _rw
    with _rw.LOCK:
        from . import vsass_widths as _widths
        try:
            # the width model reads the very module whose tiers were just loaded
            widths = _widths.width_fn(arch, rw=(tiers or _own_tiers)(arch))
        except _rw.TierError as e:
            raise vsass.VsassError(
                f"unknown operand width: the {arch} R/W model did not load "
                f"({e}), and the width suffix alone under-claims — "
                "allocation refused (fail-closed)",
                code="unknown_operand_width") from None
        _widths.check_scratch_text(text, widths, _widths.kind_index(arch) or ())
        hidden_urs = _hidden_ur_reads(cub, function, arch, lines)
        alloc, precise_info = ladder(
            vsass, lines, regcount, mode, vsass.reserved_r(regcount), parse, parse_preds,
            aliases, want_precise, widths, base, function, arch,
            hidden_ur_reads=hidden_urs)
    report.update({
        # names as the author wrote them (Q1.y)
        "mapping": {vsass.show(k): v for k, v in alloc.mapping.items()},
        "mode": alloc.mode,
        "regcount": {"before": regcount, "after": alloc.regcount_after},
    })
    if alloc.aliases:
        report["aliases"] = {n: dict(a, vreg=vsass.show(a.get("vreg", "")))
                             for n, a in alloc.aliases.items()}
    if alloc.bank_conflict_rows:
        # bank preference orders legal targets; reported, never a gate
        report["bank"] = {"model": alloc.bank_model,
                          "conflict_rows": {
                              vsass.show(k): v
                              for k, v in alloc.bank_conflict_rows.items()}}
    if precise_info is not None:
        if alloc.evidence:
            # audit target count 0: a group member implied by its base query
            precise_info = dict(precise_info, evidence={
                vsass.show(k): v for k, v in alloc.evidence.items()})
        report["precise"] = precise_info
    if alloc.renamed_rows:
        # rename rewrote existing rows: kept in the reply and the history
        report["renamed_rows"] = [{"index": i, "old": vsass.show_code(old), "new": vsass.show_code(new)}
                                  for i, old, new in alloc.renamed_rows]
        report["renamed_row_count"] = len(alloc.renamed_rows)
    want = None
    if alloc.regcount_after and (regcount is None
                                 or alloc.regcount_after > regcount):
        # the budget already holds the highest register + 3 (cap 255)
        want = alloc.regcount_after
        report["regcount"]["after"] = want
        report["occupancy"] = (
            (occupancy(base, function, regcount, want, opts) if occupancy is not None
             else dict(NO_OCCUPANCY))
            if regcount is not None else
            {"unknown": "the base cubin declares no readable register "
                        "count (neither sh_info nor cuobjdump), so the "
                        "before/after occupancy cannot be compared"})
    return "\n".join(alloc.lines), report, want


def _hidden_ur_reads(cub: bytes, function: str, arch: Optional[str], lines: List[str]) -> Dict[int, tuple]:
    """``{row_idx: (URk, ...)}`` from base cubin words for lines originating from base rows on
    ``HIDDEN_ARCHES``."""
    import re as _re
    try:
        from kerneltools.sassedit import cubin as _cubin, hidden_desc as _hd
        if not _hd.is_hidden_desc_arch(arch):
            return {}
        insts = _cubin.Cubin(cub).instructions(function)
        words_by_pc = {idx * _cubin.INSTR_BYTES: int.from_bytes(enc, "little") for idx, _foff, enc in insts}
    except Exception:  # noqa: BLE001
        return {}
    origin_re = _re.compile(r"^\s*\[(0x[0-9a-fA-F]+|\d+)\]\s*(?:\{[^{}]*\}\s*)?(.*)$")
    texts, words, idxs = [], [], []
    for li, ln in enumerate(lines):
        m = origin_re.match(ln.split("//")[0])
        if m is None:
            continue
        word = words_by_pc.get(int(m.group(1), 0))
        if word is not None:
            idxs.append(li)
            texts.append(m.group(2))
            words.append(word)
    if not texts:
        return {}
    raw = _hd.hidden_ur_reads_for_words(texts, words, arch)
    return {idxs[i]: urs for i, urs in raw.items()}


def ladder(vsass, lines, regcount, mode, reserve, parse, parse_preds,
           aliases, want_precise, widths, base, function, arch,
           hidden_ur_reads=None):
    """Pool, then precise holes, then growth -> (allocation, precise info).
    Width errors never escalate: neither reuse nor growth fixes an operand width."""
    from . import vsass_precise
    alloc = None
    precise_info = None
    # a raised count moves the reserve up with it, except an old reserved register at or below the highest one the text
    # names, which the count must still back. A row the parser cannot read may name any, so then both stay reserved,
    # and the pool's own refusal of that row still leads to the precise stage.
    try:
        named = max((r for ln in lines for r in parse(ln)[0] if r < vsass.MAX_R), default=-1)
    except vsass.VsassError:
        named = vsass.MAX_R
    grown = vsass.reserved_r(regcount, grown=mode == "grow", highest_named=named)
    try:
        alloc = vsass.allocate(
            lines, regcount=regcount,
            on_pressure="strict" if mode == "grow" else mode,
            reserve_r=reserve, parse=parse, parse_preds=parse_preds,
            aliases=aliases, widths=widths, arch=arch,
            hidden_ur_reads=hidden_ur_reads)
    except vsass.VsassError as pool_err:
        if pool_err.code in vsass.WIDTH_CODES:
            raise
        if want_precise:
            try:
                alloc = vsass.lowest_count(lambda r: vsass_precise.allocate_precise(
                    lines, regcount=regcount, arch=arch, function=function,
                    on_pressure=mode, reserve_r=r,
                    parse_preds=parse_preds, aliases=aliases),
                    reserve, grown, refusals=(vsass.VsassError, vsass_precise.PreciseFallback))
                precise_info = {"used": True, "arch": arch}
            except vsass_precise.PreciseFallback as pf:
                precise_info = {"used": False, "fallback": pf.reason}
                if mode != "grow":
                    err = vsass.VsassError(
                        f"{pool_err} [precise unavailable: {pf.reason}]")
                    err.line = pool_err.line
                    raise err from None
            except vsass.VsassError:
                precise_info = {"used": False}
                if mode != "grow":
                    raise                 # precise RAN: its refusal is truer
        elif mode != "grow":
            raise
        if alloc is None:                 # grow's last resort: fresh regs
            alloc = vsass.lowest_count(lambda r: vsass.allocate(
                lines, regcount=regcount, on_pressure="grow",
                reserve_r=r, parse=parse, parse_preds=parse_preds,
                aliases=aliases, widths=widths, arch=arch,
                hidden_ur_reads=hidden_ur_reads), reserve, grown)
    return alloc, precise_info


def stamp_regcount(patched: bytes, want: Optional[int], kernel: str) -> bytes:
    """``patched`` declaring at least ``want`` registers for ``kernel``, in both the EIATTR and sh_info
    (the driver reads the EIATTR, and a mismatch can trap). Raise only, never below a count the concrete
    operands need; ``want`` None returns the bytes unchanged."""
    if want is None:
        return patched
    import kerneltools.sassedit as se
    have = se.declared_regcount(patched, kernel=kernel)
    if not have or want > have:
        patched = se.set_regcount_bytes(patched, want, kernel=kernel)
    return patched
