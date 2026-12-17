"""Operand widths and register files for vsass tokens (studio/kernelscope/docs/INLINE_SASS_GROUPS.md
§4).

``vsass.allocate`` reads a width from the text suffix alone, which under-claims where the suffix is silent
(``CS2R V0, SR_CLOCKLO`` writes a pair, a TMA coordinate reads 3-7 URs). :func:`width_fn` classifies each
row with sass_rw instead, re-spaced so no operand reaches another's block, and takes the register file
from the schema. sass_rw keeps one set of module globals, so the caller holds ``vsass_rw.LOCK`` with the
arch's tiers loaded for the whole allocation.
"""
from __future__ import annotations

import copy
import json
import os
import re
from functools import lru_cache
from typing import Any, Callable, Collection, Dict, List, Optional, Set, Tuple

__all__ = ["width_fn", "classify_fixed", "slot_files", "kind_index", "schema_stamp", "fits_exactly", "width_message",
           "taken_note", "scratch_probes", "check_scratch_text", "judge_part", "other_scratch",
           "unknown_width_message", "scattered_message", "scratch_taken"]


# WORKAROUND (design §4 rule 5) for a sass_rw producer defect: `c[bank][URn+imm]` indexes with one 32-bit
# register, but sass_rw's learned/synth tiers read URn:URn+1 on some arches (sm_90a ULDC, sm_100a/103a
# LDCU). Delete this and its twin in width_fn once sass_rw reads one register there.
_CONST_INDEX_RE = re.compile(
    r"(?<![\w.])cx?\s*\[[^\[\]]*\]\s*\[\s*UR(\d+)\b")
_UR_NUM_RE = re.compile(r"\bUR(\d+)\b")


def classify_fixed(rw: Any, text: str) -> Any:
    """``rw.classify(text)`` with the index over-read removed: ``URn+1`` leaves the reads only when a probe,
    the index moved to a far unit ``URm``, reads ``URm+1`` and no longer ``URn+1``."""
    cls = rw.classify(text)
    hits = list(_CONST_INDEX_RE.finditer(text))
    if not hits:
        return cls
    reads = set(cls.reads)
    touched = {int(n) for n in _UR_NUM_RE.findall(text)}
    for nm in reads | set(cls.writes):
        m = re.fullmatch(r"UR(\d+)", nm)
        if m:
            touched.add(int(m.group(1)))
    drop: Set[str] = set()
    for h in hits:
        n = int(h.group(1))
        if f"UR{n + 1}" not in reads:
            continue
        probe = next((m for m in range(60, -1, -4) if not {m, m + 1} & touched), None)
        if probe is None:
            continue
        ptext = text[:h.start(1)] + str(probe) + text[h.end(1):]
        try:
            pc = rw.classify(ptext)
        except Exception:
            continue                       # the probe proves nothing
        if getattr(pc, "unknown", False):
            continue
        if f"UR{probe + 1}" in pc.reads and f"UR{n + 1}" not in pc.reads:
            drop.add(f"UR{n + 1}")
    if not drop:
        return cls
    out = copy.copy(cls)
    out.reads = reads - drop
    return out


_ANY_REG = re.compile(r"\b(UR|UP|R|P)(\d+|Z|T)\b")
_WILD_RE = re.compile(r"\bVV\d+\b")
_PRED_FILE = re.compile(r"U?PR")
# kinds that are a bracketed address although their name has no bracket
_BARE_TEMPLATES = frozenset({"RI", "URI", "RURI", "RUR"})
_FILE_LETTERS = re.compile(r"UR|R")


def _is_template(kind: str) -> bool:
    return "[" in kind or kind in _BARE_TEMPLATES


def _template_files(kind: str) -> List[str]:
    """The register files a template kind holds, in order: ``desc[UR][RI]`` -> UR, R."""
    return _FILE_LETTERS.findall(re.sub(r"^[a-z]+", "", kind))


def _fit(tok: str, kind: str) -> int:
    """tools/isa_atlas.py ``_token_fits`` (also in viewer/inline_copy.js), except that a virtual token
    ``VV<n>`` fits a bare R or UR slot alike: which one it may take is the question."""
    t = re.sub(r"^[-!~|]+", "", tok.strip())
    reg = _ANY_REG.match(t)
    if kind in ("P", "UP"):
        if _PRED_FILE.fullmatch(t):
            return 2 if t.startswith("U") == (kind == "UP") else 1
        if reg and reg.group(1) in ("P", "UP") and _ANY_REG.fullmatch(t):
            return 2 if reg.group(1) == kind else 1
        return 0
    if kind in ("R", "UR"):
        if t.startswith("["):
            t = t[1:]
            reg = _ANY_REG.match(t)
        if _WILD_RE.match(t):
            return 2
        if reg and reg.group(1) == kind:
            return 2
        return 1 if "[" in t and (any(k == kind for k, _ in _ANY_REG.findall(t)) or _WILD_RE.search(t)) else 0
    if kind in ("I", "FI"):
        return 2 if re.match(r"^\[?[-+]?(0x[0-9a-fA-F]+|\d|INF|QNAN|NAN)", t) else 0
    if _is_template(kind):
        prefix = kind.split("[")[0] if "[" in kind and not kind.startswith("[") else ""
        if t.startswith(prefix + "["):
            return 2
        if "[" in t:
            return 1
        files = set(_template_files(kind))
        if _WILD_RE.fullmatch(t):
            return 1
        return 1 if reg and _ANY_REG.fullmatch(t) and reg.group(1) in files else 0
    return 1


def _align(samp: List[str], kinds: List[str]) -> Optional[List[Optional[str]]]:
    """tools/isa_atlas.py ``_align_sample`` with :func:`_fit`: per schema operand its printed token or None
    (prints omit sentinel operands); None when nothing matches."""
    n, m = len(samp), len(kinds)
    if n > m:
        return None
    if n == m:
        return list(samp) if all(_fit(t, k) for t, k in zip(samp, kinds)) else None
    neg = float("-inf")
    best = [[neg] * (m + 1) for _ in range(n + 1)]
    best[n][m] = 0.0
    for i in range(n, -1, -1):
        for j in range(m - 1, -1, -1):
            if m - j < n - i:
                continue
            skip = best[i][j + 1]
            take = neg
            if i < n:
                f = _fit(samp[i], kinds[j])
                if f and best[i + 1][j + 1] > neg:
                    take = f + best[i + 1][j + 1]
            best[i][j] = max(take, skip)
    if best[0][0] == neg:
        return None
    out: List[Optional[str]] = []
    i = 0
    for j in range(m):
        f = _fit(samp[i], kinds[j]) if i < n else 0
        if f and best[i + 1][j + 1] > neg \
                and f + best[i + 1][j + 1] >= best[i][j + 1]:
            out.append(samp[i])
            i += 1
        else:
            out.append(None)
    return out if i == n else None


def _schema_path(arch: str) -> Optional[str]:
    try:
        from rsi_core import paths as _paths
        root = _paths.unit_root("sass-isa")
    except Exception:
        return None
    p = os.path.join(root, "schemas", arch, "schema.json")
    return p if os.path.isfile(p) else None


def _kind_index_store():
    try:
        from rsi_core import identity
    except ImportError:
        return None, None
    root = identity.cache_root()
    if root is None:
        return None, None
    return identity, identity.Store(os.path.join(root, "vsass-kind-index"))


def _compute_kind_index(path: str) -> Dict[str, Tuple[Tuple[str, ...], ...]]:
    with open(path, encoding="utf-8") as fh:
        schema = json.load(fh)
    out: Dict[str, List[Tuple[str, ...]]] = {}
    for vk, v in (schema.get("variants") or {}).items():
        base = v.get("base_name") or vk.split("_", 1)[0]
        kinds = tuple(str(o.get("kind") or "?")
                      for o in (v.get("operands") or [])
                      if o.get("emit") != "never")
        lst = out.setdefault(base, [])
        if kinds not in lst:
            lst.append(kinds)
    return {k: tuple(v) for k, v in out.items()}


@lru_cache(maxsize=8)
def _kind_index_at(path: str, _sig: Tuple[int, ...]
                   ) -> Dict[str, Tuple[Tuple[str, ...], ...]]:
    """base mnemonic -> the printable operand kinds of each schema variant."""
    identity, store = _kind_index_store()
    if store is not None:
        cached = store.get(path)
        if isinstance(cached, dict):
            return {k: tuple(tuple(x) for x in v) for k, v in cached.items()}
        with identity.reading() as reading:
            identity.note(path)
            out = _compute_kind_index(path)
        store.put(path, reading.capture(), out)
        return out
    return _compute_kind_index(path)


def _stamp(path: str) -> Tuple[str, Tuple[int, ...]]:
    """``path``'s real path and stat signature (rsi_core.treewalk.stat_sig: device, inode, size, mtime and ctime
    in ns). A same-size file swapped in with its mtime kept (rsync -t, cp -p) still has another inode or ctime."""
    from rsi_core import treewalk
    return os.path.realpath(path), treewalk.stat_sig(os.stat(path))


def schema_stamp(arch: str) -> Optional[Tuple[str, Tuple[int, ...]]]:
    """The schema file kind_index reads, as (real path, stat signature); None when there is none. A caller
    that keeps work done on the widths compares stamps to see the file change, as kind_index does."""
    path = _schema_path(arch)
    if path is None:
        return None
    return _stamp(path)


def kind_index(arch: str) -> Optional[Dict[str, Tuple[Tuple[str, ...], ...]]]:
    path = _schema_path(arch)
    if path is None:
        return None
    from rsi_core import treewalk
    real, sig = _stamp(path)
    if not treewalk.is_settled(sig):
        # changed within the racy window, where a same-size rewrite in the same clock tick keeps the signature:
        # read past the memo, through the content-checked store (rsi_core.identity's guard, RACY_NS)
        return _kind_index_at.__wrapped__(real, sig)
    return _kind_index_at(real, sig)


_OP_TOKEN_RE = re.compile(r"\b(?:VV(\d+)|(UR|R)(\d+|Z))\b")


def slot_files(arch: str, root: str, operands: List[str]
               ) -> Optional[List[List[Optional[str]]]]:
    """Per operand, per register token: the register file every fitting schema variant of ``root`` takes
    there, or None where they differ or cannot be matched one to one. None overall when no variant fits or
    the schema is unavailable."""
    index = kind_index(arch)
    if index is None:
        return None
    variants = index.get(root)
    if not variants:
        return None
    toks_per_op = [[m for m in _OP_TOKEN_RE.finditer(op)] for op in operands]
    verdict: List[List[Any]] = [[_UNSET] * len(t) for t in toks_per_op]
    any_fit = False
    for kinds in variants:
        al = _align(operands, list(kinds))
        if al is None:
            continue
        any_fit = True
        slot_of: List[Optional[str]] = [kinds[j] for j, tok in enumerate(al) if tok is not None]
        for i, toks in enumerate(toks_per_op):
            kind = slot_of[i] if i < len(slot_of) else None
            if kind in ("R", "UR"):
                files: List[Optional[str]] = [kind] * len(toks)
            elif kind is not None and _is_template(kind) \
                    and _fit(operands[i], kind) == 2:
                # only a print in the template's own shape maps its registers one to one
                tf = _template_files(kind)
                files = list(tf) if len(tf) == len(toks) else [None] * len(toks)
            else:
                files = [None] * len(toks)
            for k, f in enumerate(files):
                cur = verdict[i][k]
                verdict[i][k] = f if cur is _UNSET else (cur if cur == f else None)
    if not any_fit:
        return None
    return [[None if v is _UNSET else v for v in row] for row in verdict]


_UNSET = object()


_ORIGIN_RE = re.compile(r"^\s*\[(?:NEW|new|0x[0-9A-Fa-f]+|\d+)\]\s*(?:\{[^{}]*\}\s*)?")
_CTRL_RE = re.compile(r"^\{[^{}]*\}\s*")
_GUARD_RE = re.compile(r"^@!?\S+\s+")


def _row(line: str) -> Tuple[str, str]:
    """(opcode, operand text) of one vsass row, without comments, origin, span, guard or ';'."""
    code = line.split("//")[0]
    code = re.sub(r"/\*.*?\*/", "", code)
    code = _ORIGIN_RE.sub("", code).strip().rstrip(";").strip()
    code = _CTRL_RE.sub("", code).strip()
    code = _GUARD_RE.sub("", code).strip()
    parts = code.split(None, 1)
    if not parts:
        return "", ""
    return parts[0], parts[1] if len(parts) > 1 else ""


def width_fn(arch: str, *, rw: Any = None
             ) -> Callable[[str], Dict[str, Any]]:
    """The vsass width function for ``arch``: ``fn(line) -> {vreg token: vsass.OperandWidth}``.

    Every register token gets its own block (R 32 apart, UR 16 or 8), so a token's width is the extent of
    what its block reads or writes. A row sass_rw cannot classify refuses ``unknown_operand_width``: there is
    no fallback to the suffix."""
    from . import vsass
    if rw is None:
        from . import vsass_rw
        rw = vsass_rw.sass_rw()
    memo: Dict[str, Dict[str, Any]] = {}

    def refuse(tok: str, why: str) -> "vsass.VsassError":
        return vsass.VsassError(
            f"unknown operand width on {tok}: {why} — allocation refused "
            "(fail-closed; there is no fallback to the width suffix)",
            code="unknown_operand_width")

    def fn(line: str) -> Dict[str, Any]:
        hit = memo.get(line)
        if hit is not None:
            return dict(hit)
        opcode, rest = _row(line)
        ops = rw.split_operands(rest) if rest else []
        first_tok = next((m.group(0) for m in vsass.VREG_RE.finditer(rest)), "the row")
        # the k-th R/UR/virtual token of an operand (zero registers included) is slot_files' k-th entry
        tok_re = re.compile(vsass.TOKEN_START + r"(?:(%s)(\d+)|(%s)(\d+)|(UR|R)(\d+)|(URZ|RZ))\b"
                            % (vsass.VREG_ALT, vsass.VPRED_ALT))
        per_op = [list(tok_re.finditer(op)) for op in ops]
        n_r = sum(1 for ms in per_op for m in ms
                  if (m.group(1) and vsass.CLASS_FILE[m.group(1)] == "R")
                  or m.group(5) == "R")
        n_u = sum(1 for ms in per_op for m in ms
                  if (m.group(1) and vsass.CLASS_FILE[m.group(1)] == "UR")
                  or m.group(5) == "UR")
        if n_r > 14 or n_u > 8:
            raise refuse(first_tok, f"the row names {n_r} R and {n_u} UR "
                         "registers, more than the re-spacing can keep apart")
        sp_r = 32 if n_r <= 7 else 16
        sp_u = 16 if n_u <= 4 else 8
        base_u0 = 16 if n_u <= 3 else 0
        new_ops: List[str] = []
        blocks: List[Tuple[int, int, str, int, Optional[str], str]] = []
        kr = ku = kp = kup = 0
        for i, (op, ms) in enumerate(zip(ops, per_op)):
            out, last, k = [], 0, 0
            for m in ms:
                out.append(op[last:m.start()])
                last = m.end()
                if m.group(7):                       # RZ / URZ
                    out.append(m.group(0))
                    k += 1
                    continue
                if m.group(3):                       # VP / UVP
                    if m.group(3) == "UVP":
                        kup += 1
                        out.append(f"UP{min(kup, 6)}")
                    else:
                        kp += 1
                        out.append(f"P{min(kp, 6)}")
                    continue
                file = (vsass.CLASS_FILE[m.group(1)] if m.group(1) else m.group(5))
                if file == "R":
                    base = sp_r * (kr + 1)
                    kr += 1
                else:
                    base = base_u0 + sp_u * ku
                    ku += 1
                out.append(f"{file}{base}")
                blocks.append((i, k, file, base, m.group(1), m.group(0)))
                k += 1
            out.append(op[last:])
            new_ops.append("".join(out))
        text = f"{opcode} {', '.join(new_ops)}".strip()
        try:
            cls = classify_fixed(rw, text)
        except RuntimeError as e:
            if type(e).__name__ != "GuessedRWError":
                raise
            raise refuse(first_tok, f"sass_rw has no rule for "
                         f"{opcode.split('.')[0]!r} in this shape; its "
                         "read/write sets would be a guess") from None
        if cls.unknown:
            raise refuse(first_tok, f"sass_rw does not know "
                         f"{opcode.split('.')[0]!r}")
        units = set(cls.reads) | set(cls.writes)
        fit_ops = []
        for i, op in enumerate(ops):
            fop = vsass.VREG_RE.sub(lambda mm: "VV0", op)
            fop = re.sub(r"\bUVP\d+\b", "UP1", fop)
            fop = re.sub(r"\bVP\d+\b", "P1", fop)
            fit_ops.append(fop)
        files = slot_files(arch, opcode.split(".")[0], fit_ops)
        out_w: Dict[str, Any] = {}
        for i, k, file, base, vcls, tok in blocks:
            if vcls is None:
                continue
            span = sp_r if file == "R" else sp_u
            ext = 0
            for d in range(span):
                if f"{file}{base + d}" in units:
                    ext = d + 1
            reach = ext = max(ext, 1)
            written_only = (not any(f"{file}{base + d}" in cls.reads for d in range(span))
                            and any(f"{file}{base + d}" in cls.writes for d in range(span)))
            # rule 5 workaround twin: an index register is one register
            if file == "UR":
                for h in _CONST_INDEX_RE.finditer(new_ops[i]):
                    if int(h.group(1)) == base:
                        ext = 1
            # sass_rw reads a pair for any bracket under .E, but a .U32 index is one register
            if re.search(rf"\b{file}{base}\.U32\b", new_ops[i]):
                ext = 1
            want: Optional[str] = None
            if files is not None and i < len(files) and k < len(files[i]):
                want = files[i][k]
            own = vsass.CLASS_FILE[vcls]
            prev = out_w.get(tok)
            if prev is not None:
                # the widest occurrence decides the width; a file contradicting the token's class wins
                if prev.file not in (None, own):
                    want = prev.file
                elif want is None or want == own:
                    want = want or prev.file
                ext, reach = max(prev.width, ext), max(prev.reach, reach)
            out_w[tok] = vsass.OperandWidth(ext, want, "w" if written_only else "r", reach)
        memo[line] = dict(out_w)
        return out_w

    return fn


# The width rule (studio/kernelscope/docs/INLINE_SASS.md §3): a register, a binder or a part of one is exactly as wide as its
# operand. Inline SASS (bind_core._check_operand_widths) and text edits (check_scratch_text) share it.
PROBE_FIRST = 9000      # a binder's probe; a scratch token's starts 500 on, and no authored token stays beside one

# The scalar float rows with a double twin, for a refusal's "or use": the arch's schema must hold the twin.
_DOUBLE_TWIN = {"FADD": "DADD", "FMUL": "DMUL", "FFMA": "DFMA", "FSETP": "DSETP", "FSET": "DSET",
                "FMNMX": "DMNMX"}
_FLOAT_TWIN = {d: f for f, d in _DOUBLE_TWIN.items()}


# the rows whose [address] is a 64-bit pair when it is written .64, where a bare 32-bit one is the slip
_GLOBAL_ADDRESS_ROOTS = frozenset({"LD", "LDG", "ST", "STG", "ATOM", "ATOMG", "RED", "LDGSTS"})


def fits_exactly(size: int, want: int) -> bool:
    """``size`` registers are ``want``'s width. An operand of 3, 5, 6 or 7 registers has no group of its own,
    so the smallest group that holds it is the only way to spell it."""
    if size == want:
        return True
    return want not in (1, 2, 4, 8) and size == 1 << (want - 1).bit_length()


def _what_to_write(base: str, n: int, part: Any, want: int) -> Optional[str]:
    """The spelling of ``base`` (``n`` registers) as wide as the operand, or None when it has none. An operand of
    3, 5, 6 or 7 registers takes the group that holds it, and a 32-bit part asks for the group it sits in."""
    from . import vsass
    if want == n:
        return f"write {base}"
    size = 1 << (want - 1).bit_length()
    if size > 4 or n <= size:
        return None
    if isinstance(part, int) and size > 1:
        return f"write {vsass.part_names(base, n, size, [part // size])}"
    return f"write {vsass.part_names(base, n, size, list(range(n // size)))}"


def other_scratch(file: str, base: str, want: int, taken: Any = ()) -> Optional[str]:
    """The advice to use another scratch register (ruling 11-02: V0, D0 and Q0 are separate registers, never
    parts of each other): the smallest class of ``file`` that holds ``want`` registers, at the lowest number
    the row does not name, and the same-numbered one ``base`` might be mistaken for."""
    from . import vsass
    cls = vsass.fitting_class(file, want)
    if cls is None:
        return None
    m = re.match(r"([A-Z]+)(\d*)", base)
    own = vsass.VREG_ALIASES.get(m.group(1), m.group(1))
    rest = base[m.end(1):]                   # a number, or a name: D_acc is the D that Q_acc might be taken for
    same = f"{cls}{rest}" if re.fullmatch(vsass.REG_NAME, rest) else f"{cls}{m.group(2) or 0}"
    k = 0
    while f"{cls}{k}" in taken:
        k += 1
    note = (f"{same} is not part of {base}" if vsass.CLASS_SIZE[cls] < vsass.CLASS_SIZE.get(own, 0) else
            f"{base} is not part of {same}")
    return f"use a {vsass.CLASS_SIZE[cls] * 32}-bit scratch register such as {cls}{k} ({note})"


def width_message(shown: str, base: str, n: int, part: Any, span: Tuple[int, int], opcode: str, want: int,
                  access: str, *, scratch: Optional[str] = None, in_address: bool = False,
                  schema_roots: Any = (), blocked: str = "", taken: Any = ()) -> str:
    """One width refusal, one sentence: what is wrong, then what to type. ``scratch`` is a scratch register's
    file, and a binder has none. ``blocked`` says why force cannot take it. ``taken``: the scratch registers the
    row names, which another-register advice skips."""
    bits = span[1] * 32
    verb = "writes" if access == "w" else "reads"
    fixes: List[str] = []
    if in_address and want == 1 and n == 2 and opcode.split(".", 1)[0] in _GLOBAL_ADDRESS_ROOTS:
        fixes.append(f"write {base}.64")
    else:
        fix = _what_to_write(base, n, part, want)
        if fix is not None:
            fixes.append(fix)
        elif not scratch and want <= 8:
            fixes.append(f"use a {(1 << (want - 1).bit_length()) * 32}-bit variable")
    if scratch and (not fixes or n > want):
        other = other_scratch(scratch, base, want, taken)
        if other:
            fixes.append(other)
    if not fixes:
        fixes.append(f"use raw registers, since no binder or scratch register holds {want * 32} bits")
    root = opcode.split(".", 1)[0]
    twin = _DOUBLE_TWIN.get(root) if bits == 64 else _FLOAT_TWIN.get(root) if bits == 32 else None
    if twin is not None and twin in schema_roots and not (scratch and n > want):
        fixes.append(f"use {twin}")
    return f"{shown} is {bits} bits but {opcode} {verb} {want * 32}{blocked}: " + ", or ".join(fixes) + "."


def unknown_width_message(shown: str, opcode: str, forceable: bool = True) -> str:
    """The refusal for an operand whose width the R/W model cannot give. Force takes a binder as written; a
    scratch register it cannot, because placing one needs its width."""
    return (f"{shown}: this tool cannot tell how many bits {opcode} takes there: use an instruction it knows"
            + (", or use __sass__(force, ...)." if forceable else "."))


def _runs(units: Any) -> str:
    """Registers as runs of consecutive numbers: ``R8 to R11 and R20 to R23``, ``R12 and R15``."""
    runs: List[List[Any]] = []
    for u in units:
        m = re.fullmatch(r"(UR|R)(\d+)", u)
        if m and runs and runs[-1][0] == m.group(1) and runs[-1][2] + 1 == int(m.group(2)):
            runs[-1][2] += 1
        else:
            runs.append([m.group(1), int(m.group(2)), int(m.group(2))] if m else [u, None, None])
    return " and ".join(r[0] if r[1] is None else f"{r[0]}{r[1]}" if r[1] == r[2] else
                        f"{r[0]}{r[1]} and {r[0]}{r[2]}" if r[2] == r[1] + 1 else f"{r[0]}{r[1]} to {r[0]}{r[2]}"
                        for r in runs)


def scattered_message(shown: str, units: Any, opcode: str, access: str, file: str, taken: Any = ()) -> str:
    """A value whose registers the operand cannot name by its first. An in binder never is one, because the
    shared-memory store it passes through names one aligned pair or quad. An out or inout binder's registers are
    where ptxas's copies of its loaded value end, one 32-bit part at a time, so the parts of a vector type
    (float2, float4) may sit apart; and a 256-bit binder's two quads go through two stores, which an operand of
    8 registers (LDTM, STTM) reads at once."""
    from . import vsass
    cls = vsass.fitting_class(file, len(units))
    k = 0
    while f"{cls}{k}" in taken:
        k += 1
    reg = f"a {len(units) * 32}-bit scratch register such as {cls}{k}" if cls else "raw registers"
    move = (f"cannot write it whole: write {reg}, then copy it across" if access == "w" else
            f"cannot read it whole: copy it into {reg} first")
    return (f"{shown} sits on {_runs(units)}, which are not one aligned group of {len(units)}, so {opcode} "
            f"{move}.")


def taken_note(shown: str, base: str, span: Tuple[int, int], opcode: str, want: int, access: str) -> str:
    """What a forced reference hands its operand, one line."""
    verb = "writes" if access == "w" else "reads"
    first = span[0] * 32
    took = (f"took its low {want * 32} bits" if span[0] == 0 and span[1] > want and shown == base else
            f"took bits {first} to {first + want * 32 - 1} of {base}")
    return f"{shown} is {span[1] * 32} bits but {opcode} {verb} {want * 32}: {took}."


def operand_want(opcode: str, ow: Any) -> int:
    """The registers an operand takes: a 256-bit load's destinations are quads, whatever its mask enables."""
    return 4 if "256" in opcode.split(".") and ow.access == "w" else ow.width


def starts_address(m: "re.Match") -> bool:
    """This reference opens a global address bracket as its base register. A ``.U32`` index is one register, the
    descriptor in ``desc[..]`` takes no ``.64``, and LDGSTS's own bracket, the one that is not ``desc[..][..]``, is a
    shared-memory address."""
    before = m.string[:m.start()].rstrip()
    if not before.endswith("[") or m.string.startswith(".U32", m.end()) or re.search(r"\bdesc\s*\[$", before):
        return False
    return "LDGSTS" not in before or before[:-1].rstrip().endswith("]")


def judge_part(shown: str, base: str, n: int, part: Any, opcode: str, ow: Any, *, scratch: Optional[str],
               in_address: bool = False, schema_roots: Any = (), allow: Optional[Callable[[str], bool]] = None,
               forcing: bool = False, aligned: Optional[bool] = None, taken: Any = ()) -> Optional[str]:
    """None when this reference may stand, else its refusal. ``allow(note)`` is force's say on a mismatch
    whose operand stays inside the value. ``aligned`` says the registers the operand would take start on a
    register it may start on; a scratch group has none yet, and starts aligned, so its offset decides."""
    from . import vsass
    span = vsass.part_span(n, part)
    want = operand_want(opcode, ow)
    if fits_exactly(span[1], want):
        return None
    def refusal(blocked: str = "") -> str:
        return width_message(shown, base, n, part, span, opcode, want, ow.access, scratch=scratch,
                             in_address=in_address, schema_roots=schema_roots, blocked=blocked, taken=taken)
    if span[0] + want > n:
        if not forcing:
            return refusal()
        return refusal(f", and force cannot {'write' if ow.access == 'w' else 'read'} past {base}")
    # an operand of 3, 5, 6 or 7 registers starts where the group that holds it does
    align = 1 << (want - 1).bit_length()
    if not (span[0] % align == 0 if aligned is None else aligned):
        if not forcing:
            return refusal()
        # measured on an sm_120a RTX 5070: DADD on an odd register stops the kernel with ILLEGAL_INSTRUCTION
        return refusal(f", and {opcode} faults on an odd register even with force" if want == 2 else
                       f", and {opcode} needs a register divisible by {align} even with force")
    if allow is not None and allow(taken_note(shown, base, span, opcode, want, ow.access)):
        return None
    return refusal()


def scratch_probes(text: str, labels: Collection[str] = (), line: str = "", names: bool = True,
                   ) -> Tuple[str, List[Tuple[str, str, str, Any, bool]]]:
    """``text`` with each scratch token on its own probe token, and the (probe, as written, class, normal part,
    whether it starts an address) of each. A probe keeps the token's file; ``D{i}`` sizes as any D, and a named
    predicate takes its number, as in the allocator's flat text, so the width model reads only numbered predicates,
    as on main. Tokens are read as vsass.scratch_to_flat reads them: a name that is no register there (`#Dsize`,
    `!Dsize`, one of the text's ``labels``, a text edit's `#` ``line``), and every name when ``names`` is False,
    stays as written, and main's numbered tokens in it are probed."""
    from . import vsass
    out: List[Tuple[str, str, str, Any, bool]] = []
    is_register = vsass._register_names(text, labels, line=line) if names else (lambda m: False)

    def repl(m: "re.Match") -> str:
        if m.group("pcls") is not None:
            return vsass._flat_token(m) if m.group("pname") else m.group(0)
        sfx = m.group("sfx")
        if sfx is not None and not vsass.PART_RE.fullmatch(sfx):
            return m.group(0)       # a bad modifier is scratch_to_flat's to refuse, in its own words
        written = m.group(1)
        cls = vsass.VREG_ALIASES.get(written, written)
        tok = f"{'UV' if vsass.CLASS_FILE[cls] == 'UR' else 'V'}{PROBE_FIRST + 500 + len(out)}"
        out.append((tok, m.group(0), cls, None if sfx is None else vsass.normal_part(sfx),
                    starts_address(m)))
        return tok

    return vsass._stitch(text, vsass._scratch_tokens(text, is_register), repl), out


def scratch_taken(written: Any) -> Set[str]:
    """The scratch registers a row names, each as its class's own name and number (``DV1.x`` is D1)."""
    from . import vsass
    out: Set[str] = set()
    for w in written:
        m = re.match(r"([A-Z]+)(\d+)", w)
        if m:
            out.add(vsass.VREG_ALIASES.get(m.group(1), m.group(1)) + m.group(2))
    return out


def check_scratch_text(text: str, widths: Callable[[str], Dict[str, Any]], schema_roots: Any = ()) -> None:
    """Hold a text edit's scratch registers to the width rule while their spelling still shows (the allocator
    sees flat members, where D0 and D0.x are one token). A row the model cannot size is the allocator's to
    refuse, with its own words."""
    from . import vsass
    lines = text.split("\n")
    codes = [vsass.code_only(masked) for masked in vsass.mask_block_comments(lines)[0]]
    labels = vsass.text_labels(codes + lines) if vsass._NAME_HINT_RE.search(text) else ()
    names = vsass._ODD_BREAK_RE.search(text) is None     # vsass.scratch_to_flat's rule
    for no, (ln, code) in enumerate(zip(lines, codes), 1):
        if vsass.VREG_DECL_HEAD.match(code) or vsass._DIRECTIVE_LINE_RE.match(code):
            continue
        # an update block (`; {i += 1}`) is no operand
        probed, probes = scratch_probes(re.sub(r";\s*\{[^{}]*\}\s*$", ";", code), labels, ln, names)
        if not probes:
            continue
        try:
            model = widths(probed)
        except vsass.VsassError:
            continue
        opcode = _row(probed)[0]
        for tok, written, cls, part, in_address in probes:
            ow = model.get(tok)
            if ow is None or vsass.part_span(vsass.CLASS_SIZE[cls], part) is None:
                continue
            base = written.split(".")[0]
            msg = judge_part(written, base, vsass.CLASS_SIZE[cls], part, opcode, ow, scratch=vsass.CLASS_FILE[cls],
                             in_address=in_address, schema_roots=schema_roots,
                             taken=scratch_taken(p[1] for p in probes))
            if msg:
                raise vsass.VsassError(msg, no, code="width_mismatch")
