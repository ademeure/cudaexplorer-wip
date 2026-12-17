"""Global-memory ops in a block on sm_80/sm_89 (docs/INLINE_SASS.md §22).

There every global-memory op reads a uniform descriptor pair its text never prints; only the 128-bit word
names it (``regflow_edge.row_desc_urs``). This module owns the steps that make such a row safe to ship:

1. ``spell_rows`` (bind, right after parsing): the plain spelling ``LDG.E R0, [R2.64]`` (what nvdisasm prints
   on these arches) becomes ``LDG.E R0, desc[AUTO][R2.64]``, so both resolve to the function's descriptor
   through ``bind_raw._resolve_desc``. A row naming a register (``desc[UR4]``) refuses ``hidden_desc_ur``;
   CCTL and a raw ``.word`` global op refuse ``hidden_desc_global_op``; compare-and-swap (no field) and a
   row with no 64-bit address refuse ``hidden_desc_encoding``.
2. ``encode`` (the patch, the one place such a row's text becomes its word): the bound row spells
   ``desc[URk]``. Its word is the assembler's word for the plain text with the descriptor field set to k.
   The field is the ``ur_bank`` UR sub-operand of the variant the ``desc[URk]`` spelling routes to (the
   arch's schema; one contiguous span, or a refusal). Before it ships: the word routes to the plain text's
   variant, it differs from the ``desc[URk]`` word in exactly one bit outside the field (the address mode:
   ptxas's word is the descriptor form with that bit clear), regflow's decode reads k's pair, and nvdisasm
   prints the plain text. The plain text's own word is never used: on both arches its field is 63 (none)
   for LDG, STG, LDGSTS and RED and 0 (UR0:UR1) for ATOM and ATOMG.
3. ``check_shipped`` (after apply): every encoded word is in the patched function, bit for bit outside the
   control field, so no later step re-assembled one from its text.
4. ``check_spacing`` (after apply): on sm_80 and sm_89 the scheduler of record sees the pair (KernelBox
   names it in the scheduler's texts, ``kerneltools.sassedit.name_hidden_pairs``; sm_80 since the original report's
   re-mine) and holds each reader to its own floor, so this walk is a second guard. Over the shipped
   function's CFG, every op whose word reads a pair must issue at least ``MIN_GAP`` (a block row) or
   ``KERNEL_MIN_GAP`` (the kernel's own) cycles after the last write of the pair on every path, and every
   write at least ``MIN_WAR_GAP`` after the last reader, or the build refuses ``hidden_desc_spacing``. Bind
   pins a materialized descriptor load to ``pin(arch)``: stall ``MIN_GAP``, or 4 on sm_80
   (``PIN_STALL_BY_ARCH``).

None of these refusals is forceable: the cost of a wrong field is a wrong cache policy or address.

What the field does on silicon: the SM reads it (a field naming a pair that
holds all ones faulted with 715 on sm_80 LD, RED and LDGSTS on an A100 and on sm_89 ATOM and ATOMG on an
L4), while some wrong values still give the right data. So every root is held to ptxas's exact
encoding, and a GPU output match proves that the ops execute, never the field. The static checks above are
the proof of the field.
"""
from __future__ import annotations

import dataclasses
import re
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from rsi_core.arches import canonical_arch

from .errors import InlineSassError

__all__ = ["DESC_ROOTS", "ENCODABLE_ROOTS", "UNPROVEN_ROOTS", "MIN_GAP", "KERNEL_MIN_GAP", "MIN_WAR_GAP",
           "PIN_STALL_BY_ARCH", "pin", "INSTEAD", "row_root", "desc_gap", "spell_rows", "desc_field", "encode",
           "encode_binds", "check_shipped", "check_spacing", "issue_gap"]

#: The roots whose word carries the descriptor field (regflow's ``hidden_desc_urs`` lists plus LDGSTS,
#: ``regflow_edge._HIDDEN_DESC_STORE_FIELD``). LDGDEPBAR is not one: it has no address, and ``nvdisasm
#: -plr`` marks no UR read on it (nvcc 13.4, sm_80 and sm_89). Whether a root encodes is the encoder's
#: proof, read from the schema: LD, ST, ATOM and RED have no ``desc[UR]`` form there and refuse.
DESC_ROOTS = frozenset({"LDG", "LD", "STG", "ST", "ATOM", "ATOMG", "RED", "REDG", "LDGSTS"})
#: The roots whose encoded word is proven ptxas's outside the control field (a probe and a corpus
#: check, docs/INLINE_SASS.md §22). ``encode`` refuses any other, even one a later schema gives a desc[UR]
#: form; ktime's ``regplan.ptxas_desc_rows`` and KernelBox's recipe ``ptxas_desc`` hold the same four.
ENCODABLE_ROOTS = frozenset({"LDG", "STG", "ATOMG", "LDGSTS"})
#: Refused beside the global class: no check proves whether CCTL's word carries the field.
UNPROVEN_ROOTS = frozenset({"CCTL"})
#: The fewest cycles from a write of a descriptor pair to a block op that reads it. NVIDIA's own tightest
#: spacing from a descriptor `ULDC.64 URk` to the first global-memory op whose word reads URk (straight
#: line, the scheduler bundle's sm_8x eval chunks): sm_80 2 cycles (132 of 2,681 pairs), sm_89
#: 3 (2 of 645). 3 holds on both. The scheduler of record also holds each reader to its own floor on both
#: arches (on sm_80 2 from that load to an LDG.E and 4 to an LDG.E.128), so this floor is a second guard.
MIN_GAP = 3
#: The stall a materialized descriptor load is pinned to where MIN_GAP is too few (``pin``). A pinned stall
#: caps the spacing to the row right after the load, and the scheduler cannot raise it. On sm_80 the
#: scheduler's floor from that load to an LDG.E.128 is 4 once it reads the pair (a later re-mine
#: measured 4 too, and kept no new key only because 5 clean windows are too few), and a load
#: pinned at 3 refused the build (REFUSED_SCHED in
#: test_global_ops_build_end_to_end[sm_80-exact_safe]). sm_89 keeps MIN_GAP, the 3 lesson 05-07's L4
#: captures record. A constant, not the scheduler's lookup: bind runs before any scheduler loads (a
#: dry run never loads one), and the floor depends on the reader.
PIN_STALL_BY_ARCH = {"sm_80": 4}
#: MIN_GAP for the kernel's own readers (rows the block did not add): NVIDIA's floor over any write of a
#: pair (ULDC, UMOV, R2UR, ...) to a reader, eval + trainF chunks: 2 cycles on both arches
#: (sm_80 288 of 50,659 pairs, sm_89 768 of 33,262). Untouched ptxas spacing passes.
KERNEL_MIN_GAP = 2
#: The fewest cycles from an op that reads a pair to the next write of it. NVIDIA rewrites a descriptor UR
#: on the very next row (1 cycle in 48 of 4,618 reader -> rewrite pairs on sm_80, 89 of 161 on sm_89), so
#: the descriptor is read at issue; the walk still runs, at this floor.
MIN_WAR_GAP = 1


def pin(arch: str) -> Dict[str, int]:
    """The control a materialized descriptor load is pinned to on ``arch``: its stall from
    ``PIN_STALL_BY_ARCH``, else ``MIN_GAP``, so every row after it issues at least that late."""
    stall = PIN_STALL_BY_ARCH.get(canonical_arch(arch) or "", MIN_GAP)
    return {"stall": stall, "yield": 1, "wr_barrier": 7, "rd_barrier": 7, "wait_mask": 0}


_DESC_ANY_RE = re.compile(r"\bdesc\[([^\]]*)\]")
_DESC_UR_RE = re.compile(r"\bdesc\[UR(\d+)\]")
_GUARD_RE = re.compile(r"^@!?U?P(?:\d|T)\s+")
#: a 64-bit address operand as written in a block: `[R2.64]`, `[$p.64+0x10]`, `[D0.64]`
_ADDR64_RE = re.compile(r"^\[[^\[\]]*\.64\b[^\[\]]*\]$")
#: an array element in an address, `[$ptrs[0].64]` (docs/INLINE_SASS.md §26), read as the binder it names
_ARRAY_REF_RE = re.compile(r"([$!][A-Za-z_]\w*)\[(?:0[xX][0-9a-fA-F]+|[0-9]+)\]")
_CTRL = ((1 << 23) - 1) << 105

#: the fix a refusal names, per root without a desc[UR] form (bind's assembler step names it too)
INSTEAD = {
    "RED": "for a reduction write ATOMG with RZ as its destination "
           "(ATOMG.E.ADD.STRONG.GPU PT, RZ, [R2.64], R5), or keep it in CUDA",
    "REDG": "for a reduction write ATOMG with RZ as its destination "
            "(ATOMG.E.ADD.STRONG.GPU PT, RZ, [R2.64], R5), or keep it in CUDA",
    "ATOM": "for a global address write ATOMG, for shared memory ATOMS, or keep it in CUDA",
    "LD": "for a global address write LDG, for shared memory LDS, or keep it in CUDA",
    "ST": "for a global address write STG, for shared memory STS, or keep it in CUDA",
}


def _refuse(code: str, message: str, **detail: Any) -> InlineSassError:
    line = detail.pop("line", None)
    return InlineSassError(code, message, line=line, detail=detail or None)


def _root(opcode: str) -> str:
    return (opcode or "").split(".", 1)[0]


def _opcode_of(text: str) -> str:
    body = _GUARD_RE.sub("", (text or "").strip())
    return body.split()[0] if body.split() else ""


def row_root(text: str) -> str:
    """The opcode root of a row's text (``@P0 LDG.E.128 R4, [R2.64]`` -> ``LDG``)."""
    return _root(_opcode_of(text))


def _plain(text: str) -> str:
    return _DESC_ANY_RE.sub("", text)


def desc_gap(text: str, assembles: Callable[[List[str]], List[bool]]) -> Optional[Tuple[str, List[str]]]:
    """Why a global-memory row's ``desc[URk]`` spelling does not assemble, asked of the assembler in one
    batch: ``(plain spelling, modifiers)`` when its plain spelling assembles, so the gap is the arch's
    schema (its desc[UR] variant has no encoding of this row), with the opcode modifiers each of whose
    removal alone lets the desc[UR] spelling assemble (sm_80/sm_89 2026-10: ``.LTC128B`` and
    ``.LTC256B`` on LDG); None when the plain spelling fails too (the row's own spelling is wrong)."""
    m = _GUARD_RE.match(text.strip())
    guard, body = (m.group(0), text.strip()[m.end():]) if m else ("", text.strip())
    parts = body.split(None, 1)
    if not parts:
        return None
    mods = parts[0].split(".")
    rest = (" " + parts[1]) if len(parts) > 1 else ""
    drops = [(mod, guard + ".".join(mods[:k] + mods[k + 1:]) + rest) for k, mod in enumerate(mods) if k]
    plain = _plain(text).strip()
    got = list(assembles([plain] + [t for _m, t in drops]))
    if not got or not got[0]:
        return None
    return plain, [mod for (mod, _t), ok in zip(drops, got[1:]) if ok]


def _global_operand(operands: Sequence[str]) -> Optional[int]:
    """Index of the one 64-bit global address operand (LDGSTS's shared destination has no `.64`)."""
    hits = [i for i, o in enumerate(operands)
            if _ADDR64_RE.match(_ARRAY_REF_RE.sub(r"\1", _plain(o).replace(" ", "")))]
    return hits[0] if len(hits) == 1 else None


def spell_rows(rows: List[Any], arch: str, who: str) -> List[Any]:
    """Bind's first hidden-descriptor pass over the parsed body (``syntax.ParsedRow``s), on sm_80/86/87/89:
    a global-memory op written plain becomes ``desc[AUTO]``; the row refusals fire here, before anything is
    placed."""
    out: List[Any] = []
    for r in rows:
        if getattr(r, "kind", "insn") != "insn":
            out.append(r)
            continue
        base = r.base_opcode
        if base in UNPROVEN_ROOTS:
            raise _refuse(
                "hidden_desc_global_op",
                f"{who}: line {r.line}: {r.opcode} on {arch}: no check proves whether its word carries the "
                "hidden global-memory descriptor, so a block cannot hold it. The fix: keep the cache "
                "control in CUDA around the block",
                line=r.line, opcode=r.opcode, arch=arch)
        if base not in DESC_ROOTS:
            if _DESC_ANY_RE.search(r.text):
                # only the global-memory roots have a desc[UR] form in the sm_80/sm_89 schemas
                raise _refuse(
                    "hidden_desc_encoding",
                    f"{who}: line {r.line}: {r.opcode} on {arch} names a descriptor, and only LDG, STG, "
                    "ATOMG and LDGSTS read one there. The fix: drop the desc[...] operand",
                    line=r.line, opcode=r.opcode, arch=arch)
            out.append(r)
            continue
        if getattr(r, "word", None) is not None:
            raise _refuse(
                "hidden_desc_global_op",
                f"{who}: line {r.line}: the raw word {r.text!r} is a global-memory op, and on {arch} its "
                "descriptor sits in bits the build cannot check against the function's. The fix: write the "
                "row as text (plain, or with desc[AUTO])",
                line=r.line, opcode=r.opcode, arch=arch)
        named = [m.group(1) for m in _DESC_ANY_RE.finditer(r.source_text or r.text) if m.group(1) != "AUTO"]
        if named:
            raise _refuse(
                "hidden_desc_ur",
                f"{who}: line {r.line}: {r.opcode} names desc[{named[0]}], and on {arch} the descriptor is "
                "a uniform pair the text never prints: the block reads the function's own. The fix: write "
                f"the row plain, as nvdisasm prints it ({_plain(r.source_text or r.text).strip()}), or with desc[AUTO]",
                line=r.line, opcode=r.opcode, arch=arch, named=named[0])
        if "CAS" in r.opcode.split(".")[1:]:
            raise _refuse(
                "hidden_desc_encoding",
                f"{who}: line {r.line}: {r.opcode} on {arch}: compare-and-swap holds its swap register where "
                "the other atomics hold the descriptor and reads none (nvdisasm -plr), and no check proves "
                "the assembler's word for it is ptxas's. The fix: keep atomicCAS in CUDA around the block",
                line=r.line, opcode=r.opcode, arch=arch)
        k = _global_operand(r.operands)
        if k is None:
            raise _refuse(
                "hidden_desc_encoding",
                f"{who}: line {r.line}: {r.opcode} on {arch} has no single 64-bit global address operand "
                "([Rn.64] or [Rn.64+imm]) for the descriptor to go with, so its encoding cannot be proven. "
                "The fix: address global memory through a 64-bit register pair ($p.64)",
                line=r.line, opcode=r.opcode, arch=arch)
        if r.has_desc_auto:
            out.append(r)
            continue
        ops = list(r.operands)
        ops[k] = "desc[AUTO]" + ops[k].strip()
        text = " ".join(t for t in (r.guard, r.opcode, ", ".join(ops)) if t)
        out.append(dataclasses.replace(r, text=text, operands=ops, has_desc_auto=True))
    return out


# ---------------------------------------------------------------------------
# the word
# ---------------------------------------------------------------------------

def _rf():
    from . import regflow_edge
    return regflow_edge


def _default_assembler(arch: str) -> Any:
    from . import resident
    return resident.assembler(arch)


def _default_decode(arch: str) -> Callable[[List[int]], List[str]]:
    """nvdisasm's text of each word where it sits in the batch (a branch reads its row's target, as
    the CFG wants), one call through the door; the oracle being unavailable raises."""
    from . import rawword

    def decode(words: List[int]) -> List[str]:
        return rawword._texts(b"".join(int(w).to_bytes(16, "little") for w in words), arch)
    return decode


def _norm(text: str) -> str:
    from rsi_core.sass_text import norm_sass
    return norm_sass(text)


def _ur_subs(variant: Dict[str, Any], role: Optional[str] = None) -> List[Tuple[Tuple[int, int], ...]]:
    """The bit spans of a variant's UR sub-operands (of ``role`` when given), one tuple per sub."""
    out = []
    for op in variant.get("operands") or []:
        for sub in op.get("sub_operands") or []:
            if sub.get("kind") == "UR" and (role is None or sub.get("role") == role):
                out.append(tuple((int(a), int(b)) for a, b in sub.get("bits") or ()))
    return out


def desc_field(schema: Dict[str, Any], twin_vk: str, plain_vk: str) -> Tuple[int, int]:
    """``(start, length)`` of the descriptor field, from the arch's schema: the one ``ur_bank`` UR
    sub-operand of the variant a ``desc[URk]`` spelling routes to. The plain spelling's variant may model the
    same bits (sm_89 names them its unprinted address UR) but no other span over them. Raises ValueError
    (absent, split, several, or a plain variant that splits them)."""
    variants = schema.get("variants") or {}
    twin, plain = variants.get(twin_vk), variants.get(plain_vk)
    if twin is None or plain is None:
        raise ValueError(f"variant {twin_vk if twin is None else plain_vk!r} is not in the schema")
    spans = set(_ur_subs(twin, "ur_bank"))
    if len(spans) != 1:
        raise ValueError(f"{twin_vk} has {len(spans)} distinct ur_bank spans ({sorted(spans)}), not one")
    span = spans.pop()
    if len(span) != 1:
        raise ValueError(f"{twin_vk}'s ur_bank field is split over {list(span)}")
    (start, length), = span
    bits = set(range(start, start + length))
    for other in _ur_subs(plain):
        covered = {b for a, n in other for b in range(a, a + n)}
        if covered & bits and other != span:
            raise ValueError(f"{plain_vk} models a UR field {list(other)} across the descriptor field "
                             f"[{start}, {start + length})")
    return start, length


def _pair(ur: int) -> Tuple[int, ...]:
    return (62,) if ur == 62 else (ur, ur + 1)


def _one_word(asm: Any, arch: str, text: str, plain: str, ur: int, r_twin: Any, r_plain: Any) -> int:
    """The proven word of one row (module docstring, step 2); ValueError names the failed check."""
    for what, r in (("its desc[UR] spelling", r_twin), ("its plain spelling", r_plain)):
        if not isinstance(r, dict):
            raise ValueError(f"{what} does not assemble: {r}")
    ic_twin, ic_plain = int(r_twin["ic"]), int(r_plain["ic"])
    vk_twin, vk_plain = r_twin.get("vk"), r_plain.get("vk")
    start, length = desc_field(asm.schema, vk_twin, vk_plain)
    mask = ((1 << length) - 1) << start
    if (ic_twin & mask) >> start != ur:
        raise ValueError(f"the desc[UR{ur}] word holds {(ic_twin & mask) >> start} in the field "
                         f"[{start}, {start + length}), not {ur}")
    word = (ic_plain & ~mask) | (ur << start)
    routed = asm.route(word)
    if routed != vk_plain:
        raise ValueError(f"the word routes to {routed}, not to the plain spelling's {vk_plain}")
    diff = (word ^ ic_twin) & ~_CTRL
    if bin(diff).count("1") != 1 or diff & mask:
        raise ValueError(f"the word differs from the desc[UR{ur}] word in bits "
                         f"{[b for b in range(128) if diff >> b & 1]}, not in one address-mode bit")
    got = _rf().row_desc_urs(arch, plain, word)
    if got != _pair(ur):
        raise ValueError(f"regflow decodes {', '.join('UR%d' % u for u in got) or 'no descriptor'} "
                         f"from the word, not UR{ur}'s pair")
    return word


def encode(items: Sequence[Tuple[Any, str, Optional[Dict[str, int]]]], arch: str, *,
           asm: Any = None, decode: Optional[Callable[[List[int]], List[str]]] = None
           ) -> Dict[Any, Tuple[int, str]]:
    """``{key: (word, plain text)}`` for each ``(key, concrete text, control)``: a global-memory row of a
    bound block on a hidden-descriptor arch, spelled ``desc[URk]``. Every check of the module docstring's
    step 2 runs, the assembly and the nvdisasm read in one batch each; any failure refuses
    ``hidden_desc_encoding``."""
    if not items:
        return {}
    asm = asm if asm is not None else _default_assembler(arch)
    texts: List[str] = []
    controls: List[Optional[Dict[str, int]]] = []
    for _key, text, control in items:
        if len(_DESC_UR_RE.findall(text)) != 1 or len(_DESC_ANY_RE.findall(text)) != 1:
            raise _refuse(
                "hidden_desc_encoding",
                f"{text!r} reached the encoding on {arch} without exactly one desc[URk]: the descriptor it "
                "reads cannot be encoded. This is a bug in the build, not in the block; report it",
                text=text, arch=arch)
        root = row_root(text)
        if root not in ENCODABLE_ROOTS:
            raise _refuse(
                "hidden_desc_encoding",
                f"{text!r}: on {arch} ptxas's word is proven for {', '.join(sorted(ENCODABLE_ROOTS))} only "
                "(help {topic: \"inline_sass\"}); refusing rather than "
                "guess its descriptor field"
                + (f". The fix: {INSTEAD[root]}" if root in INSTEAD else ""),
                text=text, arch=arch)
        texts += [text, _plain(text)]
        controls += [control, control]
    try:
        got = asm.assemble_batch(texts, controls=controls)
    except InlineSassError:
        raise
    except Exception as e:                               # noqa: BLE001 - any engine failure refuses
        raise _refuse("hidden_desc_encoding",
                      f"the global-memory rows of the block do not assemble on {arch}: {e}",
                      arch=arch) from None
    pending: List[Tuple[Any, str, int, str]] = []
    for n, (key, text, _control) in enumerate(items):
        plain = _plain(text)
        try:
            word = _one_word(asm, arch, text, plain, int(_DESC_UR_RE.search(text).group(1)),
                             got[2 * n], got[2 * n + 1])
        except ValueError as e:
            raise _refuse(
                "hidden_desc_encoding",
                f"{text!r}: on {arch} its word cannot be proven ptxas's with the descriptor pair in its "
                f"field ({e}); refusing rather than shipping another descriptor"
                + (f". The fix: {INSTEAD[_root(_opcode_of(text))]}"
                   if _root(_opcode_of(text)) in INSTEAD else ""),
                text=text, arch=arch) from None
        pending.append((key, text, word, plain))
    try:
        shown = list((decode or _default_decode(arch))([w for _k, _t, w, _p in pending]))
    except Exception as e:                               # noqa: BLE001 - no oracle, no build
        raise _refuse(
            "hidden_desc_encoding",
            f"nvdisasm could not read the global-memory words of the block on {arch} ({e}); their text is "
            "unproven, so the build refuses rather than skip the check", arch=arch) from None
    if len(shown) != len(pending):
        raise _refuse("hidden_desc_encoding",
                      f"nvdisasm returned {len(shown)} texts for {len(pending)} words", arch=arch)
    out: Dict[Any, Tuple[int, str]] = {}
    for (key, text, word, plain), seen in zip(pending, shown):
        if not seen or _norm(seen) != _norm(plain):
            raise _refuse(
                "hidden_desc_encoding",
                f"{text!r}: nvdisasm reads the encoded word {word:032x} as {(seen or '<nothing>')!r} on "
                f"{arch}, not {plain!r}; refusing rather than shipping a word whose text is not the row's",
                text=text, arch=arch, word=f"{word:032x}", nvdisasm=seen)
        out[key] = (word, str(seen).strip().rstrip(";").strip())
    return out


def encode_binds(binds: Dict[Any, Any], arch: str, **kw: Any) -> Dict[Any, Dict[int, Tuple[int, str]]]:
    """``{bind key: {row index: (word, plain text)}}`` for every global-memory row of every bind
    (``BindResult.rows``), in one batch."""
    items = []
    for bkey, bind in binds.items():
        rows = bind.rows if hasattr(bind, "rows") else bind["rows"]
        for k, r in enumerate(rows):
            text = r.text if hasattr(r, "text") else r["text"]
            word = getattr(r, "word", None) if hasattr(r, "text") else r.get("word")
            if _root(_opcode_of(text)) not in DESC_ROOTS:
                continue
            if word is not None:
                raise _refuse("hidden_desc_global_op",
                              f"the raw word row {text!r} is a global-memory op on {arch}; its descriptor "
                              "field cannot be checked", text=text)
            control = r.control if hasattr(r, "text") else r.get("control")
            items.append(((bkey, k), text, control))
    out: Dict[Any, Dict[int, Tuple[int, str]]] = {}
    for (bkey, k), v in encode(items, arch, **kw).items():
        out.setdefault(bkey, {})[k] = v
    return out


def check_shipped(final: Dict[str, Optional[bytes]], before: Dict[str, Sequence[Optional[int]]],
                  kept: Dict[str, Iterable[int]], sent: Dict[str, List[int]]) -> int:
    """After apply: for each function, every encoded word (``sent[fn]``) must be in the shipped bytes
    (``final[fn]``, the ``.text.<fn>`` section) bit for bit outside the control field, as often as it was
    sent plus as often as a surviving original row (``kept[fn]``, indices into ``before[fn]``) already held
    it. A word some later step re-assembled from its text is missing and refuses ``hidden_desc_encoding``.
    Returns the number of encoded rows checked."""
    checked = 0
    for fn, words in sent.items():
        if not words:
            continue
        data = final.get(fn)
        if data is None:
            raise _refuse("hidden_desc_encoding",
                          f"function {fn}: the patched cubin has no .text.{fn}, so the shipped "
                          "global-memory words cannot be checked")
        have: Dict[int, int] = {}
        for i in range(0, len(data) - len(data) % 16, 16):
            w = int.from_bytes(data[i:i + 16], "little") & ~_CTRL
            have[w] = have.get(w, 0) + 1
        want: Dict[int, int] = {}
        for w in words:
            m = int(w) & ~_CTRL
            want[m] = want.get(m, 0) + 1
        pre = before.get(fn) or []
        for i in kept.get(fn) or ():
            ic = pre[i] if i < len(pre) else None
            if ic is not None and (int(ic) & ~_CTRL) in want:
                want[int(ic) & ~_CTRL] += 1
        for m, n in want.items():
            if have.get(m, 0) < n:
                raise _refuse(
                    "hidden_desc_encoding",
                    f"function {fn}: the patched kernel holds the encoded global-memory word {m:032x} "
                    f"{have.get(m, 0)} time(s), not {n}: a step after the encoding rebuilt it, so its "
                    "descriptor field is unproven", function=fn, word=f"{m:032x}")
        checked += len(words)
    return checked


def check_spacing(fn: str, data: bytes, encoded: Iterable[int], arch: str, *,
                  cubin: Optional[bytes] = None,
                  new_rows: Optional[Iterable[int]] = None,
                  branch_targets: Optional[Dict[int, Tuple[int, ...]]] = None,
                  decode: Optional[Callable[[List[int]], List[str]]] = None,
                  min_gap: int = MIN_GAP, kernel_min_gap: int = KERNEL_MIN_GAP,
                  min_war_gap: int = MIN_WAR_GAP) -> Optional[int]:
    """After apply, on the shipped function ``fn`` (``data``, its .text bytes; ``encoded``: the block's words,
    compared outside the control field, which must all be there; ``new_rows``: the shipped rows the patch
    inserted, which tell the block's rows from the kernel's by origin; without them a row whose word is
    encoded counts as the block's, the stricter floor): every row whose word reads a descriptor pair must
    issue at least ``min_gap`` (a block row) or ``kernel_min_gap`` (any other) cycles after the last write of
    the pair, and every write of a pair at least ``min_war_gap`` cycles after the last row that read it, on
    every CFG path: a forward min-distance over the blocks, each row costing its effective issue gap (the
    scheduler's law, ``issue_gap``), a taken branch nothing (which only under-counts), a callee entered from
    its CALL and its continuation reached from the CALL row (the callee's cycles uncounted).
    A path with no earlier write (or reader) is no hazard. Returns the smallest write -> block-row distance
    (None when no block row follows a write); refuses ``hidden_desc_spacing`` below a floor, and when the
    rows or the CFG cannot be read or the control flow is not fully resolved.

    A jump table is walked through its proven targets, as region facts do: ``branch_targets`` (``{BRX byte
    offset: (target offsets)}``), else the shipped cubin's own EIATTR_INDIRECT_BRANCH_TARGETS record of
    ``fn`` (``cubin``, read by ``jumptables``). A BRX without them leaves the CFG unresolved, which
    refuses."""
    rf = _rf()
    with rf.TIER_LOCK:
        return _check_spacing_locked(rf, fn, data, encoded, arch, cubin=cubin, new_rows=new_rows,
                                     branch_targets=branch_targets, decode=decode, min_gap=min_gap,
                                     kernel_min_gap=kernel_min_gap, min_war_gap=min_war_gap)


def issue_gap(stall: int, yld: int) -> int:
    """The scheduler's issue-gap law, the twin of sass-isa ``analyze_deps.effective_issue_gap`` (a test holds
    the two equal): at least one cycle, two when the yield bit is clear and the stall is 0 or 1."""
    return max(int(stall), 2 if int(yld) == 0 else 1)


def _shipped_branch_targets(fn, texts, words, cubin, arch):
    """The shipped function's proven jump-table record, read from the patched cubin as the matcher reads
    the input's (None when it has no indirect branch, or when a site is unproven: the CFG then stays
    unresolved and the check refuses)."""
    from . import jumptables as _jt
    from .matcher import FunctionRows
    rows = FunctionRows(name=fn, texts=list(texts), ics=list(words),
                        addrs=[16 * i for i in range(len(texts))], labels={})
    if not _jt._site_rows(rows) or cubin is None:
        return None
    rows.jump_tables = _jt.read(cubin, rows, arch=arch)
    return _jt.regflow_records(rows)


def _shipped_rows(fn: str, data: bytes, encoded: Iterable[int], arch: str, decode) -> Tuple[
        List[int], List[str], Set[int]]:
    """(words, nvdisasm texts, rows holding an encoded word) of the shipped function."""
    n = len(data) // 16
    words = [int.from_bytes(data[16 * i:16 * i + 16], "little") for i in range(n)]
    want = {int(w) & ~_CTRL for w in encoded}
    rows = {i for i, w in enumerate(words) if (w & ~_CTRL) in want}
    if want and not rows:
        raise _refuse("hidden_desc_spacing",
                      f"function {fn}: none of the encoded global-memory words is in the shipped kernel, so "
                      "their spacing cannot be checked", function=fn)
    try:
        texts = list((decode or _default_decode(arch))(words))
    except Exception as e:                               # noqa: BLE001 - no oracle, no proof
        raise _refuse("hidden_desc_spacing",
                      f"function {fn}: nvdisasm could not read the shipped kernel ({e}), so the descriptor "
                      "spacing is unproven", function=fn) from None
    if len(texts) != n or not all(texts):
        raise _refuse("hidden_desc_spacing",
                      f"function {fn}: nvdisasm printed {len(texts)} texts for {n} words; the descriptor "
                      "spacing is unproven", function=fn)
    return words, texts, rows


def _shipped_cfg(rf, fn, texts, words, cubin, arch, branch_targets):
    """(program module, liveness CFG) of the shipped function; refuses ``hidden_desc_spacing`` when it
    cannot be built or is not fully resolved."""
    import contextlib
    m = rf.stall_mods()
    prog_mod, rliv = m["program"], m["liveness"]
    n = len(texts)
    try:
        rf.load_rw_tiers(arch)
        if branch_targets is None:
            branch_targets = _shipped_branch_targets(fn, texts, words, cubin, arch)
        bt = ({int(k): tuple(int(x) for x in v) for k, v in dict(branch_targets).items()}
              if branch_targets else None)
        prog = prog_mod.Program(texts, [16 * i for i in range(n)], name=fn, arch=arch, branch_targets=bt)
        # the scheduler's CFG reads a BRX's landings only inside jump_table_landings (as region facts do)
        landing = (m["cfg"].jump_table_landings(bt, list(getattr(prog, "texts", None) or texts))
                   if bt and m.get("cfg") is not None else contextlib.nullcontext())
        with landing:
            liv = rliv.Liveness(prog)
    except Exception as e:                               # noqa: BLE001 - any failure leaves it unproven
        raise _refuse("hidden_desc_spacing",
                      f"function {fn}: the shipped kernel's control flow could not be built "
                      f"({type(e).__name__}: {e}); the descriptor spacing is unproven", function=fn) from None
    if liv.unresolved:
        raise _refuse("hidden_desc_spacing",
                      f"function {fn}: the shipped kernel's control flow is not fully resolved (an indirect "
                      "branch without proven targets, or a transfer regflow cannot follow), so a path to a "
                      "global-memory op of the block could go unchecked; the descriptor spacing is unproven",
                      function=fn, brx_refusal=getattr(prog, "brx_refusal", None))
    # a callee is entered from its CALLs (else it is a root no write reaches); its continuation is still
    # reached from the CALL row alone, which leaves the callee's cycles uncounted: the safe side
    try:
        return rf.call_edge_cfg(liv.cfg, prog, strict=True)
    except InlineSassError as e:
        # an older sass-isa cannot add the callee edges: a read inside a callee would go unmeasured
        raise _refuse("hidden_desc_spacing",
                      f"function {fn}: {e.message}; a descriptor read in the callee could go unchecked",
                      function=fn) from None


def _min_distances(cfg, n: int, gap: List[int], sources: Set[int], sinks: Set[int],
                   fn: str) -> Dict[int, int]:
    """{sink row: the fewest cycles from the last source before it, over every path} (a sink no source
    reaches is left out)."""
    inf = 1 << 30
    nb = len(cfg.blocks)

    def walk(b: int, d: int, out: Optional[Dict[int, int]]) -> int:
        start, end = cfg.blocks[b]          # end exclusive (sass_sched.cfg)
        for i in range(start, min(end, n)):
            if out is not None and i in sinks and d < inf:
                out[i] = min(out.get(i, inf), d)
            if i in sources:
                d = 0
            d = min(inf, d + gap[i])
        return d

    d_in, d_out = [inf] * nb, [inf] * nb
    first, rounds = True, 0
    while True:
        changed = False
        for b in cfg.rpo:
            din = min([d_out[pb] for pb, _k in cfg.pred.get(b, [])] or [inf])
            if first or din != d_in[b]:
                d_in[b] = din
                out = walk(b, din, None)
                if out != d_out[b]:
                    d_out[b] = out
                    changed = True
        first = False
        rounds += 1
        if not changed:
            break
        if rounds > 4 * nb + 8:
            raise _refuse("hidden_desc_spacing",
                          f"function {fn}: the descriptor spacing did not settle over the CFG; unproven",
                          function=fn)
    got: Dict[int, int] = {}
    for b in range(nb):
        walk(b, d_in[b], got)
    return got


def _check_spacing_locked(rf, fn, data, encoded, arch, *, cubin, new_rows, branch_targets, decode, min_gap,
                          kernel_min_gap, min_war_gap):
    words, texts, enc_rows = _shipped_rows(fn, data, encoded, arch, decode)
    n = len(words)
    block_rows = set(enc_rows) if new_rows is None else {int(i) for i in new_rows}
    # every row whose word reads a pair: the block's and the kernel's own
    readers: Dict[int, Tuple[int, ...]] = {}
    for i, t in enumerate(texts):
        urs = rf.row_desc_urs(arch, t, words[i])
        if urs:
            readers[i] = urs
    if new_rows is not None:
        if block_rows and max(block_rows) >= n:
            raise _refuse("hidden_desc_spacing",
                          f"function {fn}: the patch's inserted rows ({max(block_rows)}) lie past the "
                          f"shipped kernel's {n} rows; the applied program and the cubin disagree",
                          function=fn)
        stray = sorted(i for i in block_rows if i in readers and i not in enc_rows)
        if stray:
            raise _refuse(
                "hidden_desc_encoding",
                f"function {fn}: row {stray[0]} ({texts[stray[0]]!r}), which the patch inserted, reads a "
                "descriptor pair but is none of the encoded words: something rebuilt it, so its field is "
                "unproven", function=fn, row=stray[0])
    cfg = _shipped_cfg(rf, fn, texts, words, cubin, arch, branch_targets)
    from rsi_core import ctrl as _ctrl
    gap = [issue_gap(_ctrl.get(w, "stall"), _ctrl.get(w, "yield")) for w in words]
    rw = rf.stall_mods()["sass_rw"]

    def writes(i: int, units: Set[str]) -> bool:
        try:
            got = set(rw.classify(texts[i]).writes)
        except Exception:                                # noqa: BLE001 - unreadable counts as a write
            # a row the model cannot read counts as a write of the pair if it names either half (a false
            # refusal, never a missed write)
            return any(re.search(r"\b%s\b" % u, texts[i]) for u in units)
        return bool(got & units)

    found: List[int] = []
    for pair in sorted(set(readers.values())):
        units = {"UR%d" % u for u in pair}
        writers = {i for i in range(n) if writes(i, units)}
        if not writers:
            continue
        reads = {i for i, p in readers.items() if p == pair}
        for i, d in sorted(_min_distances(cfg, n, gap, writers, reads, fn).items()):
            floor = min_gap if i in block_rows else kernel_min_gap
            if i in block_rows:
                found.append(d)
            if d < floor:
                raise _refuse(
                    "hidden_desc_spacing",
                    f"function {fn}: row {i} ({texts[i]!r}) reads its descriptor pair UR{pair[0]} {d} "
                    f"cycle(s) after a write of it on some path, under the {floor} cycles this check holds. "
                    "The fix: put the global-memory op later in the block, or keep the kernel's descriptor "
                    "load away from it",
                    function=fn, row=i, cycles=d, pair=list(pair), floor=floor)
        for i, d in sorted(_min_distances(cfg, n, gap, reads, writers, fn).items()):
            if d < min_war_gap:
                raise _refuse(
                    "hidden_desc_spacing",
                    f"function {fn}: row {i} ({texts[i]!r}) rewrites the descriptor pair UR{pair[0]} {d} "
                    f"cycle(s) after a row that reads it on some path, under the {min_war_gap} allowed",
                    function=fn, row=i, cycles=d, pair=list(pair), floor=min_war_gap)
    return min(found) if found else None
