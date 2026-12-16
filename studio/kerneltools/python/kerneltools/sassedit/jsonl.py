"""The QRC JSONL program text: branch target encodings, rendering words to
rows, and reading rows back to words."""
from __future__ import annotations

import copy
import json
import os
import re
from pathlib import Path
from kerneltools.sassedit import session as _session
from kerneltools.sassedit import attrs as _attrs
from rsi_core import ctrl as _ctrl
from rsi_core import nvdisasm as _nvd

_S = _session.current


def _manifest_kernel_name_for_bin(path: Path, cubin_dir: str) -> str | None:
    """The full kernel name the dump's manifest records for a bin: cuda-edit caps long names into a
    hashed stem."""
    if not cubin_dir:
        return None
    try:
        manifest = json.loads((path.parent.parent / "manifest.json").read_text())
        for cubin in manifest.get("cubins", []):
            if cubin.get("dir") != cubin_dir:
                continue
            for kernel in cubin.get("kernels", []):
                if kernel.get("bin") == path.name:
                    return str(kernel["name"])
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return None
    return None


def _source_meta_for_bin(path: Path, words: list[int], kernel_name: str | None = None) -> dict[str, str]:
    data = _tools._instruction_bytes(words)
    cubin_dir = path.parent.name if path.parent.name.startswith("cubin") else ""
    source_bin = f"{cubin_dir}/{path.name}" if cubin_dir else path.name
    if kernel_name is None:
        kernel_name = _manifest_kernel_name_for_bin(path, cubin_dir) or path.stem
    return {
        "source_bin": source_bin, "source_kernel": kernel_name, "source_cubin_dir": cubin_dir,
        "source_len": str(len(data)), "source_sha256": _tools._sha256_bytes(data),
    }


def _nvdisasm_sm() -> str:
    # an explicit QRC_SM wins (read live); else the material's SM; else the default
    env = os.environ.get("QRC_SM")
    if env:
        return env
    sm = _session.material_sm()
    return f"SM{sm}" if sm is not None else _common.DEFAULT_SM


def _nvdisasm_raw_text(words: list[int], *flags: str) -> str:
    """`nvdisasm --binary <sm>` text for a raw word stream, through the one door."""
    try:
        return _nvd.disasm(_tools._instruction_bytes(words), *flags, arch=_nvdisasm_sm())
    except (_nvd.Error, _nvd.Unavailable) as exc:
        raise SystemExit(getattr(exc, "stderr", "") or str(exc)) from exc


_HEX = re.compile(r"0x[0-9a-fA-F]+")


def _nvdisasm_word_at_pc(word: int, pc: int) -> str:
    """The word's text where it sits, at pc.

    The door keeps a warm nvdisasm only for base 0 and FAR_BASE, never one per pc (rsi_core
    nvdisasm._warm_base), and a cold call costs 0.25-0.3 s. So one warm call decodes the word
    twice, at FAR_BASE and at FAR_BASE + 16, and _moved_to_pc reads the row at pc from the pair:
    nvdisasm prints a word differently at two pcs only in its PC-relative targets, the rule the
    door's words() already rests on. A pair that does not differ in exactly that way is decoded
    by the cold call at pc instead (_word_at_pc_cold)."""
    if pc % 16:
        raise SystemExit(f"pc 0x{pc:x} is not 16-byte aligned")
    base = _nvd.FAR_BASE
    rows = {}
    for line in _nvdisasm_raw_text([word, word], "--base-address", hex(base)).splitlines():
        m = _common.NVDISASM_PC_RE.search(line)
        if m:
            rows[int(m.group(1), 16)] = _common._pc_row_text(m)
    got = _moved_to_pc(rows.get(base), rows.get(base + 16), base, pc)
    return got if got is not None else _word_at_pc_cold(word, pc)


# nvdisasm does its target arithmetic in 64 bits; a kernel's pcs and targets sit far below this
_PC_LIMIT = 1 << 48


def _moved_to_pc(a, b, base: int, pc: int):
    """Row ``a`` (the word at ``base``) as it reads at ``pc``, given ``b``, the same word at
    base + 16, or None. The rows must match outside their hex tokens, and tokens pair by position:
    one that moved by exactly 16 is a PC-relative target and becomes its value at pc; one that did
    not move stays as printed. The move by 16 is what proves the token is pc + displacement, so its
    value at pc may be 0 or below 0 too: nvdisasm prints a target as a signed 64-bit number, 0 as
    0x0 and one below 0 as -0x<magnitude> (a moved RET.REL's function-relative target 0, read at its
    old pc and again at its new one). None for anything else: another move, a moved token that is
    signed or not printed as nvdisasm prints a value (lower case, no leading zeros), a pc or a
    target's magnitude at or past _PC_LIMIT, or a missing row."""
    if a is None or b is None or _HEX.sub("#", a) != _HEX.sub("#", b) or pc >= _PC_LIMIT:
        return None
    out, at = [], 0
    for m, other in zip(_HEX.finditer(a), _HEX.findall(b)):
        va, vb = int(m.group(0), 16), int(other, 16)
        if va == vb:
            continue
        if vb - va != 16 or m.group(0) != f"0x{va:x}" or other != f"0x{vb:x}" \
                or a[m.start() - 1:m.start()] == "-":
            return None
        v = va - base + pc
        if not -_PC_LIMIT < v < _PC_LIMIT:
            return None
        out.append(a[at:m.start()])
        out.append(f"0x{v:x}" if v >= 0 else f"-0x{-v:x}")
        at = m.end()
    out.append(a[at:])
    return "".join(out)


def _word_at_pc_cold(word: int, pc: int) -> str:
    """The word decoded alone at --base-address pc: a cold nvdisasm call."""
    text = _nvdisasm_raw_text([word], "--base-address", hex(pc))
    for line in text.splitlines():
        m = _common.NVDISASM_PC_RE.search(line)
        if m and int(m.group(1), 16) == pc:
            return _common._pc_row_text(m)
    raise SystemExit(f"nvdisasm did not decode instruction at pc 0x{pc:x}")


def nvdisasm_words_by_pc(words: list[int]) -> dict[int, str]:
    out: dict[int, str] = {}
    for line in _nvdisasm_raw_text(words).splitlines():
        m = _common.NVDISASM_PC_RE.search(line)
        if m:
            out[int(m.group(1), 16)] = _common._pc_row_text(m)
    return out


def _branch_target(sass: str, pc: int) -> int | None:
    m = _common.PCREL_RE.match(sass.strip())
    if not m:
        return None
    target = m.group("target")
    try:
        return pc + int(target, 0)
    except ValueError:
        return None


def _absolute_pcrel_target(sass: str) -> int | None:
    m = _common.PCREL_RE.match(sass.strip())
    if not m:
        return None
    try:
        return int(m.group("target"), 0)
    except ValueError:
        return None


def _branch_display_to_label(sass: str, label: str) -> str:
    m = _common.PCREL_RE.match(sass.strip())
    if not m:
        return sass
    return f"{m.group('head')}{label}{m.group('tail')}".strip()


def _is_int_literal(value: str) -> bool:
    try:
        int(value, 0)
    except ValueError:
        return False
    return True


def _branch_label_target(sass: str, labels: dict[str, int]) -> tuple[str, int] | None:
    m = _common.PCREL_RE.match(sass.strip())
    if not m:
        return None
    token = m.group("target")
    if token not in labels:
        if not _is_int_literal(token):
            raise SystemExit(f"unresolved branch label {token!r} in {sass!r}")
        return None
    return f"{m.group('head')}{token}{m.group('tail')}".strip().rstrip(";"), labels[token]


def _ret_rel_label_target(sass: str, labels: dict[str, int]) -> int | None:
    m = _common.RET_REL_LABEL_RE.match(sass.strip())
    if not m:
        return None
    token = m.group("target")
    if token not in labels:
        if not _is_int_literal(token):
            raise SystemExit(f"unresolved RET.REL label {token!r} in {sass!r}")
        return None
    return labels[token]


def _ret_rel_display_to_label(sass: str, label: str) -> str:
    m = _common.RET_REL_LABEL_RE.match(sass.strip())
    if not m:
        return sass
    return f"{m.group('head')}{label}{m.group('tail')}".strip()


def _signed_from_bits(value: int, bits: int) -> int:
    sign = 1 << (bits - 1)
    return value - (1 << bits) if value & sign else value


def _ret_rel_target_from_text(sass: str, pc: int) -> int | None:
    m = _common.RET_REL_TARGET_RE.match(sass.strip())
    if m is None:
        return None
    value = int(m.group("target"), 0)
    if value < 0:
        return pc + value
    if value >= (1 << (_common.RET_REL_SOLVER_IMM_BITS - 1)):
        return pc + _signed_from_bits(value, _common.RET_REL_SOLVER_IMM_BITS) + _common.RET_REL_SOLVER_TARGET_BIAS
    return value


def _ret_rel_target_from_word(word: int, pc: int) -> int | None:
    decoded = _nvdisasm_word_at_pc(word, pc)
    m = _common.RET_REL_TARGET_RE.match(decoded)
    if m is None:
        return None
    return int(m.group("target"), 0)


def _reencode_ret_rel_word(word: int, pc: int, target_pc: int) -> int:
    decoded = _nvdisasm_word_at_pc(word, pc)
    m = _common.RET_REL_TARGET_RE.match(decoded)
    if m is None:
        raise ValueError(f"could not parse nvdisasm RET.REL text {decoded!r}")
    displacement = target_pc - pc
    ret_sass = f"{m.group('head')}{_edits._format_signed_hex(displacement)}{m.group('tail')}"
    new_word = _asm._assemble_sass_word_quiet(ret_sass, control=_asm._control_from_word(word))
    new_decoded = _nvdisasm_word_at_pc(new_word, pc)
    new_match = _common.RET_REL_TARGET_RE.match(new_decoded)
    if new_match is None or int(new_match.group("target"), 0) != target_pc:
        raise ValueError(
            f"RET.REL validation failed after re-encode: "
            f"wanted target 0x{target_pc:x}, got {new_decoded!r}"
        )
    return new_word


def _encode_bssy_target(word: int, displacement: int) -> int:
    # Blackwell BSSY's compact PC-relative target field (bits 34..62): displacement = encoded * 4 + 0x10.
    # The selected schema renders a wider operand that overlaps other fields, so this fail-closed local
    # encoder stands until it is regenerated.
    if (displacement - 0x10) % 4:
        raise ValueError(f"BSSY displacement 0x{displacement:x} is not encodable")
    encoded = (displacement - 0x10) // 4
    if not (0 <= encoded < (1 << 29)):
        raise ValueError(f"BSSY displacement 0x{displacement:x} is outside local encoder range")
    mask = ((1 << 29) - 1) << 34
    return (word & ~mask) | (encoded << 34)


# an LEPC word's displacement (``target - pc - 16``, signed, bits 24..81, read off nvcc 13.4 words):
# an operand field that never overlaps the control word, which the re-encode relies on
_LEPC_FIELD = (1 << 82) - (1 << 24)
if _LEPC_FIELD & _ctrl.CTRL_MASK:
    raise ImportError("the LEPC displacement field overlaps rsi_core.ctrl's control word")


def _reencode_lepc_word(sass: str, word: int, displacement: int, pc: int, target_pc: int) -> int:
    """An ``LEPC Rn, <disp>`` word re-aimed at ``target_pc``, fail-closed twice: the assembler's word may
    differ only in the displacement field, and nvdisasm must decode it back to the same register and
    target."""
    m = _common.LEPC_RE.match(sass.strip())
    if m is None:
        raise ValueError(f"not an LEPC row: {sass!r}")
    new_sass = f"{m.group('head')}{_edits._format_signed_hex(displacement)}{m.group('tail')}"
    new_word = _asm._assemble_sass_word_quiet(new_sass, control=_asm._control_from_word(word))
    if (new_word ^ word) & ~_LEPC_FIELD:
        raise ValueError(
            f"LEPC re-encode at pc 0x{pc:x} changed bits outside the "
            f"displacement field (0x{(new_word ^ word) & ~_LEPC_FIELD:x}); "
            f"the compiler's word would not survive: {sass!r}"
        )
    decoded = _nvdisasm_word_at_pc(new_word, pc)
    m2 = _common.LEPC_RE.match(decoded.strip())
    if (m2 is None or m2.group("reg") != m.group("reg") or int(m2.group("target"), 0) != target_pc):
        raise ValueError(
            f"LEPC validation failed after re-encode: wanted {m.group('reg')} "
            f"= 0x{target_pc:x} at pc 0x{pc:x}, got {decoded!r}"
        )
    return new_word


def _encode_pcrel_word(sass: str, word: int, displacement: int) -> int:
    """The branch ``word`` (its text ``sass``) with its PC-relative displacement set, not yet checked."""
    if _common.BSSY_RE.match(sass.strip()):
        return _encode_bssy_target(word, displacement)
    branch_sass = _common.PCREL_RE.sub(
        lambda m: f"{m.group('head')}{_edits._format_signed_hex(displacement)}{m.group('tail')}",
        sass,
    )
    return _asm._assemble_sass_word_quiet(branch_sass, control=_asm._control_from_word(word))


def _check_pcrel_target(decoded: str, target_pc: int) -> None:
    """Refuse a re-encoded branch whose word, read where it sits (``decoded``), names another target."""
    if _absolute_pcrel_target(decoded) != target_pc:
        raise ValueError(
            f"PC-relative validation failed after re-encode: "
            f"wanted target 0x{target_pc:x}, got {decoded!r}"
        )


def _reencode_pcrel_word(sass: str, word: int, displacement: int, pc: int, target_pc: int) -> int:
    new_word = _encode_pcrel_word(sass, word, displacement)
    _check_pcrel_target(_nvdisasm_word_at_pc(new_word, pc), target_pc)
    return new_word


def check_pcrel_targets(words: list[int], targets: dict[int, int]) -> None:
    """``targets``: ``{row: target pc}`` for rows of ``words`` that _encode_pcrel_word re-encoded. Each is
    checked as _reencode_pcrel_word checks one, the first mismatch in row order refused, but from one
    nvdisasm pass over those words at their own pcs, NOPs elsewhere: a check of its own costs a cold
    nvdisasm run of 0.25-0.3 s, and ktime's direct capture of a 7,600-row kernel re-encodes ~800
    branches. A row the pass does not read is checked on its own."""
    if not targets:
        return
    probe = [_common.NOP_WORD] * len(words)
    for row in targets:
        probe[row] = words[row]
    try:
        by_pc = nvdisasm_words_by_pc(probe)
    except (OSError, SystemExit, ValueError):
        by_pc = {}
    for row in sorted(targets):
        decoded = by_pc.get(row * 16)
        if decoded is None:
            decoded = _nvdisasm_word_at_pc(words[row], row * 16)
        _check_pcrel_target(decoded, targets[row])


def _build_program_text(
    words: list[int], origins: list[str] | None = None, attrs: list[str] | None = None,
    labels: bool = False, source_meta: dict[str, str] | None = None,
    extra_label_targets: list[int] | None = None,
    indirect_targets_by_branch: dict[int, list[int]] | None = None,
    allow_undecoded: bool | None = None,
) -> str:
    root, schema, rt, sd, synthlib, _sa = _tools._load_nv(require_freeform=False)
    variants = schema["variants"]
    route = _tools._router_for_schema(schema, synthlib)
    source_meta = dict(source_meta or {})
    if allow_undecoded is None:
        allow_undecoded = source_meta.pop(_common.QRC_INTERNAL_ALLOW_UNDECODED_META, "0") == "1"
    else:
        source_meta.pop(_common.QRC_INTERNAL_ALLOW_UNDECODED_META, None)
    order, order_digest = _tools._decode_order(sd, schema)
    schema_file = _tools._active_schema(root)
    schema_id = _tools._decode_memo_id(str(schema_file), order_digest)
    wc = _S().decoded_words
    decoded_rows: list[tuple[str | None, str, bool]] = []
    # route once, then decode every word the memo lacks in one engine round trip per variant
    vks = [route(ic) for ic in words]
    misses = [(vk, ic) for vk, ic in zip(vks, words) if vk
              and wc.get((schema_id, ic)) in (None, "<no-variant>")]
    if misses:
        if len(wc) > _common._DECODE_WORD_CACHE_MAX:
            wc.clear()
        for (_vk, ic), text in _text._decode_word_texts(sd, variants, misses, order=order).items():
            wc[(schema_id, ic)] = text
    for i, ic in enumerate(words):
        pc = i * 16
        vk = vks[i]
        if not vk:
            if allow_undecoded:
                decoded_rows.append((None, _common.UNDECODED_SASS, True))
                continue
            # When the control word is at fault, name the field rather than blame the schema. The yield
            # rule (no stall of 12 or more with yield 1) is named when clearing the yield alone makes the
            # word route, which also covers the 13.5 variants that read control bits in their own
            # route_when (sm_100a's LEA_1C11 excludes stall 12 with yield 1). A word another rule refuses
            # as well is illegal_control, and that message also names the broken yield rule, so neither
            # fix alone is a surprise.
            c = _cubin.decode_control_word(ic)
            why = _cubin.yield_rule_broken(c["stall"], c["yield"])
            if why and route(_cubin.put_control(ic, {"yield": 0})):
                # an unencodable stall and yield
                raise ValueError(
                    f"{_cubin.UNENCODABLE_YIELD}: sass_isa could not route instruction at pc "
                    f"0x{pc:x} (word={ic:032x}) because its control word has {why}. The edit "
                    "that set or folded this stall must keep it at 11 or less, or clear the "
                    "yield")
            if route(ic, body_only=True) is not None:
                # the instruction bits route, so the control_legality table refused the control word
                raise ValueError(
                    f"{_cubin.ILLEGAL_CONTROL}: sass_isa could not route instruction at pc 0x{pc:x} "
                    f"(word={ic:032x}) because the schema's control_legality table refuses its "
                    f"control word for this instruction (stall {c['stall']}, yield {c['yield']}, "
                    f"write barrier {c['wr_barrier']}, read barrier {c['rd_barrier']}, wait mask "
                    f"0x{c['wait_mask']:x}, reuse 0x{c['reuse']:x}"
                    f"{f'; it also has {why}' if why else ''}). The "
                    "edit that set this control word must give the instruction one it can have")
            raise ValueError(
                f"sass_isa could not route instruction at pc 0x{pc:x} "
                f"(word={ic:032x}) with {_tools._active_schema(root)}; update that "
                "schema (or check the cubin's SM arch) before exporting editable JSONL"
            )
        cached_text = wc.get((schema_id, ic))
        if cached_text is not None and cached_text != "<no-variant>":
            decoded_rows.append((vk, cached_text, False))
            continue
        try:
            text = sd.decode_ic(variants[vk], ic, order=order)
            if len(wc) > _common._DECODE_WORD_CACHE_MAX:
                wc.clear()
            wc[(schema_id, ic)] = text
            decoded_rows.append((vk, text, False))
        except Exception as exc:
            decoder = _tools.decoder_unavailable(sd, exc)
            if decoder is not None:
                # the decoder failed, not the word: allow_undecoded would turn a missing binary into
                # UNDECODED rows
                raise ValueError(
                    f"cannot decode {vk} at pc 0x{pc:x}: {decoder}. Decoding needs "
                    "the regen-rs `sass` binary (there is no Python fallback), so "
                    f"this is not a schema problem: {_tools.DECODER_FIX}"
                ) from exc
            if allow_undecoded:
                decoded_rows.append((vk, _common.UNDECODED_SASS, True))
                continue
            raise ValueError(
                f"sass_isa failed to decode {vk} at pc 0x{pc:x} "
                f"(word={ic:032x}) with {_tools._active_schema(root)}; update that "
                f"schema before exporting editable JSONL (the decoder said: "
                f"{type(exc).__name__}: {exc})"
            ) from exc
    rows = [(ic, "") for ic in words]
    templates = rt.build_templates(variants, route, rows)

    origins = origins or [f"0x{i * 16:x}" for i in range(len(words))]
    attrs = attrs or ["" for _ in words]
    if len(origins) != len(words):
        raise ValueError(f"internal error: {len(origins)} old_pc entries for {len(words)} instruction(s)")
    if len(attrs) != len(words):
        raise ValueError(f"internal error: {len(attrs)} attr entries for {len(words)} instruction(s)")
    _changes._validate_text_provenance(origins, attrs, source_meta)
    label_by_pc: dict[int, str] = {}
    # allow-undecoded mode asks nvdisasm for no missing decode data: labels come from solver text and
    # metadata
    undecoded_count = sum(1 for _vk, _sass, undecoded in decoded_rows if undecoded)
    # lazy branch-target fallback: nvdisasm runs once, only for a row whose solver text is branch-shaped
    # and did not resolve (~300 ms per novel stream). Sound because solver and nvdisasm text agree on
    # branch shape for every row here (round-tripped at dump, oracle-verified at assembly).
    _nv_lazy: dict = {}

    def _nv_text(pc: int) -> str:
        if not labels or undecoded_count:
            return ""
        if "by_pc" not in _nv_lazy:
            _nv_lazy["by_pc"] = nvdisasm_words_by_pc(words)
        return _nv_lazy["by_pc"].get(pc, "")
    indirect_targets_by_branch = indirect_targets_by_branch or {}
    if labels:
        for target in extra_label_targets or []:
            if target % 16 or not (0 <= target < len(words) * 16):
                raise SystemExit(f"label target 0x{target:x} is outside the decompiled kernel body")
            label_by_pc.setdefault(target, f"L_{target:04x}")
        for branch_pc, targets in indirect_targets_by_branch.items():
            if branch_pc % 16 or not (0 <= branch_pc < len(words) * 16):
                raise SystemExit(f"indirect branch pc 0x{branch_pc:x} is outside the decompiled kernel body")
            for target in targets:
                if target % 16 or not (0 <= target < len(words) * 16):
                    raise SystemExit(f"indirect target 0x{target:x} is outside the decompiled kernel body")
                label_by_pc.setdefault(target, f"L_{target:04x}")
        for i, ic in enumerate(words):
            _vk, sass, undecoded = decoded_rows[i]
            if undecoded:
                continue
            target = _branch_target(sass, i * 16)
            if (target is None or target % 16 != 0
                    or not (0 <= target < len(words) * 16)) \
                    and _common.PCREL_RE.match(sass.strip()):
                target = _absolute_pcrel_target(_nv_text(i * 16))
            if target is None and _common.RET_REL_RE.match(sass.strip()):
                target = _ret_rel_target_from_text(sass, i * 16)
                if target is None:
                    target = _ret_rel_target_from_text(_nv_text(i * 16), i * 16)
            if target is not None and target % 16 == 0 and 0 <= target < len(words) * 16:
                label_by_pc.setdefault(target, f"L_{target:04x}")

    qrc_meta: dict[str, object] = {
        "format": _common.QRC_SASS_JSONL_FORMAT, "sass_isa": str(root), "source_meta": source_meta,
    }
    if allow_undecoded:
        qrc_meta["allow_undecoded"] = True
        qrc_meta["undecoded_count"] = undecoded_count
    lines = [
        json.dumps(
            {
                "_format": _common.NVRT_JSONL_FORMAT, "_schema": str(_tools._active_schema(root)),
                "_control": "stall105-108 yield109 wrb110-112 rdb113-115 wait116-121",
                "_templates": {vk: f"{value:x}" for vk, (value, _mask) in templates.items()},
                "_qrc": qrc_meta,
            }
        )
    ]
    rc = _S().rendered_rows
    if len(rc) > 300_000:
        rc.clear()
    for i, ic in enumerate(words):
        vk, sass, undecoded = decoded_rows[i]
        display_sass = sass
        target = None if undecoded else (_branch_target(sass, i * 16) if labels else None)
        if (labels and not undecoded
                and (target is None or target % 16 != 0
                     or not (0 <= target < len(words) * 16))
                and _common.PCREL_RE.match(sass.strip())):
            target = _absolute_pcrel_target(_nv_text(i * 16))
        if labels and target in label_by_pc:
            display_sass = _branch_display_to_label(display_sass, label_by_pc[target])
        ret_target = None
        if labels and not undecoded and _common.RET_REL_RE.match(sass.strip()):
            ret_target = _ret_rel_target_from_text(sass, i * 16)
            if ret_target is None:
                ret_target = _ret_rel_target_from_text(_nv_text(i * 16), i * 16)
            if ret_target in label_by_pc:
                display_sass = _ret_rel_display_to_label(display_sass, label_by_pc[ret_target])
        # a row's line is a pure function of this tuple, so the memo is exact under any edit, length
        # changes included
        row_key = (
            schema_id, ic, origins[i], attrs[i], undecoded, allow_undecoded,
            label_by_pc.get(i * 16) if labels else None,
            label_by_pc.get(target) if labels else None,
            label_by_pc.get(ret_target) if labels else None,
            tuple(label_by_pc[t] for t in indirect_targets_by_branch[i * 16])
            if labels and i * 16 in indirect_targets_by_branch else None,
            templates.get(vk, (None,))[0] if vk else None,
        )
        line = rc.get(row_key)
        if line is not None:
            lines.append(line)
            continue
        compact = rt.compact_encode(ic, vk, templates)
        compact_v = compact.get("v")
        if undecoded:
            compact_v = compact.get("v", "")
            if not isinstance(compact_v, str):
                compact_v = ""
        elif not isinstance(compact_v, str) or not compact_v:
            raise ValueError(
                f"sass_isa compact encoder omitted variant for pc 0x{i * 16:x} "
                f"(word={ic:032x}); update schema.json before exporting editable JSONL"
            )
        row: dict[str, object] = {
            "old_pc": None if origins[i] == "new" else _workspace._pc_hex(int(origins[i], 0)),
            "s": display_sass, "v": compact_v, "c": compact["c"],
        }
        if "u" in compact:
            row["u"] = compact["u"]
        if "x" in compact:
            row["x"] = compact["x"]
        if undecoded:
            row["undecoded"] = True
        if labels and i * 16 in label_by_pc:
            row["labels"] = [label_by_pc[i * 16]]
        if labels and target in label_by_pc:
            row["target"] = label_by_pc[target]
        if labels and ret_target in label_by_pc:
            row["target"] = label_by_pc[ret_target]
        if labels and i * 16 in indirect_targets_by_branch:
            row["indirect_targets"] = [label_by_pc[t] for t in indirect_targets_by_branch[i * 16]]
        if attrs[i]:
            row["attrs"] = attrs[i]
        line = json.dumps(row)
        rc[row_key] = line
        lines.append(line)
    return "\n".join(lines) + "\n"


_JSONL_MISSING = object()


def _normalize_jsonl_old_pc(value: object, path: Path, lineno: int) -> str:
    if value is _JSONL_MISSING:
        raise ValueError(f"{path}:{lineno}: instruction old_pc is required; use null for new instructions")
    if value is None:
        return "new"
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ValueError(f"{path}:{lineno}: instruction old_pc must be null, integer, or a non-empty string")
    if isinstance(value, str) and not value:
        raise ValueError(f"{path}:{lineno}: instruction old_pc must be null, integer, or a non-empty string")
    try:
        parsed = int(value) if isinstance(value, int) else int(value, 0)
        return f"0x{parsed:x}"
    except ValueError as exc:
        raise ValueError(f"{path}:{lineno}: bad instruction old_pc {value!r}") from exc


def _normalize_jsonl_attrs(value: object, path: Path, lineno: int) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return ",".join(_attrs._attr_items(value))
    if isinstance(value, list) and all(isinstance(item, str) and item for item in value):
        return ",".join(_attrs._attr_items(",".join(value)))
    raise ValueError(f"{path}:{lineno}: instruction attrs must be a string or list of strings")


def _qrc_original_display_sass(row: dict[str, object], decoded_sass: str) -> str:
    target = row.get("target")
    if isinstance(target, str) and target:
        if _common.RET_REL_RE.match(decoded_sass.strip()):
            return _ret_rel_display_to_label(decoded_sass, target)
        return _branch_display_to_label(decoded_sass, target)
    return decoded_sass


_SCHEMA_SM_RE = re.compile(r"[/\\]sm_(\d+)a?[/\\]")


def _sm_from_schema_path(value: object) -> int | None:
    """SM number from a per-arch schema path; None for the root schema."""
    m = _SCHEMA_SM_RE.search(str(value or ""))
    return int(m.group(1)) if m else None


def _read_qrc_jsonl(path: Path, need_instructions: bool = True):
    # content key, never size+mtime: a resident worker outlives a dump dir remade at the same path
    cache_key, jsonl_bytes = _files._cached_file(path)
    cached = _S().jsonl.get(cache_key)
    if cached is not None:
        # the SM rides in the entry: a companion memo could be evicted between two reads
        templates, labels, lines, source_meta, instruction_json, sm = cached
        _tools._set_active_sm(sm)
        # the first four containers hold immutable elements; instructions are decoded from stored JSON,
        # an independent tree without deep-copying thousands of dicts (_read_qrc_text skips even that)
        return (dict(templates), dict(labels), list(lines), dict(source_meta),
                json.loads(instruction_json) if need_instructions else [])

    templates: dict[str, tuple[int, int]] = {}
    source_meta: dict[str, str] = {}
    allow_undecoded = False
    labels: dict[str, int] = {}
    lines: list[tuple[int, str]] = []
    instructions: list[dict[str, object]] = []
    origins: list[str] = []
    attrs_by_row: list[str] = []
    saw_meta = False
    sm = None
    # the bytes the key names, never a second read of the path
    for lineno, raw in enumerate(jsonl_bytes.decode().splitlines(), 1):
        stripped = raw.strip()
        if not stripped:
            continue
        try:
            item = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"{path}:{lineno}: expected {_common.QRC_SASS_JSONL_FORMAT} JSONL; "
                "legacy semicolon solver text is no longer a .sass source"
            ) from exc
        if not isinstance(item, dict):
            raise ValueError(f"{path}:{lineno}: JSONL row must be an object")
        if not saw_meta:
            if item.get("_format") != _common.NVRT_JSONL_FORMAT:
                raise ValueError(
                    f"{path}:{lineno}: expected {_common.NVRT_JSONL_FORMAT} compact JSONL header with _qrc metadata"
                )
            raw_qrc = item.get("_qrc")
            if not isinstance(raw_qrc, dict) or raw_qrc.get("format") != _common.QRC_SASS_JSONL_FORMAT:
                raise ValueError(f"{path}:{lineno}: unsupported QRC SASS JSONL format {raw_qrc!r}")
            raw_templates = item.get("_templates")
            if not isinstance(raw_templates, dict) or not raw_templates:
                raise ValueError(f"{path}:{lineno}: meta row must contain non-empty templates object")
            templates = {}
            for vk, value in raw_templates.items():
                if not isinstance(vk, str) or not isinstance(value, str):
                    raise ValueError(f"{path}:{lineno}: template keys and values must be strings")
                templates[vk] = (int(value, 16), 0)
            raw_source_meta = raw_qrc.get("source_meta", {})
            if not isinstance(raw_source_meta, dict):
                raise ValueError(f"{path}:{lineno}: source_meta must be an object")
            source_meta = {str(k): str(v) for k, v in raw_source_meta.items()}
            allow_undecoded = bool(raw_qrc.get("allow_undecoded"))
            if allow_undecoded:
                source_meta[_common.QRC_INTERNAL_ALLOW_UNDECODED_META] = "1"
            # text from a per-arch schema names it in the header: adopt that SM so re-encoding uses the
            # same schema
            sm = _sm_from_schema_path(item.get("_schema"))
            _tools._set_active_sm(sm)
            saw_meta = True
            continue
        row_type = item.get("type")
        if row_type is not None:
            raise ValueError(f"{path}:{lineno}: instruction rows omit type; this is {_common.QRC_SASS_JSONL_FORMAT}")
        pc = len(instructions) * 16
        if "sass" in item:
            raise ValueError(f"{path}:{lineno}: instruction sass was renamed to nv compact field s")
        if "original_sass" in item:
            raise ValueError(f"{path}:{lineno}: instruction original_sass was removed; original text is reconstructed")
        sass = item.get("s")
        if not isinstance(sass, str) or not sass.strip():
            raise ValueError(f"{path}:{lineno}: instruction s must be a non-empty string")
        raw_v = item.get("v")
        row_undecoded = bool(item.get("undecoded"))
        if row_undecoded:
            if not allow_undecoded:
                raise ValueError(f"{path}:{lineno}: undecoded row requires header _qrc.allow_undecoded")
            if raw_v not in ("", None):
                raise ValueError(f"{path}:{lineno}: undecoded row must not claim a SASS ISA variant")
            if sass.strip() != _common.UNDECODED_SASS:
                raise ValueError(
                    f"{path}:{lineno}: undecoded exact-byte row cannot edit s; "
                    f"leave it as {_common.UNDECODED_SASS!r} or replace the instruction explicitly"
                )
        elif raw_v == "":
            raise ValueError(
                f"{path}:{lineno}: compact row has empty v without undecoded=true; "
                "update sass_isa and re-export before editing this instruction"
            )
        if "pc" in item:
            raise ValueError(f"{path}:{lineno}: instruction pc is derived from row order; use old_pc for provenance")
        if "origin" in item:
            raise ValueError(f"{path}:{lineno}: instruction origin was renamed to old_pc")
        origin = _normalize_jsonl_old_pc(item.get("old_pc", _JSONL_MISSING), path, lineno)
        attrs = _normalize_jsonl_attrs(item.get("attrs", ""), path, lineno)
        origins.append(origin)
        attrs_by_row.append(attrs)
        label_values = item.get("labels", [])
        if label_values is None:
            label_values = []
        if not isinstance(label_values, list) or not all(isinstance(label, str) and label for label in label_values):
            raise ValueError(f"{path}:{lineno}: labels must be a list of non-empty strings")
        for label in label_values:
            if label in labels:
                raise ValueError(
                    f"{path}:{lineno}: duplicate label {label!r} at pc 0x{pc:x}; "
                    f"first defined at pc 0x{labels[label]:x}"
                )
            labels[label] = pc
        meta = f"origin={origin} pc=0x{pc:x}"
        target = item.get("target")
        if target is not None:
            if not isinstance(target, str) or not target:
                raise ValueError(f"{path}:{lineno}: target must be a non-empty string")
            meta += f" target={target}"
        indirect_targets = item.get("indirect_targets")
        if indirect_targets is not None:
            if not isinstance(indirect_targets, list) or not all(
                isinstance(label, str) and label for label in indirect_targets
            ):
                raise ValueError(f"{path}:{lineno}: indirect_targets must be a list of non-empty strings")
            meta += " indirect_targets=" + ",".join(indirect_targets)
        if attrs:
            meta += f" attrs={attrs}"
        lines.append((pc, f"{sass.strip()} ;; {meta}"))
        instructions.append(item)
    if not saw_meta:
        raise ValueError(f"{path}: missing {_common.NVRT_JSONL_FORMAT} header")
    _changes._validate_text_provenance(origins, attrs_by_row, source_meta)
    parsed = (templates, labels, lines, source_meta, instructions)
    # stored only once the whole text parsed
    _session.memo_put(_S().jsonl, cache_key, (
        dict(templates), dict(labels), list(lines), dict(source_meta),
        json.dumps(instructions, separators=(",", ":")), sm))
    return parsed


def _read_qrc_text(path: Path):
    # status and IR scans re-read the same jsonl several times per op; shallow copies keep mutations out
    # of the memo
    key = ("qrc_text", _files._cached_file(path)[0][2])
    hit = _files._derived_get(key)
    if hit is None:
        templates, labels, lines, source_meta, _instructions = _read_qrc_jsonl(
            path, need_instructions=False)
        hit = (templates, labels, lines, source_meta)
        _files._derived_put(key, hit)
    templates, labels, lines, source_meta = hit
    return (copy.copy(templates), copy.copy(labels), copy.copy(lines), copy.copy(source_meta))


def _pcrel_text_describes_word(sass: str, decoded_sass: str) -> bool:
    """A branch row's text and its word's decode differ only in the target. Only a row that still
    describes its own word may keep its bytes: the re-encode carries any other edit (a changed
    predicate)."""
    if not decoded_sass:
        return False
    # `decoded_sass` already carries the row's own label for the target, so this compares the whole row
    return _common.same_sass(sass, decoded_sass)


def _resolve_label_targets(words: list[int], pending: list) -> None:
    """Point every symbolic branch row at its label, re-encoding only rows whose target moved: one
    nvdisasm pass over the branch words reports every current target (re-encoding every row cost ~40 ms
    each). A row keeps its bytes only when its text still describes its word; if the batch pass fails,
    every row takes the per-row path."""
    if not pending:
        return
    # keep the queried words at their pcs, NOPs elsewhere, so edits reuse the oracle evidence; the final
    # whole-cubin oracle and redump still validate the program
    branch_words = [_common.NOP_WORD] * len(words)
    for index, *_ in pending:
        branch_words[index] = words[index]
    try:
        decoded_by_pc: dict[int, str] | None = nvdisasm_words_by_pc(branch_words)
    except (OSError, SystemExit, ValueError):
        decoded_by_pc = None
    for index, sass, pc, label_target, ret_label_target, text_ok in pending:
        both = label_target is not None and ret_label_target is not None
        # nvdisasm keys its output by position: trust the batch only where the row's own pc agrees
        decoded = (None if decoded_by_pc is None or pc != index * 16 else decoded_by_pc.get(pc))
        if label_target is not None:
            _label_sass, target_pc = label_target
            if (not text_ok or decoded is None or _absolute_pcrel_target(decoded) != target_pc):
                words[index] = _reencode_pcrel_word(sass, words[index], target_pc - pc, pc, target_pc)
        if ret_label_target is not None:
            # `both` means the batch decode no longer describes this row
            if decoded is None or both:
                current_target = _ret_rel_target_from_word(words[index], pc)
            else:
                match = _common.RET_REL_TARGET_RE.match(decoded)
                current_target = int(match.group("target"), 0) if match else None
            if current_target != ret_label_target:
                words[index] = _reencode_ret_rel_word(words[index], pc, ret_label_target)


def _read_text_program_with_meta(path: Path):
    # the verification state is part of the key: words assembled with SASS_ASSEMBLE_ORACLE_VERIFY=0 must
    # never serve a verified run (a real wrong-bytes escape). A content key, not path/mtime: one textedit
    # apply re-dumps the cubin into several tempdirs (7 identical ~250 ms parses). A hit must still adopt
    # the header's SM, so the header row is read either way.
    ck, data = _files._cached_file(path)
    cache_key = None
    try:
        head = json.loads(data.split(b"\n", 1)[0].decode())
        header_sm = _sm_from_schema_path(head.get("_schema"))
    except (ValueError, UnicodeDecodeError, AttributeError):
        header_sm = None
        memo = False
    else:
        _tools._set_active_sm(header_sm)
        memo = True
    _root, schema, rt, sd, _synthlib, _sa = _tools._load_nv(require_freeform=False)
    # the modifier order rows are checked against is in the key: under another order a row may read as
    # edited
    order, order_digest = _tools._decode_order(sd, schema)
    if memo:
        # the resolved schema too: the header's SM does not pin it
        cache_key = (ck[2], len(data), _session.material_sm(),
                     _tools._schema_identity(), order_digest,
                     _asm._oracle_verify_enabled())
        cached = _S().text_programs.get(cache_key)
        if cached is not None:
            words, origins, attrs, source_meta = cached
            return list(words), list(origins), list(attrs), dict(source_meta)

    variants = schema["variants"]
    # per-word decode memo: an edited program is a new file, but almost every row is a word decoded
    # before
    schema_file = _tools._active_schema(_root)
    schema_id = _tools._decode_memo_id(str(schema_file), order_digest)
    word_texts = _S().decoded_words
    if len(word_texts) > _common._DECODE_WORD_CACHE_MAX:
        word_texts.clear()
    templates, labels, lines, source_meta, instructions = _read_qrc_jsonl(path)
    allow_undecoded = source_meta.get(_common.QRC_INTERNAL_ALLOW_UNDECODED_META) == "1"
    words: list[int] = []
    origins: list[str] = []
    attrs: list[str] = []
    pending_labels: list[tuple[int, str, int, tuple[str, int] | None, int | None, bool]] = []
    # pre-pass: the compact rows' words and one engine round trip per variant for what the memo lacks;
    # a row this pass cannot decode is left to the loop, which refuses it
    pre_words: list[int | None] = [None] * len(instructions)
    pre_misses: list[tuple[str, int]] = []
    for i, row in enumerate(instructions):
        raw_v = row.get("v") if "v" in row and "c" in row else None
        if not isinstance(raw_v, str) or not raw_v or raw_v not in variants:
            continue
        compact_pre: dict[str, object] = {"v": raw_v, "c": row["c"]}
        if "u" in row:
            compact_pre["u"] = row["u"]
        if "x" in row:
            compact_pre["x"] = row["x"]
        try:
            pre_words[i] = word_pre = rt.compact_decode(compact_pre, templates)
        except Exception:
            continue
        if (schema_id, raw_v, word_pre) not in word_texts:
            pre_misses.append((raw_v, word_pre))
    for (vk_pre, word_pre), text in _text._decode_word_texts(sd, variants, pre_misses,
                                                             order=order).items():
        word_texts[(schema_id, vk_pre, word_pre)] = text
    def unedited_words() -> list[int | None]:
        """Each row's stored word while the row's text is still that word's, by the loop's own test below; an
        edited row counts by its text alone, since its old word may be another op's or name an offset its
        text no longer does. A word the batch left undecoded is decoded here."""
        out: list[int | None] = []
        for row, w in zip(instructions, pre_words):
            vk = row.get("v")
            text = None if w is None or vk not in variants else word_texts.get((schema_id, vk, w))
            if w is not None and vk in variants and text is None:
                try:
                    text = word_texts[(schema_id, vk, w)] = sd.decode_ic(variants[vk], w, order=order)
                except Exception:                               # noqa: BLE001 - the loop refuses it
                    text = None
            same = text is not None and _common.same_sass(str(row["s"]), _qrc_original_display_sass(row, text))
            out.append(w if same else None)
        return out

    # an atomic the loop re-assembles from its text gets the file's own descriptor pair; every row's
    # text counts, a text-only descriptor load too, and each unedited row's word (found only if an atomic
    # needs the pair)
    desc_kernel = _hidden_desc.edited_kernel(unedited_words, [str(row["s"]) for row in instructions])
    with desc_kernel as desc_ctx, _asm._batched_oracle_verify():
        for i, ((pc, line), row) in enumerate(zip(lines, instructions)):
            sass = str(row["s"]).strip()
            decoded_sass = ""
            if "v" in row and "c" in row:
                raw_v = row.get("v")
                if not isinstance(raw_v, str) or not raw_v:
                    if not allow_undecoded or row.get("undecoded") is not True or sass != _common.UNDECODED_SASS:
                        raise ValueError(
                            f"{path}: instruction {i}: compact row has no sass_isa variant; "
                            "update sass_isa and re-export before editing this instruction"
                        )
                    raw_v = ""
                if pre_words[i] is not None:
                    word = pre_words[i]
                else:
                    compact: dict[str, object] = {"v": raw_v, "c": row["c"]}
                    if "u" in row:
                        compact["u"] = row["u"]
                    if "x" in row:
                        compact["x"] = row["x"]
                    word = rt.compact_decode(compact, templates)
                vk = raw_v
                if vk:
                    try:
                        wkey = (schema_id, vk, word)
                        text = word_texts.get(wkey)
                        if text is None:
                            text = sd.decode_ic(variants[vk], word, order=order)
                            word_texts[wkey] = text
                        decoded_sass = _qrc_original_display_sass(row, text)
                    except Exception as e:
                        # without the stored word's text the row cannot be checked for an edit: keeping
                        # the word would drop one silently
                        raise ValueError(
                            f"{path}: instruction {i}: cannot decode the stored word to check "
                            f"the row for an edit ({type(e).__name__}: {e}); retry, or re-export"
                        ) from e
                if decoded_sass and not _common.same_sass(sass, decoded_sass):
                    legacy = _tools._legacy_order_text(sd, schema, vk, word, sass)
                    if legacy is not None:
                        raise _tools._legacy_order_refusal(f"{path}: instruction {i}", sass, legacy)
                    if not _text._human_sass_uses_symbolic_target(sass):
                        word = _asm._assemble_sass_word_quiet(sass, control=_asm._control_from_word(word))
            else:
                if _text._human_sass_uses_symbolic_target(sass):
                    raise ValueError(
                        f"{path}: instruction {i}: symbolic branch/RET target needs an existing encoded row"
                    )
                word = _asm._assemble_sass_word_quiet(sass, control=_asm._control_from_c(row, path, i))
            label_target = _branch_label_target(sass, labels)
            ret_label_target = _ret_rel_label_target(sass, labels)
            if label_target is not None or ret_label_target is not None:
                pending_labels.append(
                    (len(words), sass, pc, label_target, ret_label_target,
                     _pcrel_text_describes_word(sass, decoded_sass)))
            words.append(word)
            origins.append(_normalize_jsonl_old_pc(row.get("old_pc", _JSONL_MISSING), path, i + 1))
            attrs.append(_normalize_jsonl_attrs(row.get("attrs", ""), path, i + 1))
        _resolve_label_targets(words, pending_labels)
        desc_ctx.check(words)
    if cache_key is not None:
        _session.memo_put(_S().text_programs, cache_key,
                          (tuple(words), tuple(origins), tuple(attrs), dict(source_meta)))
    return words, origins, attrs, source_meta


def _sass_display_from_roundtrip_line(line: str) -> str:
    return line.split(";;", 1)[0].strip()


def _human_origin_token(origin: str) -> str:
    if origin == "new":
        return "NEW"
    try:
        return f"0x{int(origin, 0):x}"
    except ValueError:
        return origin


def _human_source_label(path: Path) -> str:
    if path.parent.name.startswith("cubin"):
        return f"{path.parent.name}/{path.name}"
    return path.name


# imported last: import cycles are harmless
from kerneltools.sassedit import common as _common  # noqa: E402
from kerneltools.sassedit import tools as _tools  # noqa: E402
from kerneltools.sassedit import files as _files  # noqa: E402
from kerneltools.sassedit import text as _text  # noqa: E402
from kerneltools.sassedit import changes as _changes  # noqa: E402
from kerneltools.sassedit import workspace as _workspace  # noqa: E402
from kerneltools.sassedit import edits as _edits  # noqa: E402
from kerneltools.sassedit import asm as _asm  # noqa: E402
from kerneltools.sassedit import cubin as _cubin  # noqa: E402
from kerneltools.sassedit import hidden_desc as _hidden_desc  # noqa: E402
