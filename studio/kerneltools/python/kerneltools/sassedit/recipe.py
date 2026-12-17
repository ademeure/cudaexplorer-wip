"""Recipe operations: selection, controls, and applying one operation."""
from __future__ import annotations

from pathlib import Path


def _recipe_kernel_key(op: dict[str, object], idx: int) -> tuple[str, str]:
    if "target" in op:
        value = op["target"]
        if not isinstance(value, str) or ":" not in value:
            raise ValueError(f"recipe operation {idx}: target must be CUBIN_DIR:KERNEL")
        cubin_dir, kernel = value.split(":", 1)
    elif "kernel" in op and isinstance(op.get("kernel"), str) and ":" in str(op["kernel"]):
        cubin_dir, kernel = str(op["kernel"]).split(":", 1)
    else:
        cubin_dir = op.get("cubin_dir")
        kernel = op.get("kernel")
        if not isinstance(cubin_dir, str) or not isinstance(kernel, str):
            raise ValueError(
                f"recipe operation {idx}: specify target=CUBIN_DIR:KERNEL "
                "or cubin_dir plus kernel"
            )
    if not cubin_dir or not kernel:
        raise ValueError(f"recipe operation {idx}: target must name a non-empty cubin directory and kernel")
    return cubin_dir, kernel


def _recipe_bool(value: object, field: str, *, default: bool = False) -> bool:
    if value is None:
        return default
    if not isinstance(value, bool):
        raise ValueError(f"recipe {field} must be true or false")
    return value


def _recipe_int(value: object, field: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"recipe {field} must be an integer, not boolean")
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            return int(value, 0)
        except ValueError as exc:
            raise ValueError(f"recipe {field} must be an integer literal, got {value!r}") from exc
    raise ValueError(f"recipe {field} must be an integer literal, got {value!r}")


def _recipe_origin_text(value: object, field: str) -> str:
    if isinstance(value, int) and not isinstance(value, bool):
        return f"0x{value:x}"
    if isinstance(value, str) and value:
        return value
    raise ValueError(f"recipe {field} must be a non-empty origin string or integer")


def _recipe_labels(path: Path) -> dict[str, int]:
    _templates, labels, _lines, _source_meta = _jsonl._read_qrc_text(path)
    return labels


def _recipe_select_index(
    op: dict[str, object], op_index: int, words: list[int], origins: list[str], decoded: list[str],
    labels: dict[str, int], *, allow_end: bool, prefix: str = "",
) -> int:
    selectors: list[tuple[str, object]] = []
    for name in ("index", "offset", "origin", "label", "match", "mnemonic"):
        key = f"{prefix}{name}"
        if key in op:
            selectors.append((name, op[key]))
    end_key = f"{prefix}end"
    if op.get(end_key) is True:
        selectors.append(("end", True))
    if len(selectors) != 1:
        label = f"{prefix[:-1]} " if prefix else ""
        raise ValueError(
            f"recipe operation {op_index}: select exactly one {label}site "
            f"with {prefix}index, {prefix}offset, {prefix}origin, {prefix}label, "
            f"{prefix}match, {prefix}mnemonic"
            + (f", or {prefix}end" if allow_end else "")
        )
    kind, value = selectors[0]
    occurrence_key = f"{prefix}occurrence"
    if occurrence_key in op and kind not in {"match", "mnemonic"}:
        raise ValueError(
            f"recipe operation {op_index}: {occurrence_key} is only valid with "
            f"{prefix}match or {prefix}mnemonic"
        )
    if kind == "end":
        if not allow_end:
            raise ValueError(f"recipe operation {op_index}: {prefix}end is not valid for this operation")
        return len(words)
    if kind == "index":
        idx = _recipe_int(value, f"operation {op_index} {prefix}index")
    elif kind == "offset":
        offset = _recipe_int(value, f"operation {op_index} {prefix}offset")
        if offset % 16:
            raise ValueError(f"recipe operation {op_index}: {prefix}offset 0x{offset:x} is not 16-byte aligned")
        idx = offset // 16
    elif kind == "origin":
        wanted = _recipe_origin_text(value, f"operation {op_index} {prefix}origin")
        matches = [i for i, origin in enumerate(origins) if origin == wanted]
        if len(matches) != 1:
            raise ValueError(f"recipe operation {op_index}: {prefix}origin {wanted!r} matched {len(matches)} instruction(s)")
        idx = matches[0]
    elif kind == "label":
        if not isinstance(value, str) or not value:
            raise ValueError(f"recipe operation {op_index}: {prefix}label must be a non-empty string")
        if value not in labels:
            raise ValueError(f"recipe operation {op_index}: unknown {prefix}label {value!r}")
        idx = labels[value] // 16
    elif kind == "match":
        if not isinstance(value, str) or not value:
            raise ValueError(f"recipe operation {op_index}: {prefix}match must be a non-empty string")
        matches = [i for i, sass in enumerate(decoded) if value in sass]
        idx = _recipe_select_match_occurrence(op, op_index, matches, f"{prefix}match", value, prefix=prefix)
    else:
        if not isinstance(value, str) or not value:
            raise ValueError(f"recipe operation {op_index}: {prefix}mnemonic must be a non-empty string")
        matches = [i for i, sass in enumerate(decoded) if _workspace._sass_mnemonic(sass) == value]
        idx = _recipe_select_match_occurrence(op, op_index, matches, f"{prefix}mnemonic", value, prefix=prefix)
    upper = len(words) if allow_end else len(words) - 1
    if not (0 <= idx <= upper):
        raise ValueError(
            f"recipe operation {op_index}: selected {prefix}index {idx} outside "
            f"program length {len(words)}"
        )
    return idx


def _recipe_select_match_occurrence(
    op: dict[str, object], op_index: int, matches: list[int], selector: str, value: str, *,
    prefix: str,
) -> int:
    occurrence_key = f"{prefix}occurrence"
    if occurrence_key not in op:
        if len(matches) != 1:
            pcs = ", ".join(_workspace._pc_hex(i * 16) for i in matches[:8])
            if len(matches) > 8:
                pcs += ", ..."
            raise ValueError(
                f"recipe operation {op_index}: {selector} {value!r} matched {len(matches)} "
                f"instruction(s); specify {occurrence_key} to disambiguate"
                + (f" (matches at {pcs})" if pcs else "")
            )
        return matches[0]
    occurrence = _recipe_int(op[occurrence_key], f"operation {op_index} {occurrence_key}")
    if occurrence < 0:
        raise ValueError(f"recipe operation {op_index}: {occurrence_key} must be non-negative")
    if occurrence >= len(matches):
        raise ValueError(
            f"recipe operation {op_index}: {selector} {value!r} occurrence {occurrence} "
            f"outside {len(matches)} match(es)"
        )
    return matches[occurrence]


def _recipe_expect_list(value: object, field: str) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return list(value)
    raise ValueError(f"recipe {field} must be a string or list of strings")


def _recipe_check_expectations(decoded: list[str], idx: int, expects: list[str], op_index: int, field: str) -> None:
    if not expects:
        return
    if not (0 <= idx < len(decoded)):
        raise ValueError(f"recipe operation {op_index}: {field} cannot be checked at end of program")
    missing = [needle for needle in expects if needle not in decoded[idx]]
    if missing:
        raise ValueError(
            f"recipe operation {op_index}: expected instruction {idx} to contain "
            f"{missing[0]!r}, got {decoded[idx]!r}"
        )


def _recipe_sass_items(value: object, op_index: int) -> list[str]:
    if isinstance(value, str):
        items = [line.strip() for line in value.splitlines() if line.strip()]
    elif isinstance(value, list) and all(isinstance(item, str) for item in value):
        items = [str(item).strip() for item in value if str(item).strip()]
    else:
        raise ValueError(f"recipe operation {op_index}: sass/instructions must be a string or list of strings")
    if not items:
        raise ValueError(f"recipe operation {op_index}: no SASS instructions supplied")
    return items


def _recipe_string_list(value: object, field: str, count: int, *, default: str) -> list[str]:
    if value is None:
        return [default for _ in range(count)]
    if isinstance(value, str):
        return [value for _ in range(count)]
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        if len(value) != count:
            raise ValueError(f"recipe {field} expected {count} item(s), got {len(value)}")
        return list(value)
    raise ValueError(f"recipe {field} must be a string or list of strings")


def _recipe_control(op: dict[str, object], op_index: int) -> dict[str, int] | None:
    control: dict[str, int] = {}
    nested = op.get("control")
    if nested is not None:
        if not isinstance(nested, dict):
            raise ValueError(f"recipe operation {op_index}: control must be an object")
        for key, value in nested.items():
            if key not in {"stall", "yield", "yield_flag", "wrbar", "wr_barrier", "rdbar", "rd_barrier", "wait", "wait_mask"}:
                raise ValueError(f"recipe operation {op_index}: unknown control field {key!r}")
            normalized = {
                "yield_flag": "yield", "wrbar": "wr_barrier", "rdbar": "rd_barrier",
                "wait": "wait_mask",
            }.get(str(key), str(key))
            control[normalized] = _recipe_int(value, f"operation {op_index} control.{key}")
    for key, normalized in (
        ("stall", "stall"), ("yield_flag", "yield"), ("yield", "yield"), ("wrbar", "wr_barrier"),
        ("wr_barrier", "wr_barrier"), ("rdbar", "rd_barrier"), ("rd_barrier", "rd_barrier"),
        ("wait", "wait_mask"), ("wait_mask", "wait_mask"),
    ):
        if key in op:
            control[normalized] = _recipe_int(op[key], f"operation {op_index} {key}")
    if control:
        try:
            _asm._validate_control(control)
        except ValueError as exc:
            raise ValueError(f"recipe operation {op_index}: {exc}") from exc
    return control or None


def _recipe_row_controls(op: dict[str, object], op_index: int, count: int,
                         control: dict[str, int] | None) -> list[dict[str, int] | None] | None:
    """``controls``: one control per inserted row, ``null`` for a SCHED row, else pinned fields, so one
    op can carry a run whose branch target sits in the same op. Exclusive with the op-level ``control``."""
    raw = op.get("controls")
    if raw is None:
        return None
    if control is not None:
        raise ValueError(
            f"recipe operation {op_index}: controls (one per row) and control (one for "
            f"the op) are exclusive")
    if not isinstance(raw, list) or len(raw) != count:
        raise ValueError(
            f"recipe operation {op_index}: controls must list one entry per inserted "
            f"instruction ({count}): null for a SCHED row, an object for a pinned row")
    out: list[dict[str, int] | None] = []
    for k, item in enumerate(raw):
        if item is None:
            out.append(None)
            continue
        if not isinstance(item, dict):
            raise ValueError(f"recipe operation {op_index}: controls[{k}] must be null or an object")
        ctrl = _recipe_control({"control": item}, op_index)
        if ctrl is None:
            raise ValueError(
                f"recipe operation {op_index}: controls[{k}] is empty; use null for a SCHED row")
        out.append(ctrl)
    return out


def _recipe_ptxas_desc(op: dict[str, object], op_index: int, count: int) -> list[bool] | None:
    """``ptxas_desc``: one boolean per inserted row; a true row names one ``desc[URk]`` on a
    hidden-descriptor arch (sm_80/86/87/89) and ships ptxas's word for it, bit 101 cleared, which
    nvdisasm prints without ``desc[URk]`` (studio/kernelbox/docs/SASS_EDITING.md). None when the op has none."""
    raw = op.get("ptxas_desc")
    if raw is None:
        return None
    if (not isinstance(raw, list) or len(raw) != count
            or not all(isinstance(item, bool) for item in raw)):
        raise ValueError(
            f"recipe operation {op_index}: ptxas_desc must list one boolean per inserted "
            f"instruction ({count}): true for a row whose desc[URk] is ptxas's hidden "
            f"descriptor")
    return list(raw)


def _recipe_ptxas_words(sass_items: list[str], words: list[int], flags: list[bool] | None,
                        op_index: int, arch: str | None) -> list[int]:
    """``words`` with every ``ptxas_desc`` row's word made ptxas's, checked in one batch before the
    program changes: nvdisasm itself, not the schema decoder, must print it as the row's text without
    its ``desc[URk]``."""
    if not flags or not any(flags):
        return words
    out = list(words)
    rows = [k for k, flag in enumerate(flags) if flag]
    for k in rows:
        out[k] = _hidden_desc.ptxas_word(sass_items[k], words[k], arch,
                                         label=f"recipe operation {op_index} row {k}")
    got = _hidden_desc.nvdisasm_texts([out[k] for k in rows], arch)
    if len(got) != len(rows):
        raise ValueError(
            f"ptxas_desc_decode_disagrees: recipe operation {op_index}: nvdisasm "
            f"returned {len(got)} texts for {len(rows)} words")
    for k, text in zip(rows, got):
        want = _hidden_desc.plain(sass_items[k])
        if text is None or _edits._norm_sass(text) != _edits._norm_sass(want):
            raise ValueError(
                f"ptxas_desc_decode_disagrees: recipe operation {op_index} row {k}: "
                f"nvdisasm reads ptxas's word {out[k]:032x} for {sass_items[k]!r} as "
                f"{(text or '<illegal>').strip()!r}, not {want!r}; refusing rather than "
                f"ship a word whose text is not the row's")
    return out


def _recipe_entry_branches(value: object, op_index: int) -> list[str]:
    """A replace_region's ``entry_branches``: the origins of outside BRAs to its first row that may stay
    (edits._check_region_edges); absent means none."""
    if value is None:
        return []
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return list(value)
    raise ValueError(f"recipe operation {op_index}: entry_branches must be a list of row origins such as '0x1a0'")


def _recipe_set_op(value: object, op_index: int) -> list[tuple[int, str]]:
    if value is None:
        return []
    if isinstance(value, dict):
        value = [f"{key}={val}" for key, val in value.items()]
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"recipe operation {op_index}: set_op must be an object or list of strings")
    operands = []
    for item in value:
        try:
            index, token = item.split("=" if "=" in item else ":", 1)
            operands.append((int(index, 0), token))
        except ValueError:
            raise ValueError(
                f"recipe operation {op_index} has an invalid set_op entry {item!r}. "
                'Use a numeric operand index and a value, for example ["0=R2"].'
            ) from None
    return operands


def _validate_recipe_operation_fields(op: dict[str, object], op_index: int) -> None:
    op_name = op.get("op")
    if not isinstance(op_name, str) or not op_name:
        raise ValueError(f"recipe operation {op_index}: op must be a non-empty string")
    op_kind = op_name.replace("-", "_")
    target_fields = {"target", "cubin_dir", "kernel", "description"}
    selectors = {"index", "offset", "origin", "label", "match", "mnemonic", "occurrence", "end"}
    control_fields = {
        "control", "stall", "yield", "yield_flag", "wrbar", "wr_barrier", "rdbar", "rd_barrier",
        "wait", "wait_mask",
    }
    if op_kind == "insert":
        allowed = target_fields | selectors | control_fields | {
            "op", "sass", "instructions", "position", "expect", "attrs", "controls", "ptxas_desc",
            "jump_tables", "jump_table_offset", "copy_origins", "return_proof_origins",
            "restores_return",
        }
    elif op_kind == "jump_table_run":
        # a run an input BRX reads (cudaparsers EDITING.md 4d): origin is the only selector, as
        # `offset` is the run's byte offset in the input .nv.constant2 (cuda-edit's jtcopy@1 line)
        allowed = target_fields | {"op", "origin", "offset", "expect"}
        missing = [name for name in ("origin", "offset") if name not in op]
        if missing:
            raise ValueError(
                f"recipe operation {op_index}: jump_table_run needs {' and '.join(missing)} "
                "(origin: the input BRX's origin; offset: the byte offset of the run it reads, "
                "from cuda-edit's jtcopy@1 line)")
    elif op_kind == "replace":
        allowed = target_fields | selectors | control_fields | {
            "op", "sass", "expect", "preserve_control", "clear_reuse", "schedule",
        }
    elif op_kind == "delete":
        allowed = target_fields | selectors | {"op", "expect", "reseam_waits", "origin_last", "sched_mode"}
    elif op_kind == "replace_region":
        allowed = target_fields | {
            "op", "origin_first", "origin_last", "expect_first", "expect_last", "rows",
            "seam_waits", "optimize_seam_waits", "entry_branches",
        }
        missing = [name for name in ("origin_first", "origin_last", "rows") if name not in op]
        if missing:
            raise ValueError(
                f"recipe operation {op_index}: replace_region needs {', '.join(missing)} "
                "(origin_first/origin_last select the region's first and last row by "
                "origin; rows is the list of replacement rows)"
            )
    elif op_kind == "graft_body":
        dst_selectors = {f"dst_{name}" for name in ("index", "offset", "origin", "label", "match", "mnemonic", "occurrence")}
        src_selectors = {f"src_{name}" for name in ("index", "offset", "origin", "label", "match", "mnemonic", "occurrence")}
        allowed = target_fields | dst_selectors | src_selectors | {
            "op", "expect_dst", "expect_src", "set_op",
        }
    else:
        raise ValueError(f"recipe operation {op_index}: unsupported op {op_name!r}")
    unknown = sorted(set(op) - allowed)
    if unknown:
        raise ValueError(f"recipe operation {op_index}: unknown field(s) {', '.join(unknown)}")


def _recipe_indirect_records(path: Path, origins: list[str]) -> list[dict[str, object]]:
    _templates, labels, lines, _source_meta = _jsonl._read_qrc_text(path)
    origin_by_pc = {pc: origins[idx] for idx, (pc, _line) in enumerate(lines)}
    records: list[dict[str, object]] = []
    for pc, line in lines:
        metadata = _workspace._parse_inline_meta(line)
        targets_text = metadata.get("indirect_targets")
        if not targets_text:
            continue
        branch_origin = origin_by_pc.get(pc)
        if branch_origin is None:
            continue
        target_origins: list[str] = []
        for label in [item for item in targets_text.split(",") if item]:
            if label not in labels:
                raise ValueError(f"{path}: unresolved indirect target label {label!r} at pc 0x{pc:x}")
            target_pc = labels[label]
            target_origin = origin_by_pc.get(target_pc)
            if target_origin is None:
                raise ValueError(f"{path}: indirect target label {label!r} does not point at an instruction")
            target_origins.append(target_origin)
        records.append(
            {
                "branch_pc": pc, "branch_origin": branch_origin, "target_origins": target_origins,
            }
        )
    return records


def _recipe_indirect_targets_after(
    records: list[dict[str, object]],
    origins: list[str],
) -> dict[int, list[int]]:
    if not records:
        return {}
    origin_to_pc: dict[str, int] = {}
    for idx, origin in enumerate(origins):
        if origin != "new":
            origin_to_pc[origin] = idx * 16
    out: dict[int, list[int]] = {}
    for record in records:
        branch_origin = str(record["branch_origin"])
        if branch_origin == "new" or branch_origin not in origin_to_pc:
            raise ValueError("recipe cannot preserve indirect targets for moved origin=new branch metadata")
        targets: list[int] = []
        target_origins = record.get("target_origins")
        assert isinstance(target_origins, list)
        for target_origin in target_origins:
            target_origin = str(target_origin)
            if target_origin == "new" or target_origin not in origin_to_pc:
                raise ValueError("recipe cannot preserve indirect targets for moved origin=new target metadata")
            targets.append(origin_to_pc[target_origin])
        out[origin_to_pc[branch_origin]] = targets
    return out


#: the row token that carries an insert op's ``return_proof_origins`` from the op to the retargeting, and no
#: further: plan.py lifts every one out right after the recipe's operations (_lift_return_proof_origins)
_RETURN_PROOF_PREFIX = "PROOFOF="


def _mark_return_proof_origins(op: dict[str, object], op_index: int, start: int, attrs: list[str],
                               count: int) -> int:
    """Lower an insert op's ``return_proof_origins`` (one entry per instruction: the input origin the row
    copies, or null for a row of the op's own) onto the ``count`` rows it just inserted at ``start``, as
    PROOFOF= tokens that follow the rows when later operations move them. Only the return-address proof reads
    the map (edits._copy_reconvergence): it is SASS Trace's dual copy map, which carries no COPYOF, so
    KernelBox's fill waiver does not read it. -> the number of rows marked."""
    origins = op.get("return_proof_origins")
    if origins is None:
        return 0
    where = f"recipe operation {op_index}"
    if not isinstance(origins, list) or len(origins) != count:
        raise ValueError(f"{where}: return_proof_origins must list one entry per inserted instruction "
                         f"({count}): the input origin it copies, or null")
    marked = 0
    for k, o in enumerate(origins):
        if o is None:
            continue
        pc = _recipe_int(o, f"operation {op_index} return_proof_origins[{k}]")
        if pc < 0 or pc % 16:
            raise ValueError(f"{where}: return_proof_origins[{k}] {o!r} is not a 16-byte aligned origin")
        token = f"{_RETURN_PROOF_PREFIX}0x{pc:x}"
        attrs[start + k] = f"{attrs[start + k]},{token}" if attrs[start + k] else token
        marked += 1
    return marked


def _refuse_return_proof_tokens(op: object, op_index: int) -> None:
    """Refuse a recipe operation of any kind that spells a PROOFOF= token anywhere in its own values (an
    insert's ``attrs``, a replace_region row's ``attrs``, or any other string), so that only
    _mark_return_proof_origins writes one. A dump's own rows refuse the token at parse, as any unknown attr
    (changes._validate_text_provenance)."""
    todo = [op]
    while todo:
        value = todo.pop()
        if isinstance(value, dict):
            todo.extend(value.keys())
            todo.extend(value.values())
        elif isinstance(value, (list, tuple)):
            todo.extend(value)
        elif isinstance(value, str) and _RETURN_PROOF_PREFIX in value:
            raise ValueError(f"recipe operation {op_index} spells {_RETURN_PROOF_PREFIX}, which only an insert "
                             "op's return_proof_origins writes")
        elif isinstance(value, str) and _RETURN_RESTORE_TOKEN in value:
            raise ValueError(f"recipe operation {op_index} spells {_RETURN_RESTORE_TOKEN}, which only an insert "
                             "op's restores_return writes")


def _lift_return_proof_origins(attrs: list[str], marked: int) -> dict[int, int]:
    """Take the PROOFOF= tokens that _mark_return_proof_origins wrote back out of ``attrs``, which are then
    as they would be without them, so no check, attr, map line or byte the edit writes sees them. -> ``{row:
    input origin it copies}``. Refuses a token no insert op's ``return_proof_origins`` wrote (``marked`` is
    how many they wrote), and a row with two."""
    out: dict[int, int] = {}
    for row, text in enumerate(attrs):
        if _RETURN_PROOF_PREFIX not in (text or ""):
            continue
        items = text.split(",")
        tokens = [item for item in items if item.startswith(_RETURN_PROOF_PREFIX)]
        if len(tokens) != 1:
            raise ValueError(f"row {row} carries {len(tokens)} {_RETURN_PROOF_PREFIX} tokens: only one insert "
                             "op's return_proof_origins entry may mark a row")
        out[row] = _recipe_int(tokens[0][len(_RETURN_PROOF_PREFIX):], f"row {row} {_RETURN_PROOF_PREFIX}")
        attrs[row] = ",".join(item for item in items if not item.startswith(_RETURN_PROOF_PREFIX))
    if len(out) != marked:
        raise ValueError(f"{len(out)} rows carry {_RETURN_PROOF_PREFIX}, but the recipe's insert ops marked "
                         f"{marked}: only an insert op's return_proof_origins may set it")
    return out


#: the row token that carries an insert op's ``restores_return`` from the op to the retargeting and no further,
#: as PROOFOF= carries return_proof_origins (_lift_return_restore)
_RETURN_RESTORE_TOKEN = "RETBACK"


def _mark_return_restore(op: dict[str, object], op_index: int, start: int, attrs: list[str], count: int) -> int:
    """Lower an insert op's ``restores_return: true`` onto the ``count`` rows it just inserted at ``start``, as
    RETBACK tokens that follow the rows when later operations move them. The op says that its rows write a
    CALL's return address back into the registers that held it; only the return-address proof reads the
    mark, and it checks the rows itself (edits._written_back). -> the number of rows marked."""
    flag = op.get("restores_return")
    if flag is None or flag is False:
        return 0
    if flag is not True:
        raise ValueError(f"recipe operation {op_index}: restores_return must be true or false, not {flag!r}")
    for k in range(start, start + count):
        attrs[k] = f"{attrs[k]},{_RETURN_RESTORE_TOKEN}" if attrs[k] else _RETURN_RESTORE_TOKEN
    return count


def _lift_return_restore(attrs: list[str], marked: int) -> frozenset[int]:
    """Take the RETBACK tokens that _mark_return_restore wrote back out of ``attrs``, as
    _lift_return_proof_origins takes PROOFOF=. -> the rows that carried one. Refuses a count other than
    ``marked``, how many the recipe's insert ops wrote."""
    rows = set()
    for row, text in enumerate(attrs):
        items = (text or "").split(",")
        if _RETURN_RESTORE_TOKEN in items:
            rows.add(row)
            attrs[row] = ",".join(item for item in items if item != _RETURN_RESTORE_TOKEN)
    if len(rows) != marked or any(_RETURN_RESTORE_TOKEN in (text or "") for text in attrs):
        raise ValueError(f"{len(rows)} rows carry {_RETURN_RESTORE_TOKEN}, but the recipe's insert ops marked "
                         f"{marked}: only an insert op's restores_return may set it")
    return frozenset(rows)


def _apply_recipe_operation(
    op: dict[str, object], op_index: int, words: list[int], origins: list[str], attrs: list[str],
    labels: dict[str, int],
    *,
    arch: str | None = None,
    kernel_entry: bool = False,
) -> dict[str, object]:
    """Apply one recipe operation to the program lists in place; ``arch`` (``sm_89`` ...) is the
    kernel's, which an insert's ``ptxas_desc`` rows need."""
    op_name = op.get("op")
    if not isinstance(op_name, str) or not op_name:
        raise ValueError(f"recipe operation {op_index}: op must be a non-empty string")
    op_kind = op_name.replace("-", "_")
    _refuse_return_proof_tokens(op, op_index)
    decoded = _text._decode_words(words)

    if op_kind == "insert":
        sass_value = op.get("instructions", op.get("sass"))
        sass_items = _recipe_sass_items(sass_value, op_index)
        selected_idx = _recipe_select_index(op, op_index, words, origins, decoded, labels, allow_end=True, prefix="")
        position = op.get("position", "before")
        if position not in {"before", "after"}:
            raise ValueError(f"recipe operation {op_index}: insert position must be 'before' or 'after'")
        if selected_idx != len(words):
            _recipe_check_expectations(
                decoded, selected_idx,
                _recipe_expect_list(op.get("expect"), f"operation {op_index} expect"), op_index,
                "expect",
            )
        elif op.get("expect") is not None:
            raise ValueError(f"recipe operation {op_index}: insert expect cannot be checked at end of program")
        idx = selected_idx
        if position == "after":
            if selected_idx == len(words):
                raise ValueError(f"recipe operation {op_index}: cannot insert after end of program")
            idx += 1
        control = _recipe_control(op, op_index)
        row_controls = _recipe_row_controls(op, op_index, len(sass_items), control)
        per_row = row_controls if row_controls is not None else [control] * len(sass_items)
        ptxas_desc = _recipe_ptxas_desc(op, op_index, len(sass_items))
        for k, flag in enumerate(ptxas_desc or ()):
            if flag:     # by name, before anything assembles
                _hidden_desc.check(sass_items[k], arch, label=f"recipe operation {op_index} row {k}")
        with _asm._batched_oracle_verify(join=True):
            new_words = [_asm._assemble_sass_word_quiet(sass, control=ctrl)
                         for sass, ctrl in zip(sass_items, per_row)]
        new_words = _recipe_ptxas_words(sass_items, new_words, ptxas_desc, op_index, arch)
        new_attrs = _recipe_string_list(op.get("attrs"), f"operation {op_index} attrs", len(sass_items), default="")
        for k, (item, ctrl) in enumerate(zip(new_attrs, per_row)):
            # as a replace_region row (edits_region._recipe_region_rows): the fill takes the marker off the rows
            # it fills, so on a pinned row it would stay in the baked listing. The pin may come from the control
            # or from the row's own attrs (PIN, a RAW= word)
            as_written = (_asm._control_opts_out_of_sched(ctrl) or _attrs._attrs_raw_word(item) is not None
                          or _attrs._attrs_have_pin(item))
            if as_written and _attrs._attrs_have_reuse_auto(item):
                raise ValueError(
                    f"recipe operation {op_index}: attrs[{k}] asks for {_common.QRC_REUSE_AUTO_ATTR} on a row that "
                    "ships as written (a pinned control, a PIN or a raw word); only a row the scheduler fills can "
                    "take reuse flags from the build")
        # no scheduling-critical control: the scheduler pass fills it (a lone yield does not opt out)
        new_attrs = [item if _asm._control_opts_out_of_sched(ctrl) else _attrs._attrs_with_sched_pending(item)
                     for item, ctrl in zip(new_attrs, per_row)]
        words[idx:idx] = new_words
        origins[idx:idx] = ["new"] * len(new_words)
        attrs[idx:idx] = new_attrs
        _edits._annotate_inserted_branch_targets(words, origins, attrs, idx, sass_items)
        # a copied BRX's own jump table: row markers the .map writer turns into jtcopy lines
        jump_tables = _jtcopy.mark_insert(op, op_index, idx, attrs,
                                          _text._decode_words(new_words))
        # SASS Trace's copy map, for the return-address proof alone: plan.py lifts it out before the
        # retargeting and pops this count from the report
        return_proof_rows = _mark_return_proof_origins(op, op_index, idx, attrs, len(sass_items))
        # the rows that write a CALL's return address back, for the return-address proof alone too
        return_restore_rows = _mark_return_restore(op, op_index, idx, attrs, len(sass_items))
        return {
            **({"return_proof_rows": return_proof_rows} if return_proof_rows else {}),
            **({"return_restore_rows": return_restore_rows} if return_restore_rows else {}),
            **({"jump_tables": jump_tables} if jump_tables else {}),
            "index": op_index, "op": "insert", "at_index": idx, "at_pc": idx * 16,
            "at_pc_hex": _workspace._pc_hex(idx * 16), "instruction_count": len(sass_items),
            "sass": sass_items, "attrs": new_attrs,
            "pinned_rows": [k for k, ctrl in enumerate(per_row) if _asm._control_opts_out_of_sched(ctrl)],
            **({"ptxas_desc_rows": [k for k, flag in enumerate(ptxas_desc) if flag]}
               if ptxas_desc and any(ptxas_desc) else {}),
        }

    if op_kind == "jump_table_run":
        # select by origin alone: the op's `offset` is the run's, not a row's
        idx = _recipe_select_index({"origin": op.get("origin")}, op_index, words, origins,
                                   decoded, labels, allow_end=False, prefix="")
        _recipe_check_expectations(decoded, idx, _recipe_expect_list(op.get("expect"), f"operation {op_index} expect"), op_index, "expect")
        return _jtcopy.mark_run(op, op_index, idx, origins, attrs, decoded)

    if op_kind == "replace":
        from kerneltools.sassedit.junction import rewrite_mark
        idx = _recipe_select_index(op, op_index, words, origins, decoded, labels, allow_end=False, prefix="")
        _recipe_check_expectations(decoded, idx, _recipe_expect_list(op.get("expect"), f"operation {op_index} expect"), op_index, "expect")
        control = _recipe_control(op, op_index)
        # clear_reuse: only the word's operand-reuse hints go (ktime's rows inside a reuse window);
        # a re-assembly would lose bits the text does not print
        clear_reuse = _recipe_bool(op.get("clear_reuse"), f"operation {op_index} clear_reuse",
                                   default=False)
        if clear_reuse and op.get("sass") is not None:
            raise ValueError(f"recipe operation {op_index}: clear_reuse keeps the row's own word, "
                             "so it takes no sass")
        # schedule: the row's control word (stall, yield, barriers, waits) goes to the scheduler of
        # record, which fills it as it fills an inserted row's; the instruction bits stay. ktime's
        # repair frees an unproven pair's own rows this way
        schedule = _recipe_bool(op.get("schedule"), f"operation {op_index} schedule", default=False)
        if schedule and (op.get("sass") is not None or control is not None
                         or op.get("preserve_control") is not None):
            raise ValueError(f"recipe operation {op_index}: schedule hands the row's control word "
                             "to the scheduler, so it takes no sass, control or preserve_control")
        if schedule and _attrs._attrs_have_pin(attrs[idx]):
            raise ValueError(f"recipe operation {op_index}: schedule cannot free row {idx} "
                             f"({origins[idx]}), whose control is pinned (PIN)")
        if op.get("sass") is None:
            # a control-only replace: the word keeps its instruction bits; omitted fields take the
            # assembler's default, as a text replace would
            if control is None and not clear_reuse and not schedule:
                raise ValueError(f"recipe operation {op_index}: replace needs sass or control")
            rewrite_mark(attrs, idx, control_set=control is not None)
            if schedule:
                attrs[idx] = _attrs._attrs_with_sched_pending(attrs[idx])
            if control is not None:
                preserve = _recipe_bool(op.get('preserve_control'),
                                        f'operation {op_index} preserve_control', default=False)
                base = (_asm._control_from_word(words[idx]) if preserve
                        else _text._ASM_DEFAULT_CONTROL)
                words[idx] = _text._word_with_control(words[idx], {**base, **control})
            if clear_reuse:
                words[idx] = _cubin.put_control(words[idx], {"reuse": 0})
            return {
                "index": op_index, "op": "replace", "at_index": idx, "at_pc": idx * 16,
                "at_pc_hex": _workspace._pc_hex(idx * 16), "origin": origins[idx],
                "sass": decoded[idx], "control_only": True,
                **({"scheduled": True} if schedule else {}),
            }
        sass_items = _recipe_sass_items(op.get("sass"), op_index)
        if len(sass_items) != 1:
            raise ValueError(f"recipe operation {op_index}: replace expects exactly one SASS instruction")
        preserve_control = _recipe_bool(op.get("preserve_control"), f"operation {op_index} preserve_control", default=True)
        # control the op sets or assembles fresh is not the fold's to settle
        rewrite_mark(attrs, idx, control_set=control is not None or not preserve_control)
        if control is None and preserve_control:
            control = _asm._control_from_word(words[idx])
        old_origin = origins[idx]
        if control is not None and _text._control_only_replace(sass_items[0], decoded[idx]):
            # the row's own instruction: splice control into its word, keeping bits and any anchor
            words[idx] = _text._word_with_control(words[idx], {**_text._ASM_DEFAULT_CONTROL, **control})
        else:
            words[idx] = _asm._assemble_sass_word_quiet(sass_items[0], control=control)
            _edits._reannotate_replaced_branch_target(words, origins, attrs, idx, sass_items[0])
        return {
            "index": op_index, "op": "replace", "at_index": idx, "at_pc": idx * 16,
            "at_pc_hex": _workspace._pc_hex(idx * 16), "origin": old_origin, "sass": sass_items[0],
        }

    if op_kind == "delete":
        idx = _recipe_select_index(op, op_index, words, origins, decoded, labels, allow_end=False, prefix="")
        _recipe_check_expectations(decoded, idx, _recipe_expect_list(op.get("expect"), f"operation {op_index} expect"), op_index, "expect")
        end = (_edits._recipe_region_index(op, op_index, origins, "origin_last")
               if "origin_last" in op else idx)
        if end < idx:
            raise ValueError(f"recipe operation {op_index}: delete run is reversed")
        reseam = _recipe_bool(op.get("reseam_waits"), f"operation {op_index} reseam_waits", default=False)
        removed, removed_origins = decoded[idx:end + 1], origins[idx:end + 1]
        folded = None
        if reseam:
            from kerneltools.sassedit.junction import (FoldRow, bakes_addresses, counted_indices, fold_run,
                                                       rederived_indices)
            from rsi_core.sass_text import never_transfers
            targets = {t for _r, text, t in _edits._region_branch_targets(decoded, origins, attrs)
                       if t is not None and not never_transfers(text)} | set(labels.values())
            rows = [FoldRow(w, t, i, a, o, person=o == "new", target=i in targets)
                    for i, (w, t, a, o) in enumerate(zip(words, decoded, attrs, origins))]
            survivors = rows[:idx] + rows[end + 1:]
            setters = 0
            for row in survivors:
                setters |= row.sets
            folded = fold_run(rows[idx - 1] if idx else None, rows[idx:end + 1],
                              rows[end + 1] if end + 1 < len(rows) else None,
                              before=rows[:idx], following=rows[end + 1:],
                              kernel_entry=kernel_entry,
                              surviving_setters=setters, counted=counted_indices(decoded),
                              carry=bakes_addresses(decoded),
                              # a wait on an index the fill renumbers would wait for whatever lands there
                              carry_mask=0x3F & ~rederived_indices(survivors, kernel_entry=kernel_entry),
                              nop_word=lambda: _asm._assemble_sass_word_quiet("NOP", control=None))
            if folded.keep:
                raise ValueError(f"recipe operation {op_index}: fold_run kept the run: {folded.keep}")
            for i, row in folded.updates.items():
                words[i], attrs[i] = row.word, row.attrs
        carriers = folded.carriers if folded is not None else []
        words[idx:end + 1] = [r.word for r in carriers]
        origins[idx:end + 1] = [r.origin for r in carriers]
        attrs[idx:end + 1] = [r.attrs for r in carriers]
        for text in removed:
            _defuse._defuse_check_deleted_words(words, origins, text,
                                              label=f"recipe operation {op_index} (delete)")
        return {"index": op_index, "op": "delete", "at_index": idx, "at_pc": idx * 16,
                "at_pc_hex": _workspace._pc_hex(idx * 16), "origin": removed_origins[0],
                "origins": removed_origins, "removed_sass": removed[0] if len(removed) == 1 else removed,
                # the predecessor's settled stall is apply-project's (facts "junctions"); carriers hold a stall
                # past 15 where the fill cannot pad (junction.bakes_addresses)
                "carriers": len(carriers),
                **({"reseamed_wait_mask": folded.wait_mask,
                    "sched_mode": str(op.get("sched_mode") or _sched.DEFAULT_SCHED_MODE),
                    "old_stall_sum": folded.old_sum, "predecessor_origin": rows[idx - 1].origin,
                    "predecessor_sass": rows[idx - 1].text} if folded is not None else {})}

    if op_kind == "replace_region":
        start = _edits._recipe_region_index(op, op_index, origins, "origin_first")
        end = _edits._recipe_region_index(op, op_index, origins, "origin_last")
        if end < start:
            raise ValueError(
                f"recipe operation {op_index}: origin_last {op['origin_last']!r} (row {end}) "
                f"comes before origin_first {op['origin_first']!r} (row {start}); "
                "give the region's first row as origin_first and its last row as origin_last"
            )
        rows = _edits._recipe_region_rows(op.get("rows"), op_index)
        report = _edits._replace_region_rows(
            words,
            origins,
            attrs,
            start=start,
            end=end,
            rows=rows,
            expect_first=op.get("expect_first"),
            expect_last=op.get("expect_last"),
            seam_waits=_recipe_bool(op.get("seam_waits"),
                                    f"operation {op_index} seam_waits",
                                    default=True),
            label=f"recipe operation {op_index} (replace_region)", kernel_entry=kernel_entry,
            entry_branches=_recipe_entry_branches(op.get("entry_branches"), op_index),
        )
        if _recipe_bool(op.get("optimize_seam_waits"),
                        f"operation {op_index} optimize_seam_waits", default=False) and rows \
                and not report.get("seam_external") and not report["entry_reconvergence"] \
                and not report.get("entry_branches"):
            # only inherited bits are eligible; the author's bits stay pins
            k0 = int(report.get("seam_row", 0))  # the carrier (edits._replace_region_rows)
            explicit = int((rows[k0].get("control") or {}).get("wait_mask", 0))
            added = int(report["wait_union"]) & ~explicit
            raw_rows = any(row.get("word") is not None for row in rows)
            if raw_rows:
                # a raw word is never changed (INLINE_SASS_RAW.md §6)
                added = 0
            if not raw_rows:
                attrs[start + k0] = ",".join(_attrs._attr_items(attrs[start + k0])
                                             + [f"AUTOSEAM={op_index}:{added}:{words[start + k0]:032x}"])
                last = start + len(rows) - 1
                attrs[last] = ",".join(_attrs._attr_items(attrs[last]) + [f"AUTOSEAM_END={op_index}"])
        return {
            "index": op_index, "op": "replace_region",
            "origin_first": _recipe_origin_text(op["origin_first"], f"operation {op_index} origin_first"),
            "origin_last": _recipe_origin_text(op["origin_last"], f"operation {op_index} origin_last"),
            **report,
        }

    if op_kind == "graft_body":
        dst_idx = _recipe_select_index(op, op_index, words, origins, decoded, labels, allow_end=False, prefix="dst_")
        src_idx = _recipe_select_index(op, op_index, words, origins, decoded, labels, allow_end=False, prefix="src_")
        _recipe_check_expectations(
            decoded, dst_idx,
            _recipe_expect_list(op.get("expect_dst"), f"operation {op_index} expect_dst"), op_index,
            "expect_dst",
        )
        _recipe_check_expectations(
            decoded, src_idx,
            _recipe_expect_list(op.get("expect_src"), f"operation {op_index} expect_src"), op_index,
            "expect_src",
        )
        _root, schema, rt, _sd, synthlib, _sa = _tools._load_nv(require_freeform=False)
        route = _tools._router_for_schema(schema, synthlib)
        variants = schema["variants"]
        new_word = (words[src_idx] & ~_common.CONTROL_MASK) | (words[dst_idx] & _common.CONTROL_MASK)
        vk = route(new_word, body_only=True)  # the operand layout; the encode step judges the control word
        variant = variants.get(vk)
        if variant is None:
            raise ValueError(f"recipe operation {op_index}: grafted instruction did not route to a schema variant")
        simple_ops = rt._simple_ops(variant)
        for operand_index, token in _recipe_set_op(op.get("set_op"), op_index):
            if not (0 <= operand_index < len(simple_ops)):
                raise ValueError(
                    f"recipe operation {op_index}: simple operand index {operand_index} "
                    f"outside 0..{len(simple_ops) - 1}"
                )
            kind, start, length, signed = simple_ops[operand_index]
            value = rt._op_parse(kind, token, length, signed)
            mask = ((1 << length) - 1) << start
            new_word = (new_word & ~mask) | ((value & ((1 << length) - 1)) << start)
        words[dst_idx] = new_word
        # the destination keeps its control, so a fold's mark there keeps its settle and pads
        from kerneltools.sassedit.junction import rewrite_mark
        rewrite_mark(attrs, dst_idx, control_set=False)
        return {
            "index": op_index, "op": "graft_body", "dst_index": dst_idx, "dst_pc": dst_idx * 16,
            "dst_pc_hex": _workspace._pc_hex(dst_idx * 16), "src_index": src_idx,
            "src_pc": src_idx * 16, "src_pc_hex": _workspace._pc_hex(src_idx * 16),
        }

    raise ValueError(f"recipe operation {op_index}: unsupported op {op_name!r}")


# call-time imports at the bottom break the cycles
from kerneltools.sassedit import common as _common  # noqa: E402
from kerneltools.sassedit import tools as _tools  # noqa: E402
from kerneltools.sassedit import jsonl as _jsonl  # noqa: E402
from kerneltools.sassedit import text as _text  # noqa: E402
from kerneltools.sassedit import attrs as _attrs  # noqa: E402
from kerneltools.sassedit import workspace as _workspace  # noqa: E402
from kerneltools.sassedit import defuse as _defuse  # noqa: E402
from kerneltools.sassedit import edits as _edits  # noqa: E402
from kerneltools.sassedit import asm as _asm  # noqa: E402
from kerneltools.sassedit import cubin as _cubin  # noqa: E402
from kerneltools.sassedit import jtcopy as _jtcopy  # noqa: E402
from kerneltools.sassedit import hidden_desc as _hidden_desc  # noqa: E402

from kerneltools.sassedit import sched as _sched  # noqa: E402
