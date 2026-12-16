"""Control words and oracle-verified assembly."""
from __future__ import annotations

import argparse
import contextlib
from pathlib import Path
from kerneltools.sassedit import session as _session

from kerneltools.sassedit import cubin as _cubin

_S = _session.current


# each control field's largest value: out-of-range input fails closed instead of spilling into the next
# field
_CONTROL_LIMITS = {field: _cubin.control_limit(field) for field in _cubin.CTRL_NAMES if field != "reuse"}


def _validate_control(control: dict) -> None:
    """Range-check control edits; ValueError, which callers adapt (CLI -> SystemExit)."""
    for key, value in control.items():
        limit = _CONTROL_LIMITS.get(key)
        if limit is None:
            raise ValueError(f"unknown control field {key!r}")
        if not (0 <= value <= limit):
            raise ValueError(f"control field {key}={value} outside 0..{limit}")


# fields whose presence opts a new row out of scheduling; a lone --yield-flag is a hint, not a schedule
_SCHED_OPT_OUT_FIELDS = ("stall", "wait_mask", "wr_barrier", "rd_barrier")


def _control_opts_out_of_sched(control: dict | None) -> bool:
    return control is not None and any(key in control for key in _SCHED_OPT_OUT_FIELDS)


def _control_from_args(args: argparse.Namespace) -> dict | None:
    keys = {
        "stall": args.stall, "yield": args.yield_flag, "wr_barrier": args.wrbar,
        "rd_barrier": args.rdbar, "wait_mask": args.wait,
    }
    control = {k: v for k, v in keys.items() if v is not None}
    if not control:
        return None
    try:
        _validate_control(control)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    return control


def _control_from_word(ic: int) -> dict:
    """The assembler's control fields of a full word (reuse is not one)."""
    control = _cubin.decode_control_word(ic)
    del control["reuse"]
    return control


def _control_from_c(row: dict, path, idx: int) -> dict | None:
    """Control fields from a row's ``"c": [stall, yield, wrb, rdb, wait_mask]`` when it has no variant
    key: text-assembled rows once ignored "c" and shipped placeholder control that hung on silicon."""
    c = row.get("c")
    if c is None:
        return None
    if not (isinstance(c, (list, tuple)) and len(c) == 5 and all(isinstance(x, int) for x in c)):
        raise ValueError(
            f"{path}: instruction {idx}: bad compact control {c!r} "
            "(want [stall, yield, wrb, rdb, wait_mask])"
        )
    return {"stall": c[0], "yield": c[1], "wr_barrier": c[2], "rd_barrier": c[3], "wait_mask": c[4]}


def _set_control_bits(word: int, *, stall: int | None = None, yield_: int | None = None,
                      wait_mask: int | None = None) -> int:
    """Rewrite control fields of a word (range-checked, never masked)."""
    return _cubin.put_control(word, {"stall": stall, "yield": yield_, "wait_mask": wait_mask})


def _absorb_deleted_waits(words: list[int], idx: int, wait_mask: int) -> str:
    """Fold a deleted row's waits into its successor, ``idx`` after removal, so no wait is lost -> a note,
    '' when nothing moved. Its stall goes to the row before by the junction rule
    (junction.fold_into_predecessor)."""
    if not wait_mask:
        return ""
    if idx >= len(words):
        raise ValueError(
            "deleting the LAST row while it carries a wait mask: there is no "
            "successor to inherit the wait, and moving it backward would reorder "
            "it before its producer. Delete the wait's producer chain first. (Keeping "
            "every surviving control word as it is, a command-line delete option, is "
            "safe only once you have checked how the kernel ends yourself.)")
    cur = _control_from_word(words[idx])["wait_mask"]
    if cur | wait_mask == cur:
        return ""
    words[idx] = _set_control_bits(words[idx], wait_mask=cur | wait_mask)
    return f"wait_mask |= {wait_mask:#04x} -> successor"


# Oracle-verified assembly (S1). A wrong schema field assembles to bytes nvdisasm reads differently
# (`[R0.64+UR0]` -> `[R0.U32+UR0]`), 0.3-2.4% of legal texts.
# Author-facing edits assemble with ``oracle_verify=True``;
# SASS_ASSEMBLE_ORACLE_VERIFY=0 is the one escape hatch.

# _sass_edit owns the hatch's one spelling; on unless SASS_ASSEMBLE_ORACLE_VERIFY=0, as in sass_assemble
_oracle_verify_enabled = _cubin._oracle_verify_default


@contextlib.contextmanager
def _batched_oracle_verify(join: bool = False):
    """Batch a whole-kernel loop's nvdisasm cross-checks into one probe at block exit (~115 ms fixed),
    still raising OracleMismatchError before the words are used. Per-row on an older checkout."""
    if not _oracle_verify_enabled():
        yield
        return
    try:
        _root, _schema, _rt, _sd, _synthlib, sa = _tools._load_nv(require_freeform=True)
        defer = sa.deferred_oracle_verify
    except Exception:
        yield  # no assembler here, or an older checkout
        return
    # ``join``: words kept in memory until the enclosing block ends are verified there (the recipe loop
    # paid 43 probes for k_loop). A block that caches or writes its words verifies at its own exit.
    active = getattr(defer, "active", None)
    if join and active is not None and active():
        yield
        return
    with defer():
        yield


def _kernel_free(asm, text: str, result: dict) -> bool:
    """Whether ``result``'s word is the same whatever kernel it lands in (an atomic's descriptor pair is
    not, even where it happens to equal the engine's)."""
    return not _cubin.kernel_pair_word_needed(asm, text, result)


def _assemble_sass_word(sass: str, args: argparse.Namespace, control: dict | None = None) -> int:
    _root, schema, _rt, _sd, _synthlib, sa = _tools._load_nv(require_freeform=True)
    asm = _tools._assembler_for_schema(schema, sa)
    try:
        result = _cubin.assemble_verified(
            asm, sass.strip().rstrip(";"),
            control=control or _control_from_args(args),
            oracle_verify=_oracle_verify_enabled())
    except sa.AssembleError as exc:
        raise SystemExit(_assemble_refusal_text(exc, sa)) from exc
    except ValueError as exc:
        if getattr(exc, "kind", None) != "hidden_desc_pair":
            raise
        raise SystemExit(str(exc)) from exc     # the seam's refusal, in words, not a traceback
    _session.emit(f"{result['ic']:032x}  {result['vk']}  {result['sass']}")
    return int(result["ic"])


def _assemble_refusal_text(exc, sa) -> str:
    """An AssembleError as insert-sass / replace-sass print it: the message first and bare (it joins the
    step's line 1), then at most 8 candidate reasons it does not already hold."""
    # OracleMismatchError carries its full detail
    if isinstance(exc, getattr(sa, "OracleMismatchError", ())):
        reasons = []
    elif hasattr(exc, "shown_reasons"):
        reasons = exc.shown_reasons
    else:  # an older sass-isa checkout: the same filter
        msg = str(exc)
        reasons = [r for r in (getattr(exc, "reasons", None) or [])
                   if not (isinstance(r, str) and r and r in msg)]
    detail = "".join(f"\n  {reason}" for reason in reasons[:8])
    return f"{exc}{detail}"


# Session.assembled_words: (schema, text, control, verified) -> word
_ASM_WORD_MEMO_MAX = 50_000


def _control_memo_key(control: dict | None):
    """The memo's control key; a control the assembler would refuse (a bool equals an int in a tuple)
    never matches."""
    if control is None:
        return None
    if any(type(v) is not int for v in control.values()):
        return object()  # unique: never stored, never hit
    return tuple(sorted(control.items()))


def _prefetch_recipe_words(ops, *, _normalized_regions=False):
    """Assemble every insert/replace text of a recipe in one verified batch (~2 ms a word against ~8 ms
    alone) into ``Session.assembled_words``. A text the batch refuses is left out, so its own call
    reports the refusal. -> the resolved (schema, verification) context. Advisory."""
    try:
        _root, schema, _rt, _sd, _synthlib, sa = _tools._load_nv(require_freeform=True)
        asm = _tools._assembler_for_schema(schema, sa)
        batch = getattr(asm, "assemble_batch", None)
        if batch is None:
            return
        verify = _oracle_verify_enabled()
        schema_id = str(_tools._active_schema(_root))
        memo = _S().assembled_words
        pending: dict[tuple, tuple[str, dict | None]] = {}
        for op_index, op in ops:
            kind = str(op.get("op") or "").replace("-", "_")
            if kind == "replace_region":
                try:
                    rows = (op["rows"] if _normalized_regions else
                            _edits._recipe_region_rows(op.get("rows"), op_index))
                    pairs = [(r["sass"], r.get("control")) for r in rows]
                except Exception:
                    continue
                for text, control in pairs:
                    if control is not None:
                        control = {**control, "yield": control.get("yield", 1)}
                    text = text.strip().rstrip(";")
                    key = (schema_id, text, _control_memo_key(control), verify)
                    if key not in memo:
                        pending[key] = (text, control)
                continue
            if kind == "insert":
                value = op.get("instructions", op.get("sass"))
            elif kind == "replace" and op.get("sass") is not None:
                value = op.get("sass")
            else:
                continue
            try:
                items = _recipe._recipe_sass_items(value, op_index)
                control = _recipe._recipe_control(op, op_index)
                row_controls = (_recipe._recipe_row_controls(op, op_index, len(items), control)
                                if kind == "insert" else None)
            except Exception:
                continue
            per_row = row_controls if row_controls is not None else [control] * len(items)
            for text, ctrl in zip(items, per_row):
                text = text.strip().rstrip(";")
                key = (schema_id, text, _control_memo_key(ctrl), verify)
                if key not in memo:
                    pending[key] = (text, ctrl)
        if not pending:
            return schema_id, verify
        results = batch([text for text, _c in pending.values()],
                        controls=[c for _text, c in pending.values()],
                        oracle_verify=verify)
        if len(memo) > _ASM_WORD_MEMO_MAX:
            memo.clear()
        for key, (text, _c), result in zip(pending, pending.values(), results):
            # a word the seam gives the kernel's descriptor pair, or refuses, stays out: it
            # depends on the kernel, so the row's own call settles it
            if isinstance(result, dict) and "ic" in result and _kernel_free(asm, text, result):
                memo[key] = int(result["ic"])
        return schema_id, verify
    except Exception:
        return


def _assemble_sass_word_quiet(
    sass: str, control: dict | None = None, schema_path: Path | None = None,
    oracle_verify: bool | None = None,
) -> int:
    _root, schema, _rt, _sd, _synthlib, sa = _tools._load_nv(require_freeform=True, schema_path=schema_path)
    asm = _tools._assembler_for_schema(schema, sa)
    if oracle_verify is None:
        oracle_verify = _oracle_verify_enabled()
    text = sass.strip().rstrip(";")
    if schema_path is None:
        hit = _S().assembled_words.get((str(_tools._active_schema(_root)), text,
                                  _control_memo_key(control), bool(oracle_verify)))
        if hit is not None:
            return hit
    result = _cubin.assemble_verified(asm, text, control=control, oracle_verify=oracle_verify)
    return int(result["ic"])


def _ret_rel_abs_probe(schema_path: Path | None = None) -> tuple[bool, list[str]]:
    lines: list[str] = []
    # RET.REL is pc-relative and assembled at pc 0, so target 0x10 encodes offset 0, RET.ABS 0x0's raw
    # immediate: only then do the words differ by bit 85 alone
    try:
        rel = _assemble_sass_word_quiet("RET.REL.NODEC R2 0x10", schema_path=schema_path)
        lines.append(f"RET.REL word={rel:032x}")
    except Exception as exc:
        lines.append(f"RET.REL assemble failed: {exc}")
        return False, lines
    try:
        abs_word = _assemble_sass_word_quiet("RET.ABS.NODEC R2 0x0", schema_path=schema_path)
        lines.append(f"RET.ABS word={abs_word:032x}")
    except Exception as exc:
        lines.append(f"RET.ABS assemble failed: {exc}")
        return False, lines
    xor = rel ^ abs_word
    lines.append(f"RET.REL^RET.ABS xor=0x{xor:x}")
    if xor != (1 << 85):
        lines.append("RET.REL/RET.ABS do not differ by bit 85 only")
        return False, lines
    try:
        # one raw probe checks both words, apart from assembler verification
        decoded = _jsonl.nvdisasm_words_by_pc([rel, abs_word])
        rel_dis, abs_dis = decoded[0], decoded[16]
    except (OSError, SystemExit, KeyError) as exc:
        lines.append(f"nvdisasm validation failed: {exc}")
        return False, lines
    lines.append(f"RET.REL nvdisasm={rel_dis}")
    lines.append(f"RET.ABS nvdisasm={abs_dis}")
    if "RET.REL" not in rel_dis or "RET.ABS" in rel_dis:
        lines.append("RET.REL word did not decode as RET.REL")
        return False, lines
    if "RET.ABS" not in abs_dis:
        lines.append("RET.ABS word did not decode as RET.ABS")
        return False, lines
    return True, lines


def cmd_schema_check(args: argparse.Namespace) -> int:
    """Probe the schema for the RET.REL/RET.ABS bit-85 selector that RET round-trips need."""
    root = _tools.locate_nv_root(require_freeform=True)
    schema = Path(args.schema).expanduser().resolve() if args.schema else _tools.locate_schema(root)
    if not schema.exists():
        raise SystemExit(f"{schema}: schema file does not exist")
    _session.emit(f"sass_isa={root}")
    _session.emit(f"schema={schema}")
    ok, lines = _ret_rel_abs_probe(schema)
    for line in lines:
        _session.emit(line)
    if ok:
        _session.emit("OK RET.REL/RET.ABS selector: bit85")
        return 0
    _session.emit("FAIL RET.REL/RET.ABS selector")
    return 0 if args.warn_only else 1


# call-time imports at the bottom break the cycles
from kerneltools.sassedit import tools as _tools  # noqa: E402
from kerneltools.sassedit import jsonl as _jsonl  # noqa: E402
from kerneltools.sassedit import recipe as _recipe  # noqa: E402
from kerneltools.sassedit import edits as _edits  # noqa: E402
