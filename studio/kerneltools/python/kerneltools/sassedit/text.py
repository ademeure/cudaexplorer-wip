"""The human `.hsass` view, control spans, word decode and kernel maps."""
from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import re
import stat
import sys
from pathlib import Path
from kerneltools.sassedit import session as _session
from rsi_core import ctrl as _ctrl
from rsi_core import io as _io
from rsi_core import sass_text as _sass_text

_S = _session.current


# A control span `{S5 Y W2 R- B0,3}`: S stall 0-15; Y the warp may yield (raw bit 109 == 0, the
# polarity of rsi_core.ctrl.span); W/R the scoreboard the row sets; B the ones it waits on. `!` pins
# the row in `pins` mode. An omitted field keeps the origin row's value; a [NEW] row spells each pin.
_CTRL_SPAN_TOKEN_RE = re.compile(r"^(?:(?P<pin>!)|(?P<key>[SsYyWwRrBb])(?P<val>[-0-9,]*))$")


def _format_ctrl_span(control: dict, *, pinned: bool = False) -> str:
    """Assembler control fields (raw yield polarity) as one span; ``pinned`` adds the ``!``."""
    span = _ctrl.format_span({"stall": control["stall"], "yield": control["yield"],
                              "wbar": control["wr_barrier"], "rbar": control["rd_barrier"],
                              "wait": control["wait_mask"]})
    return "{!" + span[1:] if pinned else span


def parse_ctrl_span(span: str, *, where: str = "", reserved_slots: bool = False) -> tuple[dict, bool]:
    """`{...}` -> (partial assembler control dict, pinned), raw yield polarity ("yield" 1 = no `Y`).
    Range errors are named refusals (a manual `S99` never wraps)."""
    body = span.strip()
    if body.startswith("{") and body.endswith("}"):
        body = body[1:-1]
    body = body.strip()
    pinned = False
    if body.startswith("!"):
        pinned = True
        body = body[1:].strip()
    control: dict = {}
    seen: set[str] = set()
    ctx = f"{where}: " if where else ""
    for tok in body.split():
        m = _CTRL_SPAN_TOKEN_RE.match(tok)
        if m is None:
            raise ValueError(
                f"{ctx}bad control token {tok!r} in {span!r} "
                "(want S<0-15> [Y] W<0-5|-> R<0-5|-> B<0-5,...|-> [!])"
            )
        if m.group("pin"):
            pinned = True
            continue
        key = m.group("key").upper()
        val = m.group("val")
        if key in seen:
            raise ValueError(f"{ctx}duplicate {key} in control span {span!r}")
        seen.add(key)
        if key == "Y":
            if val:
                raise ValueError(f"{ctx}Y takes no value in control span {span!r}")
            control["yield"] = 0
            continue
        if key == "S":
            if not val.isdigit():
                raise ValueError(f"{ctx}S needs a stall count 0-15 in {span!r}")
            control["stall"] = int(val)
            continue
        if key in ("W", "R"):
            field = "wr_barrier" if key == "W" else "rd_barrier"
            if val == "-":
                control[field] = 7
            elif val.isdigit() and int(val) <= (6 if reserved_slots else 5):
                control[field] = int(val)
            else:
                top = 6 if reserved_slots else 5
                raise ValueError(f"{ctx}{key}{val}: scoreboard index must be 0-{top} or - in {span!r}")
            continue
        if val == "-" or val == "":
            control["wait_mask"] = 0
            continue
        mask = 0
        for part in val.split(","):
            if not part.isdigit() or int(part) > 5:
                raise ValueError(
                    f"{ctx}B{val}: wait scoreboards must be 0-5 (comma list) or - in {span!r}")
            mask |= 1 << int(part)
        control["wait_mask"] = mask
    if "S" in seen and "Y" not in seen:
        control["yield"] = 1  # an explicit S without Y keeps issuing
    _asm._validate_control(control)  # S99 and friends are named refusals
    return control, pinned


def _word_with_control(word: int, control: dict) -> int:
    _asm._validate_control(control)
    return _cubin.put_control(word, control)


# the assembler's own values for omitted control fields
_ASM_DEFAULT_CONTROL = {"stall": 1, "yield": 0, "wr_barrier": 7, "rd_barrier": 7, "wait_mask": 0}


def _control_only_replace(sass: str, own_text: str) -> bool:
    """True when ``sass`` is the row's own text in the decoder's form, so only the control word changes.
    nvdisasm's absolute form is not accepted: the same literal is a valid displacement to another row."""
    def norm(text: str) -> str:
        return " ".join(text.strip().rstrip(";").split())

    return own_text != "<no-variant>" and norm(sass) == norm(own_text)


def _human_text_from_qrc_text(path: Path, *, ctrl: bool = False) -> str:
    """The editable .hsass view; ``ctrl=True`` adds each row's span, which the parser strips, so an
    unedited dump round-trips. Memoised by content: an apply renders it five times (0.2 s at 4,000 rows)."""
    key = ("human_text", _files._cached_file(path)[0][2], bool(ctrl), _jsonl._human_source_label(path))
    hit = _files._derived_get(key)
    if hit is not None:
        return hit
    text = _render_human_text_from_qrc_text(path, ctrl=ctrl)
    _files._derived_put(key, text)
    return text


def _render_human_text_from_qrc_text(path: Path, *, ctrl: bool = False) -> str:
    templates, labels, lines, source_meta = _jsonl._read_qrc_text(path)
    labels_by_pc = _workspace._labels_by_pc(labels)
    out = [
        "# qrc-human-sass v1 -- editable SASS view",
        f"# source-jsonl-sass {_jsonl._human_source_label(path)}",
        "# Convert back: python -m kernelbox.sass_workflow dehumanize-text <this.hsass> <source.sass.jsonl> <out.sass.jsonl>",
        "# Bracket values are provenance: [0xd0] preserves/matches an original instruction, [NEW] inserts one.",
    ]
    words: list[int] | None = None
    if ctrl:
        out.append(
            "# Control spans: {S<stall 0-15> [Y = may yield] W<write SB 0-5|-> "
            "R<read SB 0-5|-> B<wait SBs 0-5,..|->}; a leading ! pins the row (pins mode).")
        words, _o, _a, _m = _jsonl._read_text_program_with_meta(path)
    if source_meta:
        for key in _common.SOURCE_META_KEYS:
            value = source_meta.get(key)
            if value is not None:
                out.append(f"# qrc-{key.replace('_', '-')} {value}")
    if templates:
        out.append("# Lossless scheduling/template-delta data stays in the source .sass.jsonl file.")
    for idx, (pc, line) in enumerate(lines):
        for label in labels_by_pc.get(pc, []):
            out.append(f"{label}:")
        origin = re.search(r"(?:^|[\s;])origin=([^\s;]+)", line)
        origin_text = _jsonl._human_origin_token(origin.group(1) if origin else f"0x{pc:x}")
        span = ""
        if words is not None:
            span = _format_ctrl_span(_asm._control_from_word(words[idx])) + " "
        out.append(f"[{origin_text}] {span}{_jsonl._sass_display_from_roundtrip_line(line)}")
    return "\n".join(out) + "\n"


def _human_text_sha_from_qrc_text(path: Path) -> str:
    key = ("human_text_sha", _files._cached_file(path)[0][2], _jsonl._human_source_label(path))
    hit = _files._derived_get(key)
    if hit is None:
        hit = _tools._sha256_bytes(_human_text_from_qrc_text(path).encode())
        _files._derived_put(key, hit)
    return hit


def _read_human_text(path: Path, label_rows: dict[str, int] | None = None,
                     ) -> tuple[list[str], list[tuple[str, str, dict | None, bool]]]:
    """(labels, rows) of a .hsass file, rows ``(origin, sass, control | None, pinned)``. ``label_rows``,
    when given, gets each label's row: the index in ``rows`` of the row after it."""
    labels, rows = _parse_human_text(path.read_text(), source=str(path))
    if label_rows is not None:
        label_rows.update(labels)
    return [name + ":" for name in labels], rows


def _parse_human_text(text: str, *, source: str = "draft", reserved_slots: bool = False, kernel=None):
    """Read the labels, instructions and controls of one listing in source order."""
    labels: dict[str, int] = {}
    rows: list[tuple[str, str, dict | None, bool]] = []
    # A listing often has hundreds of copies of one span. Parse each spelling
    # once in this mode, and give each row its own mutable control fields.
    spans: dict[str, tuple[dict, bool]] = {}
    for lineno, raw in enumerate(text.splitlines(), 1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            # Two kernels in the same cubin can have the same slots and hash.
            if kernel is not None and "qrc-source-kernel" in stripped:
                stamp = re.fullmatch(r"#\s*qrc-source-kernel(?:\s+(.*))?", stripped)
                if stamp and stamp[1] != kernel:
                    raise _common.refusal(
                        "source_kernel", f"source kernel {stamp[1]!r} does not match {kernel!r}. "
                        "Copy the intended edits into a fresh dump of the target kernel.")
            continue
        if _common.LABEL_RE.match(stripped):
            label = stripped[:-1]
            if label in labels:
                raise ValueError(f"{source}:{lineno}: duplicate label {label!r}")
            labels[label] = len(rows)
            continue
        m = _common.HUMAN_INSN_RE.match(raw)
        if m is None:
            raise ValueError(f"{source}:{lineno}: expected '[0xPC] SASS;' or '[NEW] SASS;', got {raw!r}")
        origin = m.group("origin")
        sass = m.group("sass").strip()
        if not sass:
            raise ValueError(f"{source}:{lineno}: empty SASS instruction")
        if origin.lower() == "new":
            origin = "new"
        else:
            origin = f"0x{int(origin, 0):x}"
        span = m.group("ctrl")
        if span is None:
            rows.append((origin, sass, None, False))
        else:
            if span not in spans:
                spans[span] = parse_ctrl_span(span, where=f"{source}:{lineno}", reserved_slots=reserved_slots)
            control, pinned = spans[span]
            rows.append((origin, sass, control.copy(), pinned))
    return labels, rows


def _source_new_rows(path: Path) -> list[dict[str, object]]:
    _templates, _labels, _lines, _source_meta, instructions = _jsonl._read_qrc_jsonl(path)
    rows: list[dict[str, object]] = []
    for idx, item in enumerate(instructions):
        old_pc = _jsonl._normalize_jsonl_old_pc(item.get("old_pc", _jsonl._JSONL_MISSING), path, idx + 1)
        if old_pc != "new":
            continue
        rows.append(
            {
                "index": idx, "pc": _workspace._pc_hex(idx * 16),
                "s": str(item.get("s", "")).strip(),
                "attrs": _jsonl._normalize_jsonl_attrs(item.get("attrs", ""), path, idx + 1),
            }
        )
    return rows


def _source_jsonl_rows(path: Path, *, label_origins: dict[str, str] | None = None
                       ) -> dict[str, tuple[int, str, str]]:
    words, origins, attrs, _source_meta = _jsonl._read_text_program_with_meta(path)
    _templates, labels, lines, _source_meta2 = _jsonl._read_qrc_text(path)
    by_pc = _workspace._labels_by_pc(labels) if label_origins is not None else {}
    rows: dict[str, tuple[int, str, str]] = {}
    for idx, ((pc, line), word, origin, attr) in enumerate(zip(lines, words, origins, attrs)):
        if origin == "new":
            continue
        origin_norm = f"0x{int(origin, 0):x}"
        if origin_norm in rows:
            raise ValueError(f"{path}: duplicate source origin {origin_norm}")
        if label_origins is not None:
            for name in by_pc.get(pc, ()):
                label_origins[name] = origin_norm
        rows[origin_norm] = (word, _jsonl._sass_display_from_roundtrip_line(line), attr)
    return rows


def _reordered_origins(edited_origins: list[str], source_order: list[str]) -> set[str]:
    """Origins a reorder put next to a different row, plus that neighbour: their control words were
    written for the old window, so both go to the scheduler of record."""
    pos = {o: i for i, o in enumerate(source_order)}
    kept = [o for o in edited_origins if o in pos]
    kept_set = set(kept)
    src_kept = [o for o in source_order if o in kept_set]
    src_pred = {o: (src_kept[i - 1] if i else None) for i, o in enumerate(src_kept)}
    moved: set[str] = set()
    for i, o in enumerate(kept):
        pred = kept[i - 1] if i else None
        if src_pred.get(o) != pred:
            moved.add(o)
            if pred is not None:
                moved.add(pred)
    return moved


#: a label that names an original row's pc: the dump writes ``L_%04x``, and vsass's precise search reads
#: every ``L_<hex>`` a row's text holds as that row (vsass_precise._LABEL_RE, which this must equal)
# a physical register's name as vsass and PCREL_RE read one, upper case (`p0` stays a label); vsass's
# virtual ones (V0, VP0, E1) are its own VREG_RE / VPRED_RE
_REGISTER_NAME_RE = re.compile(r"^(?:U?R(?:Z|\d+)|U?P(?:T|\d+)|B\d+)$")
_DUMP_LABEL_RE = re.compile(r"\bL_([0-9A-Fa-f]+)\b")


def _label_branch(sass: str, idx: int, labels: dict[str, int], origins: list[str],
                  source_origins=frozenset()) -> str | None:
    """A [NEW] row's branch to a label the text defines, re-spelled with the PC-relative displacement to
    that label's row as the edit lays the rows out (row ``k`` at ``16 * k``), or None for a row whose
    target is no label of the text. ``origins``: each edited row's origin, "new" for a [NEW] row.

    A label the dump wrote for an original row (``L_0230``, a pc of ``source_origins``) names that row
    for the existing branches to it and for vsass's precise search, while its line names the row after
    it. A new branch to it is taken only where both are one row; where [NEW] rows stand between the
    line and the row, the line stands before another original row, or the edit deletes the row, it
    refuses, since each other reading has proved wrong. A RET.REL is not a
    branch here: it names its function's base."""
    m = _common.PCREL_RE.match(sass.strip())
    if m is None or _common.RET_REL_LABEL_RE.match(sass.strip()):
        return None
    name = m.group("target")
    target = labels.get(name)
    if target is None:
        return None
    from kerneltools import vsass as _vsass
    if _REGISTER_NAME_RE.match(name) or _vsass.VREG_RE.fullmatch(name) or _vsass.VPRED_RE.fullmatch(name):
        raise ValueError(
            f"label {name!r} is spelled like a register, so the assembler and vsass read {sass.strip()!r} "
            "as a register operand, not as a branch to that label's row: give the row a name that no "
            "register has")
    dump = _DUMP_LABEL_RE.search(name)
    origin = f"0x{int(dump.group(1), 16):x}" if dump else None
    if origin in source_origins and (target >= len(origins) or origins[target] != origin):
        if origin not in origins:
            where = "the edit deletes that row"
        elif origins.index(origin) < target:
            where = "its line stands after that row"
        elif origins[target] == "new":
            where = "[NEW] rows stand between its line and that row"
        else:
            where = f"its line stands before row {origins[target]}"
        raise ValueError(
            f"label {name!r} is the dump's name for original row {origin}, but {where}, so the line and the "
            "name disagree about where a new branch lands: give the row it should land on a label of your "
            "own name, or put the line straight before that row")
    if target >= len(origins):
        raise ValueError(f"label {name!r} stands after the last row, so it names no row a branch can land on")
    return f"{m.group('head')}{_edits._format_signed_hex((target - idx) * 16)}{m.group('tail')}".strip()


def _dehumanized_words_from_rows(
    rows: list[tuple], source: Path, *, default_new_attrs: str = "", ctrl_mode: str = "auto",
    pin_origins: frozenset = frozenset(), labels: dict[str, int] | None = None,
) -> tuple[list[int], list[str], list[str], dict[str, str], dict]:
    """Rows are ``(origin, sass, row_attrs, control | None, pinned)`` -> ``(words, origins, attrs,
    source_meta, ctrl_report)``. ``labels`` maps each label the text defines to its row (the index in
    ``rows`` of the row after it): a [NEW] branch may target one, an existing row or another [NEW]
    row, and gets the anchor that keeps its target as rows move (_label_branch, then
    edits._annotate_inserted_branch_targets), so a chain of new branches can be built in one edit. ``auto`` ignores spans; ``pins`` pins a row whose span differs or
    carries ``!`` (and [NEW] rows with a span); ``manual`` pins every row as written. A reordered row
    and its new predecessor get SCHED in ``auto`` and ``pins`` (_reordered_origins). A kept row named in
    ``pin_origins`` that has a span and would keep its word is pinned as written in every mode: a text
    edit names the rows beside a deleted row this way (textedit._explicit_seam_rows)."""
    # "check", the no-write check's mode: every span present is a pin, even one equal to the compiler
    # word, since the user wrote it
    if ctrl_mode not in _common.CTRL_MODES and ctrl_mode != "check":
        raise ValueError(f"unknown ctrl_mode {ctrl_mode!r} (want {'/'.join(_common.CTRL_MODES)})")
    source_words, _source_origins, _source_attrs, source_meta = _jsonl._read_text_program_with_meta(source)
    label_origins = {}
    source_rows = _source_jsonl_rows(source, label_origins=label_origins)
    legacy_ctx: list = []  # (schema, sd, route), loaded on first need

    def _refuse_legacy_text(idx: int, sass: str, word: int) -> None:
        """A changed row spelled in the word's pre-fix kbox rendering is a stale file, not an edit."""
        if not legacy_ctx:
            _r, schema, _rt, sd, synthlib, _sa = _tools._load_nv(require_freeform=False)
            legacy_ctx.append((schema, sd, _tools._router_for_schema(schema, synthlib)))
        schema, sd, route = legacy_ctx[0]
        legacy = _tools._legacy_order_text(sd, schema, route(word, body_only=True), word, sass)
        if legacy is not None:
            raise _tools._legacy_order_refusal(f"instruction {idx}", sass, legacy)

    words: list[int] = []
    origins: list[str] = []
    attrs: list[str] = []
    report: dict = {"mode": ctrl_mode, "pinned_rows": [], "spans_ignored": 0}
    # manual and check take words as written: no moved row goes to the scheduler
    moved = (_reordered_origins([row[0] for row in rows], list(source_rows))
             if ctrl_mode in ("auto", "pins") else set())
    if moved:
        report["reordered_rows"] = len(moved)
    # rows whose text changed but which keep the compiler's word as schedule-neutral
    neutral: list[int] = []
    # (row, branch text with its displacement) of each [NEW] branch to a label, anchored once every word exists
    anchored: list[tuple[int, str]] = []
    # each edited row's origin, for a [NEW] branch to a dump label (_label_branch)
    row_origins = [row[0] for row in rows]
    # an atomic a row assembles gets the source kernel's own descriptor pair
    with _hidden_desc.edited_kernel(source_words) as desc_ctx, _asm._batched_oracle_verify():
        for idx, row in enumerate(rows):
            origin, sass, row_attrs = row[0], row[1], row[2]
            control = row[3] if len(row) > 3 else None
            pin_flag = bool(row[4]) if len(row) > 4 else False
            if origin == "new":
                resolved = _label_branch(sass, idx, labels or {}, row_origins, source_rows)
                if resolved is not None:
                    sass = resolved
                    anchored.append((idx, resolved))
                elif _human_sass_uses_symbolic_target(sass):
                    raise ValueError(
                        f"instruction {idx}: a new branch or RET with a label target is not supported here: "
                        "the text defines no such label. Put a `name:` line before the row it should land "
                        "on, an existing row or a [NEW] one, and branch to that name. A new RET.REL takes "
                        "no label"
                    )
                pin_new = False
                if ctrl_mode == "manual":
                    if control is None:
                        raise ValueError(
                            f"instruction {idx}: manual control mode needs a {{S.. W.. R.. B..}} span "
                            "on every row, but this [NEW] row has none"
                        )
                    pin_new = True
                elif ctrl_mode in ("pins", "check"):
                    pin_new = control is not None
                elif control is not None:
                    report["spans_ignored"] += 1
                if pin_new:
                    missing = [k for k, name in (("stall", "S"), ("wr_barrier", "W"),
                                                 ("rd_barrier", "R"), ("wait_mask", "B"))
                               if k not in control]
                    if missing:
                        raise ValueError(
                            f"instruction {idx}: a pinned [NEW] row must spell S, W, R and B in its "
                            f"control span (missing {', '.join(dict(stall='S', wr_barrier='W', rd_barrier='R', wait_mask='B')[k] for k in missing)})"
                        )
                    words.append(_asm._assemble_sass_word_quiet(sass, control=control))
                    origins.append("new")
                    attrs.append(_attrs._attrs_with_pin(row_attrs if row_attrs is not None else default_new_attrs))
                    report["pinned_rows"].append(idx)
                    continue
                words.append(_asm._assemble_sass_word_quiet(sass))
                origins.append("new")
                # new rows assemble with placeholder control, marked for the apply's scheduler pass
                attrs.append(_attrs._attrs_with_sched_pending(row_attrs if row_attrs is not None else default_new_attrs))
                continue
            if origin not in source_rows:
                raise ValueError(f"instruction {idx}: origin {origin} is not present in {source}")
            original_word, original_sass, attr = source_rows[origin]
            same_sass = _common.same_sass(sass, original_sass)
            if not same_sass:
                _refuse_legacy_text(idx, sass, original_word)
            elif labels is not None and label_origins:
                # A kept branch keeps its original target through retargeting.
                # Its label must still mark that origin, even if the row moved.
                name = _symbolic_target(original_sass)
                if name in label_origins:
                    expected = label_origins[name]
                    at = labels.get(name)
                    if at is None or at >= len(row_origins) or row_origins[at] != expected:
                        problem = "missing" if at is None else "moved"
                        raise ValueError(
                            f"instruction {idx} at {origin}: {problem} label {name!r}. "
                            f"The instruction still targets {expected}. Put {name}: before that row.")
            orig_control = _asm._control_from_word(original_word)
            merged = orig_control | control if control else orig_control
            span_changed = merged != orig_control
            if ctrl_mode == "manual":
                pin = True
            # a row the scheduler regenerates (moved, or a changed scheduling fact) keeps no word to pin
            elif control is not None and origin in pin_origins and origin not in moved and (
                    same_sass or _sched._texts_schedule_neutral(original_sass, sass)):
                pin = True
            elif ctrl_mode == "pins":
                pin = control is not None and (pin_flag or span_changed)
            elif ctrl_mode == "check":
                pin = control is not None
            else:
                pin = False
                if pin_flag or span_changed:
                    report["spans_ignored"] += 1
            if pin:
                report["pinned_rows"].append(idx)
                if same_sass:
                    words.append(_word_with_control(original_word, merged) if span_changed
                                 else original_word)
                else:
                    if _human_sass_uses_symbolic_target(sass):
                        raise ValueError(
                            f"instruction {idx}: changed symbolic branch/RET target at {origin}; "
                            "use JSONL label retargeting or the guarded recipe retargeting path for now"
                        )
                    words.append(_asm._assemble_sass_word_quiet(sass, control=merged))
                origins.append(origin)
                attrs.append(_attrs._attrs_with_pin(row_attrs if row_attrs else attr))
                continue
            if same_sass:
                words.append(original_word)
                if origin in moved:
                    origins.append(origin)
                    attrs.append(_attrs._attrs_with_sched_pending(row_attrs if row_attrs else attr))
                    continue
            else:
                if _human_sass_uses_symbolic_target(sass):
                    raise ValueError(
                        f"instruction {idx}: changed symbolic branch/RET target at {origin}; "
                        "use JSONL label retargeting or the guarded recipe retargeting path for now"
                    )
                words.append(_asm._assemble_sass_word_quiet(sass, control=orig_control))
                if origin in moved or not _sched._texts_schedule_neutral(original_sass, sass):
                    # A moved row or a changed scheduling operand needs a refill.
                    # The compiler's controls give the scheduler its starting point.
                    origins.append(origin)
                    attrs.append(_attrs._attrs_with_sched_pending(row_attrs if row_attrs else attr))
                    continue
            if not same_sass:
                neutral.append(len(attrs))
            origins.append(origin)
            attrs.append(row_attrs if row_attrs else attr)
    desc_ctx.check(words)
    _mark_new_exits(words, origins, attrs)
    for idx, resolved in anchored:
        # BRTGT=<origin> for a target the source holds, the row-delta anchor for a [NEW] one
        _edits._annotate_inserted_branch_targets(words, origins, attrs, idx, [resolved])
    if not rows and source_words:
        raise ValueError("no instructions found")
    if neutral and ctrl_mode in ("auto", "pins"):
        _pend_branch_inputs(words, attrs, neutral)
    return words, origins, attrs, source_meta, report


def _mark_new_exits(words: list[int], origins: list[str], attrs: list[str], rows=None) -> None:
    """Give each new row that is an EXIT the EXIT attr, so the apply lists it in the kernel's EXIT
    table (cuda-edit's ``new EXIT``), as inline SASS marks its EXIT rows. A person typing
    ``[NEW] EXIT ;`` has no way to write the attr, and without it the apply refuses the edit. ``rows``
    limits it to the rows a verb added (insert-sass), so a row of the input whose origin was lost still
    refuses; None takes every new row, as dehumanize-text, whose [NEW] rows are all the text's own."""
    # a verbatim copy already joins every list its original is in (COPYOF=), so it takes no mark
    copies = _attrs._copy_of_rows(origins, attrs)
    new_rows = [i for i in (range(len(origins)) if rows is None else rows)
                if origins[i] == "new" and i not in copies]
    if not new_rows:
        return
    # the apply's EXIT check reads the decoded words (workspace._decoded_exit_pcs), so this does too
    for i, sass in zip(new_rows, _decode_words([words[i] for i in new_rows])):
        if sass and _workspace._sass_mnemonic(sass).startswith("EXIT"):
            attrs[i] = _attrs._attrs_with_exit(attrs[i])


def _pend_branch_inputs(words: list[int], attrs: list[str], rows: list[int]) -> None:
    """Recheck a value edit that can change which instructions execute.

    Even when a MOV literal keeps its control word, its new value can select
    a different branch. Send the row to the scheduler to judge that path.
    """
    texts = [t.split(";", 1)[0].strip() for t in _sched_texts(words)]
    for k in _sched._rows_deciding_branches(texts, rows):
        attrs[k] = _attrs._attrs_with_sched_pending(attrs[k])


def _symbolic_target(sass: str) -> str | None:
    for pattern in (_common.PCREL_RE, _common.RET_REL_LABEL_RE):
        m = pattern.match(sass.strip())
        if m is None:
            continue
        target = m.group("target")
        if not re.match(r"^-?(?:0x[0-9a-fA-F]+|\d+)$", target):
            return target
    return None


def _human_sass_uses_symbolic_target(sass: str) -> bool:
    return _symbolic_target(sass) is not None


def _kept_mode(path):
    """The permission bits of the regular file at path, which a write that replaces it keeps (a private
    0600 listing stays private); None for a new file, which takes the umask's default. A symlink counts as
    new, as in rsi_core.io: the rename replaces the link, not its target, so copying the target's bits
    could publish the new file wider than the umask allows."""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return None
    return st.st_mode & 0o777 if stat.S_ISREG(st.st_mode) else None


def cmd_dehumanize_text(args: argparse.Namespace) -> int:
    try:
        source = Path(args.source)
        source_new_rows = _source_new_rows(source)
        if source_new_rows:
            examples = ", ".join(f"{row['pc']} {row['s']}" for row in source_new_rows[:3])
            if len(source_new_rows) > 3:
                examples += ", ..."
            raise ValueError(
                f"{source}: contains {len(source_new_rows)} old_pc:null source row(s) ({examples}). "
                "The temporary .hsass adapter cannot distinguish existing source-new rows from newly inserted "
                "human rows, so dehumanize-text would risk reassembling exact rows or dropping QRC metadata attrs. "
                "Use the .sass.jsonl/recipe path, or apply and redump before editing the human view."
            )
        draft = Path(args.input).read_text()
        label_rows, human_rows = _parse_human_text(draft, source=str(Path(args.input)))
        rows = [(origin, sass, None, control, pinned) for origin, sass, control, pinned in human_rows]
        pin_origins = frozenset(
            f"0x{int(o, 0):x}" for o in (getattr(args, "pin_origins", None) or "").split(",") if o)
        words, origins, attrs, source_meta, ctrl_report = _dehumanized_words_from_rows(
            rows, source, default_new_attrs=args.new_attrs or "",
            ctrl_mode=getattr(args, "ctrl_mode", None) or "auto", pin_origins=pin_origins,
            labels=label_rows,
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return _session.refuse(f"error: {exc}", kind=getattr(exc, "kind", None), file=sys.stderr)
    out = Path(args.out)
    if out.exists() and not args.overwrite:
        return _session.refuse(f"error: {out}: already exists; pass --overwrite to replace it", rc=1, file=sys.stderr)
    try:
        # the export refuses a word it cannot list, and names a control word the schema refuses
        text = _jsonl._build_program_text(words, origins, attrs, labels=args.labels, source_meta=source_meta)
    except ValueError as exc:
        return _session.refuse(f"error: {exc}", rc=1, file=sys.stderr)
    report = Path(args.report) if getattr(args, "report", None) else None
    if report is not None and report.resolve() == out.resolve():
        return _session.refuse(f"error: --report {report} is the output file; name another path",
                               rc=1, file=sys.stderr)
    for target in (out, report):
        if target is not None and target.is_dir():
            return _session.refuse(f"error: {target}: is a directory", rc=1, file=sys.stderr)
    try:
        # Each file goes to a temp file beside it and replaces its target whole, keeping a replaced file's
        # permission bits (atomic_path creates the temp with those bits plus the owner's read and write,
        # so a private file is never readable in its temp). The report's temp is written and flushed to
        # disk inside the listing's block, so a failure up to the listing's rename changes neither file.
        # After that rename only the report's publish is left: atomic_path reopens its temp to check it
        # is a non-empty regular file, sets its mode and renames it. Two renames cannot be one atomic
        # step, so if that publish fails the new listing stands beside the old report, and the verb
        # still refuses.
        with contextlib.ExitStack() as stack:
            tmp_report = None
            if report is not None:
                from kerneltools.sassedit import textedit
                diff = textedit._textedit_diff(_human_text_from_qrc_text(source, ctrl=True), draft)
                ctrl_report["ctrl_changed"] = diff["ctrl_changed"] if diff is not None else None
                # flushed by hand below, before the listing's rename
                tmp_report = stack.enter_context(_io.atomic_path(report, mode=_kept_mode(report),
                                                                 fsync=False))
            with _io.atomic_path(out, mode=_kept_mode(out)) as tmp_out:
                if tmp_report is not None:
                    with open(tmp_report, "w") as f:
                        f.write(json.dumps(ctrl_report, indent=1) + "\n")
                        f.flush()
                        os.fsync(f.fileno())
                Path(tmp_out).write_text(text)
    except (OSError, ValueError) as exc:
        # ValueError: atomic_path refuses a target named like one of its own temp files
        return _session.refuse(f"error: {exc}", rc=1, file=sys.stderr)
    _session.emit(f"converted {len(words)} human SASS instruction(s) to JSONL SASS at {out}")
    if ctrl_report["pinned_rows"]:
        _session.emit(f"control mode {ctrl_report['mode']}: pinned {len(ctrl_report['pinned_rows'])} row(s)")
    if ctrl_report["spans_ignored"]:
        _session.emit(f"control mode {ctrl_report['mode']}: ignored {ctrl_report['spans_ignored']} edited control span(s)")
    return 0


def _decode_word_texts(sd, variants: dict, pairs, *,
                       order: dict | None = None) -> dict[tuple[str, int], str]:
    """Decode each distinct word once through the resident Rust engine.

    The pipeline preserves the group boundaries so an unrenderable variant
    still takes the caller's individual decode path.
    """
    decode_ics = getattr(sd, "decode_ics", None)
    kw = {} if order is None else {"order": order}
    out: dict[tuple[str, int], str] = {}
    if decode_ics is None:
        return out
    by_vk: dict[str, dict[int, None]] = {}
    for vk, ic in pairs:
        by_vk.setdefault(vk, {})[ic] = None
    decode_groups = getattr(sd, "decode_groups", None)
    if len(by_vk) > 1 and decode_groups is not None:
        try:
            groups = [(variants[vk], list(ics)) for vk, ics in by_vk.items()]
            replies = decode_groups(groups, **kw)
            if len(replies) == len(groups):
                return {(vk, ic): text for (vk, ics), texts in zip(by_vk.items(), replies)
                        if texts is not None and len(texts) == len(ics)
                        for ic, text in zip(ics, texts)}
        except Exception as exc:
            logging.getLogger(__name__).debug("Retrying grouped decode by variant after %s",
                                               type(exc).__name__)
    for vk, ics in by_vk.items():
        try:
            texts = decode_ics(variants[vk], list(ics), **kw)
        except Exception:
            continue
        if len(texts) == len(ics):
            out.update(((vk, ic), text) for ic, text in zip(ics, texts))
    return out


def _common_prefix(a, b, chunk: int = 256) -> int:
    """Common prefix length, comparing chunks in C first."""
    lim = min(len(a), len(b))
    p = 0
    while p < lim and a[p:p + chunk] == b[p:p + chunk]:
        p += chunk
    p = min(p, lim)
    while p < lim and a[p] == b[p]:
        p += 1
    return p


def _common_suffix(a, b, lim: int, chunk: int = 256) -> int:
    n, m = len(a), len(b)
    s = 0
    while s + chunk <= lim and a[n - s - chunk:n - s] == b[m - s - chunk:m - s]:
        s += chunk
    while s < lim and a[n - 1 - s] == b[m - 1 - s]:
        s += 1
    return s


def decode_doc(doc) -> list[str]:
    """Incrementally decode a KernelDoc, preserving cached decoded text on unchanged RowIR entries."""
    return doc.ensure_decoded(_decode_words)


def _decode_words(words: list[int]) -> list[str]:
    sess = _S()
    sm = _session.material_sm()
    _root, schema, _rt, sd, synthlib, _sa = _tools._load_nv(require_freeform=False)
    order, order_digest = _tools._decode_order(sd, schema)
    # the schema and modifier order the texts were rendered with are part of every key
    schema_id = _tools._decode_memo_id(_tools._schema_identity(), order_digest)
    cache_key = (sm, schema_id, tuple(words))
    cached = sess.decoded_programs.get(cache_key)
    if cached is not None:
        return list(cached)
    variants = schema["variants"]
    route = _tools._router_for_schema(schema, synthlib)
    wc = sess.decoded_words
    if len(wc) > _common._DECODE_WORD_CACHE_MAX:
        wc.clear()
    # the last program first: a recipe apply decodes the whole program per operation (238 times, 0.34 s
    # at 4,000 rows); the unchanged prefix and suffix are copied, and decode is pure per word
    last = sess.decode_last.get((sm, schema_id))
    if last is not None and words:
        last_words, last_texts = last
        n, m = len(words), len(last_words)
        p = _common_prefix(words, last_words)
        s = _common_suffix(words, last_words, min(n, m) - p)
        if p + s and (n - p - s) * 4 < n:  # a small edit: reuse
            middle = _decode_words(words[p:n - s]) if n - p - s else []
            out = last_texts[:p] + middle + (last_texts[m - s:] if s else [])
            sess.decode_last[(sm, schema_id)] = (tuple(words), out)
            _session.memo_put(sess.decoded_programs, cache_key, tuple(out))
            return list(out)
    # misses are decoded below in one round trip per variant. A text is the instruction alone, so a word
    # routes without the control_legality table (body_only; a variant whose own route_when reads control
    # bits still judges them): the control word is judged where it ships (the encode step's
    # unencodable_yield guard, the engine's control_legality, the export's refusal)
    out: list = []
    misses: list[tuple[int, int]] = []  # (position, word)
    routed: dict[int, str | None] = {}
    for ic in words:
        text = wc.get((schema_id, ic))
        if text is None:
            if ic not in routed:
                routed[ic] = route(ic, body_only=True)
            misses.append((len(out), ic))
        out.append(text)
    if misses:
        for (_vk, ic), text in _decode_word_texts(
                sd, variants, [(vk, ic) for ic, vk in routed.items() if vk],
                order=order).items():
            wc[(schema_id, ic)] = text
        for pos, ic in misses:
            wk = (schema_id, ic)
            text = wc.get(wk)
            if text is None:
                vk = routed[ic]
                text = sd.decode_ic(variants[vk], ic, order=order) if vk else "<no-variant>"
                wc[wk] = text
            out[pos] = text
    _session.memo_put(sess.decoded_programs, cache_key, tuple(out))
    if len(words) >= 64:  # worth diffing against next time
        sess.decode_last[(sm, schema_id)] = (tuple(words), list(out))
    return out


def _sched_texts(words: list[int], sm: int | None = None) -> list[str]:
    """The scheduler's texts, every PC-relative target absolute with row ``i`` at ``16 * i``. A
    displacement read as an address once sent forward branches to row 1 and trailers to row 0, a fake
    path that made the scheduler refuse a pristine LDC -> STG pair (ktime exit block). On
    sm_80/86/87/89 each global-memory row also names the descriptor pair its word reads
    (hidden_desc.name_pairs), so the scheduler sees that read. ``sm`` defaults to the session's material."""
    sm = sm or _session.material_sm()
    return _hidden_desc.name_pairs(_sass_text.scheduler_targets(_decode_words(words)), words,
                                   f"sm_{sm}" if sm else None)


def _absolute_targets(texts: list[str]) -> list[str]:
    """Resolve branch targets for analyses that read RET bases as displacements."""
    return _sass_text.absolute_targets(texts)


def _targets_at(texts: list[str], rows: list[int], pcs: list[int]) -> list[str]:
    """``_sched_texts`` of ``rows``, each PC-relative target re-expressed at ``pcs[k]``: reference texts
    name the reference's own addresses (fill_partial's O6). A local call's two literals that move with
    its rows are re-expressed too (_return_literals_at)."""
    out = []
    for i, pc in zip(rows, pcs):
        text = texts[i]
        m = _common.PCREL_RE.match(text.strip())
        if m is not None:
            try:
                target = int(m.group("target"), 0)
            except ValueError:
                out.append(text)
                continue
            text = (f"{m.group('head')}{_edits._format_signed_hex(target - 16 * i + pc)}"
                    f"{m.group('tail')}")
        else:
            text = _return_literals_at(texts, i, pc)
        out.append(text)
    return out


# a local call's return-address bake as ptxas writes it, ``MOV R2, 0x3550`` straight above its CALL.REL,
# and a RET.REL's base, which CUDA Explorer's decoder spells as a displacement from the RET's own pc
_RETURN_BAKE_RE = re.compile(r"^(MOV\s+R\d+,\s*)(0x[0-9a-fA-F]+)(\s*;?)$")
# the CALL below a bake: unguarded, with no predicate operand (``CALL.REL !PT`` never transfers)
_LOCAL_CALL_RE = re.compile(r"^CALL\.REL(?:\.NOINC)?\s+0x[0-9a-fA-F]+\s*;?$")
_RET_BASE_RE = re.compile(r"^(RET\.REL\S*\s+R\d+\s+)(-?0x[0-9a-fA-F]+)(\s*;?)$")


def _return_literals_at(texts: list[str], i: int, pc: int) -> str:
    """Row ``i``'s text with a local call's moving literal re-expressed at ``pc``: a return-address bake
    naming the pc after its CALL (a row there) names the pc after the CALL at ``pc``, and a RET.REL relative to the
    function's first pc keeps that base, whose displacement from the RET grows with the RET's pc. Any
    other row is unchanged. _fill_reference then keeps such a row only if the original spells it so."""
    text = texts[i].strip()
    m = _RETURN_BAKE_RE.match(text)
    if m is not None and i + 2 < len(texts) and _LOCAL_CALL_RE.match(texts[i + 1].strip()) \
            and int(m.group(2), 16) == 16 * (i + 2):
        return f"{m.group(1)}{pc + 32:#x}{m.group(3)}"
    m = _RET_BASE_RE.match(text)
    if m is not None and int(m.group(2), 16) == -16 * i:
        return f"{m.group(1)}{_edits._format_signed_hex(-pc)}{m.group(3)}"
    return texts[i]


def _offset_to_index(offset: str) -> int:
    value = int(offset, 0)
    if value % 16:
        raise SystemExit(f"offset {offset} is not 16-byte aligned")
    return value // 16


def _format_map(
    origins: list[str], attrs: list[str], resources: dict[str, int] | None = None,
    source_meta: dict[str, str] | None = None,
) -> str:
    lines: list[str] = []
    if source_meta:
        lines.append("# qrc-map v1")
        for key in _common.SOURCE_META_KEYS:
            value = source_meta.get(key)
            if value is not None:
                lines.append(f"# qrc-map-{key.replace('_', '-')} {value}")
    for key, value in (resources or {}).items():
        lines.append(f"{key} {value:#x}")
    # jump-table copies and declared runs: header lines cuda-edit reads, offsets from the final rows
    lines.extend(_jtcopy.map_header_lines(origins, attrs))
    for origin, attr in zip(origins, attrs):
        if origin == "new":
            # a verbatim copy names its original, so cuda-edit lists it wherever the original is
            items = _attrs._offset_attr_items(attr) + [
                f"{_common.QRC_COPYOF_ATTR_PREFIX}{v:#x}" for v in map(_attrs._copyof_value, _attrs._attr_items(attr))
                if v is not None][:1]
            lines.append(" ".join(["new"] + items))
        else:
            lines.append(origin)
    return "\n".join(lines) + "\n"


# call-time imports at the bottom break the cycles
from kerneltools.sassedit import common as _common  # noqa: E402
from kerneltools.sassedit import tools as _tools  # noqa: E402
from kerneltools.sassedit import files as _files  # noqa: E402
from kerneltools.sassedit import jsonl as _jsonl  # noqa: E402
from kerneltools.sassedit import attrs as _attrs  # noqa: E402
from kerneltools.sassedit import workspace as _workspace  # noqa: E402
from kerneltools.sassedit import sched as _sched  # noqa: E402
from kerneltools.sassedit import edits as _edits  # noqa: E402
from kerneltools.sassedit import hidden_desc as _hidden_desc  # noqa: E402
from kerneltools.sassedit import asm as _asm  # noqa: E402
from kerneltools.sassedit import cubin as _cubin  # noqa: E402
from kerneltools.sassedit import jtcopy as _jtcopy  # noqa: E402
