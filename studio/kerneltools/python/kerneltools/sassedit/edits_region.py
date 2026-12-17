"""Region replacement helpers extracted from sassedit.edits."""
from __future__ import annotations

import re

# Region replacement: a marker loop (or any straight-line region) is removed as one unit and the
# block rows take its place; per-row deletes cannot (marker rows set scoreboards, and a loop's stall
# sum is past the absorption cap). Every wait the removed rows carried is OR'd into the first
# inserted row, and fill_partial's O3 rule (input waits are add-only) keeps it through every tier.

# roots that leave or re-enter the program where the row list cannot see
_REGION_REFUSED_ROOTS = ("CALL", "RET", "BRX", "JMX", "EXIT")
# a BSSY/BSYNC pair spans rows the region cannot see: removing one half strands the other
_REGION_SYNC_ROOTS = ("BSSY", "BSYNC")
_REGION_PIN_FIELDS = (("stall", "S"), ("wr_barrier", "W"), ("rd_barrier", "R"), ("wait_mask", "B"))


def _recipe_region_index(op: dict[str, object], op_index: int, origins: list[str], field: str) -> int:
    """Origins survive index shifts from earlier ops, so a multi-op recipe selects every region by
    origin."""
    text = _recipe._recipe_origin_text(op.get(field), f"operation {op_index} {field}")
    wanted = _project._parse_map_uint(text, 32)
    if wanted is None:
        raise ValueError(f"recipe operation {op_index}: {field} {text!r} is not an origin (want an old_pc like 0xc0)")
    matches = [
        i for i, origin in enumerate(origins)
        if origin != "new" and _project._parse_map_uint(origin, 32) == wanted
    ]
    if len(matches) != 1:
        raise ValueError(
            f"recipe operation {op_index}: {field} {text!r} matched {len(matches)} instruction(s); "
            "the origin must name exactly one surviving row (an earlier op may have removed it)"
        )
    return matches[0]


def _recipe_region_rows(value: object, op_index: int) -> list[dict[str, object]]:
    """Normalize a replace_region ``rows`` list (a string is a SCHED row). ``line``/``file`` are the
    row's source tag (INLINE_SASS_CONTRACT.md §13), which becomes SRC= and feeds --line-map; the
    reserved markers (SCHED, PIN, BRTGT=, SRC=) are refused in ``attrs``.

    ``encoding`` (32 hex digits, high 64 bits first) gives the row's bits instead of assembling ``sass``:
    the row ships those bits outside the control field, and its control is ``control`` (null: the
    scheduler fills it), as for a text row. ``sass`` must be the word's decode. Inline SASS ships a
    global-memory op on sm_80/sm_89 this way (studio/kernelscope/docs/INLINE_SASS.md §22): the text there
    cannot name the descriptor pair the word reads. ``word`` (a raw word, control and all) and
    ``encoding`` exclude each other."""
    if not isinstance(value, list):
        raise ValueError(
            f"recipe operation {op_index}: rows must be a list; each item is a SASS string "
            "or an object {sass, control (null = SCHED), attrs, line, file}"
        )
    aliases = {"yield_flag": "yield", "wrbar": "wr_barrier", "rdbar": "rd_barrier", "wait": "wait_mask"}
    out: list[dict[str, object]] = []
    for k, item in enumerate(value):
        if isinstance(item, str):
            item = {"sass": item}
        if not isinstance(item, dict):
            raise ValueError(f"recipe operation {op_index}: rows[{k}] must be a string or an object")
        unknown = sorted(set(item) - {"sass", "control", "attrs", "line", "file", "word",
                                      "encoding", "stall_only", "sb_only"})
        if unknown:
            raise ValueError(f"recipe operation {op_index}: rows[{k}] has unknown field(s) {', '.join(unknown)}")
        sass = item.get("sass")
        if not isinstance(sass, str) or not sass.strip():
            raise ValueError(f"recipe operation {op_index}: rows[{k}].sass must be a non-empty SASS string")
        if "\n" in sass.strip():
            raise ValueError(f"recipe operation {op_index}: rows[{k}].sass holds more than one line; one instruction per row")
        control_in = item.get("control")
        control: dict[str, int] | None = None
        if control_in is not None:
            if not isinstance(control_in, dict) or not control_in:
                raise ValueError(
                    f"recipe operation {op_index}: rows[{k}].control must be null (SCHED: the "
                    "scheduler fills it) or an object spelling stall, wr_barrier, rd_barrier, wait_mask"
                )
            control = {}
            for key, raw in control_in.items():
                normalized = aliases.get(str(key), str(key))
                if normalized not in _asm._CONTROL_LIMITS:
                    raise ValueError(f"recipe operation {op_index}: rows[{k}].control has unknown field {key!r}")
                if normalized in control:
                    raise ValueError(f"recipe operation {op_index}: rows[{k}] repeats control field {normalized}")
                control[normalized] = _recipe._recipe_int(raw, f"operation {op_index} rows[{k}].control.{key}")
        stall_only = item.get("stall_only", False)
        if not isinstance(stall_only, bool):
            raise ValueError(f"recipe operation {op_index}: rows[{k}].stall_only must be a bool")
        if stall_only:
            if not control or "stall" not in control:
                raise ValueError(f"recipe operation {op_index}: rows[{k}].stall_only requires a stall")
            if control.get("wr_barrier", 7) != 7 or control.get("rd_barrier", 7) != 7 or control.get("wait_mask", 0):
                raise ValueError(f"recipe operation {op_index}: rows[{k}].stall_only cannot pin barriers or waits")
            control.setdefault("yield", 1)
            control.update(wr_barrier=7, rd_barrier=7, wait_mask=0)
        # the mirror: the scoreboards pinned, the stall and yield the scheduler's
        sb_only = item.get("sb_only", False)
        if not isinstance(sb_only, bool):
            raise ValueError(f"recipe operation {op_index}: rows[{k}].sb_only must be a bool")
        if sb_only:
            if stall_only:
                raise ValueError(f"recipe operation {op_index}: rows[{k}] is stall_only and sb_only; a row "
                                 "that pins both is a full control object")
            if not control or not {"wr_barrier", "rd_barrier", "wait_mask"} & set(control):
                raise ValueError(f"recipe operation {op_index}: rows[{k}].sb_only requires a wr_barrier, "
                                 "rd_barrier or wait_mask")
            if "stall" in control or "yield" in control:
                raise ValueError(f"recipe operation {op_index}: rows[{k}].sb_only cannot pin the stall or yield")
            # unspelled scoreboards pin none, as in a whole control object; the stall and yield are a
            # placeholder the fill replaces (a valid word: stall 1, keep issuing)
            control = {"wr_barrier": 7, "rd_barrier": 7, "wait_mask": 0, **control, "stall": 1, "yield": 1}
        attrs_text = item.get("attrs", "")
        if not isinstance(attrs_text, str):
            raise ValueError(f"recipe operation {op_index}: rows[{k}].attrs must be a string")
        # the workflow's own scheduling state cannot ride in through attrs: a smuggled PIN would leave a
        # row both SCHED and pinned, a BRTGT= would anchor an unverified branch, an SRC= would skip
        # validation
        reserved = [
            tok for tok in _attrs._attr_items(attrs_text)
            if tok in (_common.QRC_SCHED_PENDING_ATTR, _common.QRC_SCHED_PIN_ATTR,
                       _common.QRC_SCHED_PIN_STALL_ATTR, _common.QRC_SCHED_PIN_BAR_ATTR)
            or tok.startswith(_common.QRC_BRANCH_TARGET_ATTR_PREFIX)
            or tok.startswith(_common.QRC_SRC_ATTR_PREFIX)
            or tok.startswith(_common.QRC_RAW_ATTR_PREFIX)
            or tok.startswith(("AUTOSEAM=", "AUTOSEAM_END=", "JUNCTION="))
            or _jtcopy.is_marker(tok)     # jump-table copies (jtcopy.py): the insert op's
        ]
        if reserved:
            raise ValueError(
                f"recipe operation {op_index}: rows[{k}].attrs carries reserved marker(s) "
                f"{', '.join(reserved)}; {_common.QRC_SCHED_PENDING_ATTR}, {_common.QRC_SCHED_PIN_ATTR}, "
                f"{_common.QRC_BRANCH_TARGET_ATTR_PREFIX} and {_common.QRC_SRC_ATTR_PREFIX} are "
                "workflow-internal state. Use control=null for a scheduler-filled row or a "
                "full control object for a pinned one; give source tags as the row's "
                "line/file fields; the workflow records branch anchors itself"
            )
        if _attrs._attrs_have_reuse_auto(attrs_text) and (
                item.get("word") is not None or (control is not None and not (stall_only or sb_only))):
            # the marker asks the fill for reuse flags and the fill takes it off again: on a row that ships
            # as written it would stay, and the baked listing would carry it
            raise ValueError(
                f"recipe operation {op_index}: rows[{k}].attrs asks for {_common.QRC_REUSE_AUTO_ATTR} on a row "
                "that ships as written (a full control object or a raw word); only a row the scheduler fills "
                "(control=null, stall_only or sb_only) can take reuse flags from the build")
        line_value = item.get("line")
        file_value = item.get("file")
        if line_value is not None:
            if isinstance(line_value, bool) or not isinstance(line_value, int):
                raise ValueError(
                    f"recipe operation {op_index}: rows[{k}].line must be an integer source "
                    "line (>= 1) or null"
                )
            if line_value < 1:
                raise ValueError(
                    f"recipe operation {op_index}: rows[{k}].line is {line_value}; source "
                    "lines start at 1"
                )
        if file_value is not None:
            if not isinstance(file_value, str) or _attrs._SRC_FILE_RE.match(file_value) is None:
                raise ValueError(
                    f"recipe operation {op_index}: rows[{k}].file {file_value!r} must be a "
                    "plain file basename (charset [A-Za-z0-9._-], no path separators)"
                )
            if line_value is None:
                raise ValueError(
                    f"recipe operation {op_index}: rows[{k}].file needs rows[{k}].line; a "
                    "source tag without a line cannot name a DWARF row"
                )
        if line_value is not None:
            attrs_text = _attrs._attrs_with_src(attrs_text, line_value, file_value)
        word_in = item.get("word")
        enc_in = item.get("encoding")
        row_entry = {"sass": sass.strip(), "control": control, "attrs": attrs_text}
        if stall_only:
            row_entry["stall_only"] = True
        if sb_only:
            row_entry["sb_only"] = True
        if enc_in is not None:
            if word_in is not None:
                raise ValueError(
                    f"recipe operation {op_index}: rows[{k}] has a word and an encoding; a "
                    "raw word ships its own control, an encoding takes the row's control: "
                    "give one")
            if not isinstance(enc_in, str) or re.fullmatch(r"(?:0x)?[0-9a-fA-F]{32}", enc_in) is None:
                raise ValueError(
                    f"recipe operation {op_index}: rows[{k}].encoding must be 32 hex digits "
                    "(the 128-bit word, high 64 bits first)")
            row_entry["encoding"] = int(enc_in, 16)
        if word_in is not None:
            # a raw instruction word (INLINE_SASS_RAW.md): 32 hex digits, high 64 bits first; it ships
            # exactly, so it takes no control
            if not isinstance(word_in, str) or re.fullmatch(r"(?:0x)?[0-9a-fA-F]{32}", word_in) is None:
                raise ValueError(
                    f"recipe operation {op_index}: rows[{k}].word must be 32 hex digits "
                    "(the 128-bit word, high 64 bits first)")
            if control is not None:
                raise ValueError(
                    f"recipe operation {op_index}: rows[{k}] has a word and a control; a "
                    "raw word carries its own control bits, so control must be null")
            row_entry["word"] = int(word_in, 16)
        out.append(row_entry)
    return out


def _norm_sass(text: str) -> str:
    return " ".join(str(text).strip().rstrip(";").split())


def _region_seam_summary(words: list[int], start: int, end: int) -> dict[str, object]:
    removed = [_asm._control_from_word(word) for word in words[start:end + 1]]
    waits = 0
    for control in removed:
        waits |= int(control["wait_mask"])
    return {
        "wait_union": waits,
        "removed_sets": {
            "wr": sorted({int(c["wr_barrier"]) for c in removed} - {7}),
            "rd": sorted({int(c["rd_barrier"]) for c in removed} - {7}),
        },
        "removed_stall_sum": sum(int(c["stall"]) for c in removed),
    }


def _region_branch_targets(
    decoded: list[str], origins: list[str], attrs: list[str], *, include_end: bool = False,
) -> list[tuple[int, str, int | None]]:
    """PC-relative branch/BSSY rows as ``(index, sass, target index)``: a pristine row's word still
    carries the compiler displacement, an inserted row's target is its BRTGT= anchor; None when
    unprovable."""
    index_by_origin_pc: dict[int, int] = {}
    for i, origin in enumerate(origins):
        if origin == "new":
            continue
        pc = _project._parse_map_uint(origin, 32)
        if pc is not None:
            index_by_origin_pc[pc] = i
    if include_end and index_by_origin_pc:
        index_by_origin_pc[max(index_by_origin_pc) + 16] = len(decoded)
    out: list[tuple[int, str, int | None]] = []
    for i, (sass, origin) in enumerate(zip(decoded, origins)):
        stripped = sass.strip()
        m = _common.PCREL_RE.match(stripped)
        if m is None:
            continue
        target: int | None = None
        if origin == "new":
            anchor = _attrs._attrs_branch_target(attrs[i]) if i < len(attrs) else None
            if anchor is not None:
                target = index_by_origin_pc.get(anchor)
            elif i < len(attrs):
                rel = _attrs._attrs_branch_anchor_rel(attrs[i])
                if rel is not None:
                    delta, sha8 = rel
                    t = i + delta
                    if 0 <= t < len(decoded) and origins[t] == "new" \
                            and _attrs._row_text_sha8(decoded[t]) == sha8:
                        target = t
        else:
            pc = _project._parse_map_uint(origin, 32)
            try:
                disp: int | None = int(m.group("target"), 0)
            except ValueError:
                disp = None
            if pc is not None and disp is not None:
                target = index_by_origin_pc.get(pc + disp)
        out.append((i, stripped, target))
    return out


#: the outside branches to a replaced region's first row that entry_branches may name: their PC-relative target
#: moves onto the entry row; BRA.DIV, BRA.CONV and the other forms stay refused
_ENTRY_BRANCH_MNEMONICS = ("BRA", "BRA.U")


def _check_region_edges(
    decoded: list[str], origins: list[str], attrs: list[str], start: int, end: int, *, label: str,
    entry_branches: tuple[str, ...] | list[str] = (),
) -> tuple[bool, list[str]]:
    """Check a straight run with its closing back edge -> (whether its entry is a BSSY join, the origins of
    the outside BRAs that enter it at its first row). Such a BRA is allowed only when the caller names its
    origin in ``entry_branches``: the inline SASS matcher proves each one belongs to the kernel and not to the
    region (lineinfo_split inline_sass/region.py _entry_branches), so a recipe that names none still refuses
    it. Every named origin must be such a BRA. Other incoming edges and interior reconvergence targets still
    refuse."""
    named: dict[int, str] = {}
    for text in entry_branches:
        pc = _project._parse_map_uint(str(text), 32)
        if pc is None:
            raise ValueError(f"{label}: entry_branches holds {text!r}, which is not a row origin such as '0x1a0'")
        named[pc] = str(text)
    entry_reconvergence = False
    entered: list[str] = []
    for i in range(start, end + 1):
        root = _workspace._sass_mnemonic(decoded[i]).split(".", 1)[0]
        if root in _REGION_REFUSED_ROOTS:
            raise ValueError(
                f"{label}: row {i} ({decoded[i].strip()!r}) is a {root} inside the region "
                f"[{start}, {end}]; calls, returns, indirect branches and EXIT cannot be part "
                "of a replaced region. Shrink the region to straight-line rows plus its own "
                "back-edge branch"
            )
        if root in _REGION_SYNC_ROOTS:
            raise ValueError(
                f"{label}: row {i} ({decoded[i].strip()!r}) is a {root} inside the region "
                f"[{start}, {end}]; BSSY and BSYNC pair reconvergence state, and removing "
                "one half strands the other with a stale barrier. Shrink the region so it "
                "holds neither"
            )
    for i, sass, target in _edits._region_branch_targets(decoded, origins, attrs):
        inside = start <= i <= end
        where = f"inside the region [{start}, {end}]" if inside else f"outside the region [{start}, {end}]"
        if target is None:
            raise ValueError(
                f"{label}: row {i} ({sass!r}) {where} is a branch whose target cannot be "
                "resolved (its target row was removed, or it is an inserted branch without a "
                "BRTGT= anchor), so the region cannot be proven single-entry. Re-plan the edit "
                "so every branch targets a surviving pristine row"
            )
        if inside and not (start <= target <= end):
            raise ValueError(
                f"{label}: row {i} ({sass!r}) inside the region [{start}, {end}] branches to "
                f"row {target} outside it; a replaced region may only contain its own "
                "back-edge. Shrink the region or replace the branch's target too"
            )
        if inside and not (i == end and target == start):
            # an interior branch to an interior target is not the marker back edge
            raise ValueError(
                f"{label}: row {i} ({sass!r}) inside the region [{start}, {end}] is a branch "
                f"but not the region's closing back edge (row {end} to row {start}); a "
                "replaced region holds straight-line rows plus at most that one back edge. "
                "Shrink the region or replace this branch too"
            )
        if not inside and start <= target <= end:
            root = _workspace._sass_mnemonic(sass).split(".", 1)[0]
            if target == start and root == "BSSY":
                entry_reconvergence = True
                continue
            if target == start and _workspace._sass_mnemonic(sass) in _ENTRY_BRANCH_MNEMONICS \
                    and _project._parse_map_uint(origins[i], 32) in named:
                entered.append(origins[i])
                continue
            raise ValueError(
                f"{label}: row {i} ({sass!r}) outside the region [{start}, {end}] branches "
                f"into it (row {target}); after the replacement that target no longer exists. "
                "A replaced region must be entered by fall-through only: move the region "
                "start above the branch target or re-plan the edit"
                + (", or name the branch's origin in entry_branches once you have proven that every "
                   "lane it takes there may run the replacement from its first row"
                   if target == start and _workspace._sass_mnemonic(sass) in _ENTRY_BRANCH_MNEMONICS else "")
            )
    found = {_project._parse_map_uint(o, 32) for o in entered}
    stale = [text for pc, text in named.items() if pc not in found]
    if stale:
        raise ValueError(
            f"{label}: entry_branches names {', '.join(stale)}, but no row there outside the region "
            f"[{start}, {end}] is a BRA or BRA.U to its first row; re-plan the edit"
        )
    return entry_reconvergence, entered


def _replace_region_rows(
    words: list[int], origins: list[str], attrs: list[str], *, start: int, end: int,
    rows: list[dict[str, object]], expect_first: object = None, expect_last: object = None,
    seam_waits: bool = True, label: str = "replace-region", kernel_entry: bool = False,
    entry_branches: tuple[str, ...] | list[str] = (),
) -> dict[str, object]:
    """Replace rows ``[start, end]`` with ``rows``: ``control=None`` marks a row SCHED, a control dict
    pins it (stall, wr_barrier, rd_barrier, wait_mask; yield defaults to 1). ``seam_waits`` ORs the
    removed rows' wait masks into the first inserted row. ``entry_branches``: the origins of outside BRAs to
    ``start`` that may stay, landing on an entry NOP (_check_region_edges). Every guard (bounds,
    expectations, control flow in or out, empty rows, missing fields, assembly) runs before the lists
    change."""
    n = len(words)
    if not (0 <= start <= end < n):
        raise ValueError(
            f"{label}: region [{start}, {end}] is outside the program (rows 0..{n - 1}) or "
            "reversed; select the region's first and last row by origin"
        )
    decoded = _text._decode_words(words)
    for idx, expects, field in ((start, expect_first, "expect_first"), (end, expect_last, "expect_last")):
        for needle in _recipe._recipe_expect_list(expects, f"{label} {field}"):
            if needle not in decoded[idx]:
                raise ValueError(
                    f"{label}: {field} expected row {idx} to contain {needle!r}, got "
                    f"{decoded[idx].strip()!r}; the region selectors do not point at the "
                    "rows you meant"
                )
    seam = _region_seam_summary(words, start, end)
    waits = int(seam["wait_union"]) if seam_waits else 0
    entry_reconvergence, entered = _check_region_edges(decoded, origins, attrs, start, end, label=label,
                                                       entry_branches=entry_branches)
    entry_origin = origins[start]
    entry_kept = entry_reconvergence or bool(entered)
    if entry_kept:
        # BSSY's join, or a BRA's target, must survive at the boundary, before any body row (including
        # a branch). A separate origin-bearing NOP preserves its target without pretending a body branch
        # still carries the removed row's PC-relative displacement. The scheduler fills it. When a named
        # branch enters there, a YIELD on the first row is ptxas's hint on the head of the loop that branch
        # closes: it stays, in the NOP's place.
        keep_yield = (bool(entered) and _workspace._sass_mnemonic(decoded[start]) == "YIELD"
                      and not decoded[start].lstrip().startswith("@"))
        head = decoded[start].strip() if keep_yield else "NOP"
        rows = [{"sass": head, "control": None}] + rows
    from kerneltools.sassedit.junction import FoldRow, wait_receiver
    receiver = wait_receiver([FoldRow(int(r["word"]) if r.get("word") is not None else 0,
                                      str(r.get("sass", "")), k,
                                      attrs="RAW=lock" if r.get("word") is not None else "")
                              for k, r in enumerate(rows)])
    external = None
    if receiver is None and rows:
        external = wait_receiver([
            FoldRow(w, t, i, a, o) for i, (w, t, a, o) in enumerate(zip(words, decoded, attrs, origins))
            if i > end])
    seam_k = receiver.index if receiver is not None else -1
    if kernel_entry:
        setters = 0
        for row in rows:
            if row.get('word') is not None:
                setters |= FoldRow(int(row['word']), str(row['sass'])).sets
            c = row.get('control') or {}
            for b in (c.get('wr_barrier', 7), c.get('rd_barrier', 7)):
                if int(b) != 7:
                    setters |= 1 << int(b)
        # a surviving row's SET keeps a wait: the scan stops once every waited index has one
        for i, word in enumerate(words):
            if setters & waits == waits:
                break
            if not start <= i <= end:
                setters |= FoldRow(word, decoded[i]).sets
        waits &= setters
    if rows and receiver is None and waits:
        if external is None:
            raise ValueError(f'{label}: no non-NOP row can carry the region waits')
        if external.raw and waits & ~_asm._control_from_word(external.word)['wait_mask']:
            raise _common.refusal("raw_seam_waits", f'raw_seam_waits: {label}: the following raw word cannot inherit region waits')
        from rsi_core.sass_text import never_transfers
        targets = {target for _row, text, target in _edits._region_branch_targets(decoded, origins, attrs)
                   if target is not None and not never_transfers(text)}
        if any(end < target <= external.index for target in targets):
            raise ValueError(f'branch_target: {label}: region waits would cross a following branch target')
    if not rows:
        if waits:
            raise ValueError(
                f"{label}: the region carries wait mask {waits:#04x} and the replacement has "
                "no row to carry it, so nothing after the region would wait for the producers "
                "before it. Give the replacement at least one row"
            )
        raise ValueError(
            f"{label}: an empty replacement is refused: dropping the region shrinks every "
            f"issue distance across it (its rows stall {seam['removed_stall_sum']} cycles in "
            "total, past what a predecessor can absorb). Give the replacement at least one row"
        )
    # every control is checked before any list changes
    controls: list[dict[str, int] | None] = []
    for k, row in enumerate(rows):
        sass = str(row["sass"])
        control = row.get("control")
        if row.get("word") is not None:
            # a raw word ships exactly (INLINE_SASS_RAW.md §6): its own control, no seam OR, no assembly;
            # its text must be its decode
            word = int(row["word"])
            control = _asm._control_from_word(word)
            got = _text._decode_words([word])[0]
            if _norm_sass(got) != _norm_sass(sass):
                raise _common.refusal("raw_decode_disagrees",
                    f"raw_decode_disagrees: {label}: row {k}: the raw word {word:032x} "
                    f"decodes to {got.strip()!r} here, not {sass!r}; the two decoders "
                    "must agree before a raw word ships")
            if k == seam_k and waits & ~int(control["wait_mask"]):
                missing = waits & ~int(control["wait_mask"])
                bits = ",".join(str(b) for b in range(6) if (missing >> b) & 1)
                raise _common.refusal("raw_seam_waits",
                    f"raw_seam_waits: {label}: the region's first row is the raw word "
                    f"{word:032x} ({sass!r}), and the region it replaces waited on "
                    f"scoreboard(s) {bits}, which the word does not wait on. A raw word "
                    f"is never changed: add B{bits} to the word's wait mask, or start "
                    "the block with a text row, which then carries the seam"
                    + (" (an LDGSTS guard row never carries it: put the text row "
                       "after the guard rows)" if seam_k else ""))
            controls.append(control)
            continue
        if control is not None:
            assert isinstance(control, dict)
            missing = [name for key, name in _REGION_PIN_FIELDS if key not in control]
            if missing:
                raise ValueError(
                    f"{label}: row {k} ({sass!r}) is pinned but its control does not spell "
                    f"{', '.join(missing)}; a pinned row must give stall, wr_barrier, rd_barrier "
                    "and wait_mask (yield is optional), or use control=null to let the "
                    "scheduler fill it"
                )
            control = {key: int(value) for key, value in control.items()}
            control.setdefault("yield", 1)
            if k == seam_k:
                control["wait_mask"] = control["wait_mask"] | waits
            try:
                _asm._validate_control(control)
            except ValueError as exc:
                raise ValueError(f"{label}: row {k} ({sass!r}): {exc}") from exc
        controls.append(control)
    removed_sass = [decoded[i].strip() for i in range(start, end + 1)]
    removed_origins = list(origins[start:end + 1])
    new_words: list[int] = []
    # prefetch the whole run in one verified batch; misses keep the row's own refusal below
    assembly_context = _asm._prefetch_recipe_words([(0, {"op": "replace_region", "rows": [
        {"sass": row["sass"], "control": control}
        for row, control in zip(rows, controls)
        if row.get("word") is None and row.get("encoding") is None]})], _normalized_regions=True)
    # An encoding row's bits are given (_recipe_region_rows): its text is
    # never assembled, so it must be the word's own decode, here as for a
    # raw word. Checked for every row before any list changes.
    # The word is the given bits with the row's control: a pinned row's
    # span, or the placeholder a SCHED text row gets (stall 1, no yield, no
    # scoreboards, no waits) for the scheduler to fill; the reuse flags are
    # the encoding's own.
    enc_words = {
        k: _cubin.put_control(int(row["encoding"]), dict(
            {"stall": 1, "yield": 0, "wr_barrier": 7, "rd_barrier": 7, "wait_mask": 0},
            **(controls[k] or {})))
        for k, row in enumerate(rows) if row.get("encoding") is not None}
    enc_rows = sorted(enc_words)
    if enc_rows:
        got_texts = _text._decode_words([enc_words[k] for k in enc_rows])
        for k, got in zip(enc_rows, got_texts):
            if _norm_sass(got) != _norm_sass(str(rows[k]["sass"])):
                raise ValueError(
                    f"encoding_decode_disagrees: {label}: row {k}: the encoding "
                    f"{int(rows[k]['encoding']):032x} decodes to {got.strip()!r} here, not "
                    f"{str(rows[k]['sass'])!r}; the row's text must be its word's decode")
    with _asm._batched_oracle_verify(join=True):
        for k, (row, control) in enumerate(zip(rows, controls)):
            sass = str(row["sass"])
            if row.get("word") is not None:
                new_words.append(int(row["word"]))
                continue
            if row.get("encoding") is not None:
                word = enc_words[k]
                if k == seam_k and control is None and waits:
                    word = _asm._set_control_bits(
                        word, wait_mask=_asm._control_from_word(word)["wait_mask"] | waits)
                new_words.append(word)
                continue
            try:
                word = None
                if assembly_context is not None:
                    schema_id, verify = assembly_context
                    word = _S().assembled_words.get((schema_id, sass.strip().rstrip(";"),
                                              _asm._control_memo_key(control), verify))
                if word is None:
                    word = _asm._assemble_sass_word_quiet(sass, control=control)
            except ValueError as exc:
                err = ValueError(f"{label}: row {k} ({sass!r}) did not assemble: {exc}")
                if getattr(exc, "kind", None):          # a named refusal stays named (hidden_desc_pair)
                    err.kind = exc.kind  # type: ignore[attr-defined]
                raise err from exc
            if k == seam_k and control is None and waits:
                # SCHED row: keep seam waits on placeholder so fill_partial never drops them (O3)
                word = _asm._set_control_bits(
                    word, wait_mask=_asm._control_from_word(word)["wait_mask"] | waits)
            new_words.append(word)
    from kerneltools.sassedit.txn import EditTxn as _EditTxn
    sass_items = [str(row["sass"]) for row in rows]
    # stamped even when the region waited nothing: NOSEAM is what tells apply-project, and a later
    # delete's fold (junction.rederived_indices), that every SET but an explicit row's is regenerated
    dropped_seam = not seam_waits
    with _EditTxn.on_lists(words, origins, attrs) as doc:
        if external is not None and waits:
            ext_control = _asm._control_from_word(doc.rows[external.index].word)
            ext_control["wait_mask"] |= waits
            doc.rows[external.index].set_word(
                _text._word_with_control(doc.rows[external.index].word, ext_control),
                keep_decoded=True,
            )
        new_rows = []
        for k, (row, control, word) in enumerate(zip(rows, controls, new_words)):
            base = str(row.get("attrs") or "")
            if k == (seam_k if seam_k >= 0 else 0) and dropped_seam:
                base = _attrs._attrs_with_noseam(base)
            if row.get("word") is not None:
                base = ",".join(_attrs._attr_items(base)
                                + [f"{_common.QRC_RAW_ATTR_PREFIX}{int(row['word']):032x}"])
            row_origin = entry_origin if entry_kept and k == 0 else "new"
            if row.get("stall_only") and control is not None:
                row_attr = _attrs._attrs_with_pin_stall(_attrs._attrs_with_sched_pending(base))
            elif row.get("sb_only") and control is not None:
                row_attr = _attrs._attrs_with_pin_bar(_attrs._attrs_with_sched_pending(base))
            else:
                row_attr = (_attrs._attrs_with_pin(base) if control is not None
                            else _attrs._attrs_with_sched_pending(base))
            new_rows.append(doc.make_row(word, row_origin, row_attr))
        doc.splice(start, end + 1, new_rows)
        doc_words = doc.words()
        doc_origins = doc.origins()
        doc_attrs = doc.attrs()
        _edits._annotate_inserted_branch_targets(doc_words, doc_origins, doc_attrs, start, sass_items)
        for k in range(len(new_rows)):
            doc.rows[start + k].set_attrs(doc_attrs[start + k])
        inserted_range = list(range(start, start + len(rows)))
        defuse_status, defuse_warnings = _defuse._defuse_check_words(
            doc_words, doc_origins, label=label, check_rows=inserted_range
        )
    return {
        "at_index": start,
        "at_pc": start * 16,
        "at_pc_hex": _workspace._pc_hex(start * 16),
        "removed": end - start + 1,
        "inserted": len(rows),
        "removed_origins": removed_origins,
        "removed_sass": removed_sass,
        "wait_union": waits,
        "seam_row": (seam_k if receiver is not None else
                     external.index - end - 1 + len(rows) if external is not None else -1),
        "seam_external": receiver is None,
        "entry_reconvergence": entry_reconvergence,
        # only when a BRA enters: every other report keeps its keys
        **({"entry_branches": entered} if entered else {}),
        "wait_union_hex": f"{waits:#04x}",
        # with seam_waits=false the first row does not inherit the waits: only a tier that regenerates
        # barriers kernel-wide may, and the apply gate refuses the combination that would under-wait
        "seam_waits": bool(seam_waits),
        "seam_wait_union_available": int(seam["wait_union"]),
        "removed_sets": seam["removed_sets"],
        "removed_stall_sum": seam["removed_stall_sum"],
        "sass": sass_items,
        "pinned_rows": [k for k, control in enumerate(controls) if control is not None],
        "attrs": list(attrs[start:start + len(rows)]),
        "defuse_check": defuse_status,
        "defuse_warnings": [str(item["msg"]) for item in defuse_warnings],
    }

# imported last: import cycles are harmless
from kerneltools.sassedit import asm as _asm  # noqa: E402
from kerneltools.sassedit import attrs as _attrs  # noqa: E402
from kerneltools.sassedit import common as _common  # noqa: E402
from kerneltools.sassedit import cubin as _cubin  # noqa: E402
from kerneltools.sassedit import defuse as _defuse  # noqa: E402
from kerneltools.sassedit import edits as _edits  # noqa: E402
from kerneltools.sassedit import jtcopy as _jtcopy  # noqa: E402
from kerneltools.sassedit import project as _project  # noqa: E402
from kerneltools.sassedit import recipe as _recipe  # noqa: E402
from kerneltools.sassedit import text as _text  # noqa: E402
from kerneltools.sassedit import workspace as _workspace  # noqa: E402
from kerneltools.sassedit.edits import _S  # noqa: E402
