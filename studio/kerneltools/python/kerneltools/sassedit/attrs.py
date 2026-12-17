"""Row attributes: pins, yield preferences, branch targets, source lines and
offset lists."""
from __future__ import annotations

import re
from rsi_core import ctrl as _ctrl


def _attr_items(attr_text: str) -> list[str]:
    return [item for item in re.split(r"[,+]", attr_text) if item and item not in {"ELIDE", "REQUIRED", "CLOCK_START", "CLOCK_END"}]


def _offset_attr_items(attr_text: str) -> list[str]:
    """Attr tokens minus the workflow-internal SCHED, NOSEAM, BRTGT= and SRC= markers."""
    return [
        item
        for item in _attr_items(attr_text)
        if item != _common.QRC_SCHED_PENDING_ATTR
        and item != _common.QRC_SCHED_PIN_ATTR
        and item != _common.QRC_SCHED_PIN_STALL_ATTR
        and item != _common.QRC_SCHED_PIN_BAR_ATTR
        and item != _common.QRC_NOSEAM_ATTR
        and item != _common.QRC_REUSE_AUTO_ATTR
        and item not in _common.QRC_YIELD_PREF_ATTRS
        and not item.startswith(_common.QRC_BRANCH_TARGET_ATTR_PREFIX)
        and not item.startswith(_common.QRC_SRC_ATTR_PREFIX)
        and not item.startswith(_common.QRC_COPYOF_ATTR_PREFIX)
        and not item.startswith(_common.QRC_RAW_ATTR_PREFIX)
        and not item.startswith(("AUTOSEAM=", "AUTOSEAM_END=", "JUNCTION="))
        and item != "ELIDE"
        and item != "REQUIRED"
        and item not in ("CLOCK_START", "CLOCK_END")
        and not _jtcopy.is_marker(item)
    ]


def _attrs_raw_word(attr_text: str) -> int | None:
    for item in _attr_items(attr_text):
        if item.startswith(_common.QRC_RAW_ATTR_PREFIX):
            return int(item[len(_common.QRC_RAW_ATTR_PREFIX):], 16)
    return None


# common.QRC_COPYOF_ATTR_PREFIX
_COPYOF_RE = re.compile(r"^COPYOF=(0x[0-9a-f]+)$")


def _copyof_value(item: str) -> int | None:
    """The input origin a well-formed ``COPYOF=`` token names, or None."""
    m = _COPYOF_RE.match(item)
    if m is None:
        return None
    v = int(m.group(1), 16)
    return v if v % 16 == 0 else None


def _copy_of_rows(origins: list[str], attrs: list[str]) -> dict[int, int]:
    """``{row: input origin it copies}`` from origin=new rows' ``COPYOF``: the dual copy's map the
    pristine waiver checks."""
    out: dict[int, int] = {}
    for row, (origin, attr_text) in enumerate(zip(origins, attrs)):
        if origin != "new" or _common.QRC_COPYOF_ATTR_PREFIX not in (attr_text or ""):
            continue
        for item in _attr_items(attr_text):
            v = _copyof_value(item)
            if v is not None:
                out[row] = v
    return out


def _attrs_have_sched_pending(attr_text: str) -> bool:
    return _common.QRC_SCHED_PENDING_ATTR in _attr_items(attr_text)


def _attrs_with_sched_pending(attr_text: str) -> str:
    items = _attr_items(attr_text)
    if _common.QRC_SCHED_PENDING_ATTR not in items:
        items.append(_common.QRC_SCHED_PENDING_ATTR)
    return ",".join(items)


def _attrs_with_exit(attr_text: str) -> str:
    """``attr_text`` with the EXIT offset-list attr, once: cuda-edit refuses a name given twice, its
    alias EXIT_INSTR_OFFSETS included."""
    items = _attr_items(attr_text)
    if not any(_common.MAP_OFFSET_ATTR_CANONICAL.get(item) == "EXIT_INSTR_OFFSETS" for item in items):
        items.append("EXIT")
    return ",".join(items)


def _attrs_have_noseam(attr_text: str) -> bool:
    return _common.QRC_NOSEAM_ATTR in _attr_items(attr_text)


def _attrs_with_noseam(attr_text: str) -> str:
    items = _attr_items(attr_text)
    if _common.QRC_NOSEAM_ATTR not in items:
        items.append(_common.QRC_NOSEAM_ATTR)
    return ",".join(items)


def _attrs_have_pin(attr_text: str) -> bool:
    return _common.QRC_SCHED_PIN_ATTR in _attr_items(attr_text)


def _explicit_row(origin: str, attr_text: str) -> bool:
    """A row every fill tier pins, SETs included: a PIN row, or an origin-new row with no SCHED mark (an
    insert with explicit control, or a row an earlier apply filled and baked, which the cleared marker
    makes indistinguishable). The cost is a possible tier-2 refusal, never a silently altered row."""
    return (origin == "new" and not _attrs_have_sched_pending(attr_text)) or _attrs_have_pin(attr_text)


def _attrs_with_pin(attr_text: str) -> str:
    items = [item for item in _attr_items(attr_text) if item != _common.QRC_SCHED_PENDING_ATTR]
    if _common.QRC_SCHED_PIN_ATTR not in items:
        items.append(_common.QRC_SCHED_PIN_ATTR)
    return ",".join(items)


def _attrs_without_pin(attr_text: str) -> str:
    return ",".join(item for item in _attr_items(attr_text) if item != _common.QRC_SCHED_PIN_ATTR)


def _attrs_have_pin_stall(attr_text: str) -> bool:
    return _common.QRC_SCHED_PIN_STALL_ATTR in _attr_items(attr_text)


def _attrs_with_pin_stall(attr_text: str) -> str:
    items = _attr_items(attr_text)
    if _common.QRC_SCHED_PIN_STALL_ATTR not in items:
        items.append(_common.QRC_SCHED_PIN_STALL_ATTR)
    return ",".join(items)


def _attrs_without_pin_stall(attr_text: str) -> str:
    return ",".join(item for item in _attr_items(attr_text) if item != _common.QRC_SCHED_PIN_STALL_ATTR)


def _attrs_have_pin_bar(attr_text: str) -> bool:
    return _common.QRC_SCHED_PIN_BAR_ATTR in _attr_items(attr_text)


def _attrs_with_pin_bar(attr_text: str) -> str:
    items = _attr_items(attr_text)
    if _common.QRC_SCHED_PIN_BAR_ATTR not in items:
        items.append(_common.QRC_SCHED_PIN_BAR_ATTR)
    return ",".join(items)


def _attrs_without_pin_bar(attr_text: str) -> str:
    return ",".join(item for item in _attr_items(attr_text) if item != _common.QRC_SCHED_PIN_BAR_ATTR)


def _attrs_yield_pref(attr_text: str) -> int | None:
    """The row's yield preference, or None; two on one row refuse."""
    found = [_common.QRC_YIELD_PREF_ATTRS[item] for item in _attr_items(attr_text)
             if item in _common.QRC_YIELD_PREF_ATTRS]
    if len(found) > 1:
        raise ValueError(
            f"attrs {attr_text!r} carry two yield preferences; a row takes "
            f"one of {', '.join(_common.QRC_YIELD_PREF_ATTRS)}")
    return found[0] if found else None


def _attrs_without_yield_pref(attr_text: str) -> str:
    return ",".join(item for item in _attr_items(attr_text) if item not in _common.QRC_YIELD_PREF_ATTRS)


def _attrs_have_reuse_auto(attr_text: str) -> bool:
    return _common.QRC_REUSE_AUTO_ATTR in _attr_items(attr_text)


def _attrs_without_reuse_auto(attr_text: str) -> str:
    return ",".join(item for item in _attr_items(attr_text) if item != _common.QRC_REUSE_AUTO_ATTR)


def _apply_yield_prefs(his: list[int], prefs: dict[int, int],
                       texts: list[str] | None = None,
                       hard_rule=None) -> list[int]:
    """Set each preferred yield bit after its stall was filled. A row ``hard_rule`` (sass_sched
    yield_predict) decides keeps the engine's bit: a counted warp filter's ATOM must stay y=1."""
    out = list(his)
    for idx, pref in prefs.items():
        hi = out[idx]
        stall = _ctrl.get(hi, "stall", hi=True)
        reuse = _ctrl.get(hi, "reuse", hi=True)
        if hard_rule is not None and texts is not None:
            root = texts[idx].split(" ", 1)[0].split(".", 1)[0]
            if root.startswith("@"):
                root = texts[idx].split(" ", 2)[1].split(".", 1)[0]
            if hard_rule(root, stall, reuse) is not None:
                continue
        if pref == 0 and 2 <= stall <= 11 and not reuse:
            hi = _ctrl.put(hi, "yield", 0, hi=True)
        elif pref == 1 and 1 <= stall <= 11:
            hi = _ctrl.put(hi, "yield", 1, hi=True)
        out[idx] = hi
    return out


def _yield_hard_rule():
    """The scheduler's deterministic yield rule once the engine put it on sys.path, else None."""
    try:
        import sass_sched  # on sys.path with the engine
    except Exception:
        return None
    return sass_sched.yield_hard_rule


def _attrs_without_sched_pending(attr_text: str) -> str:
    # BRTGT= anchors stay so retarget can re-run. NOSEAM goes with SCHED: once the tier derived this
    # row's waits, keeping it would refuse every later edit of the kernel
    return ",".join(
        item for item in _attr_items(attr_text)
        if item != _common.QRC_SCHED_PENDING_ATTR and item != _common.QRC_NOSEAM_ATTR
    )


def _attrs_branch_target(attr_text: str) -> int | None:
    """The BRTGT= anchor (the target's origin pc), or None."""
    for item in _attr_items(attr_text):
        if item.startswith(_common.QRC_BRANCH_TARGET_ATTR_PREFIX):
            if item.startswith(_common.QRC_BRANCH_TARGET_ATTR_PREFIX + "@"):
                return None  # rel form: _attrs_branch_anchor_rel
            try:
                return int(item[len(_common.QRC_BRANCH_TARGET_ATTR_PREFIX):], 0)
            except ValueError:
                return None
    return None


def _attrs_branch_anchor_rel(attr_text: str) -> tuple[int, str] | None:
    for item in _attr_items(attr_text):
        if item.startswith(_common.QRC_BRANCH_TARGET_ATTR_PREFIX + "@"):
            body = item[len(_common.QRC_BRANCH_TARGET_ATTR_PREFIX) + 1:]
            delta_s, _, sha8 = body.partition(":")
            try:
                return int(delta_s, 10), sha8
            except ValueError:
                return None
    return None


def _row_text_sha8(decoded_text: str) -> str:
    import hashlib as _hl
    return _hl.sha256(decoded_text.strip().rstrip(";").strip().encode()).hexdigest()[:8]


def _restamped_anchor_sha8(sha8: str, old_target_text: str, new_target_text: str) -> str:
    """The fingerprint a ``BRTGT=@delta:sha8`` anchor carries once a pass re-encoded the row it names (a
    link of a chain of new branches whose own target moved): the new text's where the anchor held the
    old text, and unchanged where it did not, so a stale anchor stays stale and the strict retarget still
    refuses it."""
    return _row_text_sha8(new_target_text) if sha8 == _row_text_sha8(old_target_text) else sha8


def _attrs_with_branch_anchor_rel(attr_text: str, delta_rows: int, sha8: str) -> str:
    items = [item for item in _attr_items(attr_text)
             if not item.startswith(_common.QRC_BRANCH_TARGET_ATTR_PREFIX)]
    items.append(f"{_common.QRC_BRANCH_TARGET_ATTR_PREFIX}@{delta_rows}:{sha8}")
    return ",".join(items)


def _attrs_with_branch_target(attr_text: str, target_old_pc: int) -> str:
    items = [
        item
        for item in _attr_items(attr_text)
        if not item.startswith(_common.QRC_BRANCH_TARGET_ATTR_PREFIX)
    ]
    items.append(f"{_common.QRC_BRANCH_TARGET_ATTR_PREFIX}0x{target_old_pc:x}")
    return ",".join(items)


def _attrs_without_branch_target(attr_text: str) -> str:
    return ",".join(
        item
        for item in _attr_items(attr_text)
        if not item.startswith(_common.QRC_BRANCH_TARGET_ATTR_PREFIX)
    )


# `<line>` or `<line>:<file>`
_SRC_ATTR_VALUE_RE = re.compile(r"^([1-9][0-9]*)(?::([A-Za-z0-9._-]+))?$")
# a plain basename in the attr-safe charset
_SRC_FILE_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def _attrs_src(attr_text: str) -> tuple[int, str | None] | None:
    """(line, file | None) of the SRC= tag, or None; a malformed one is no tag, so the map skips the row
    (fail closed)."""
    for item in _attr_items(attr_text):
        if item.startswith(_common.QRC_SRC_ATTR_PREFIX):
            m = _SRC_ATTR_VALUE_RE.match(item[len(_common.QRC_SRC_ATTR_PREFIX):])
            if m is None:
                return None
            return int(m.group(1)), m.group(2)
    return None


def _attrs_src_origin(attr_text: str) -> int | None:
    """The input row whose source a new delay carrier inherits, or None."""
    for item in _attr_items(attr_text):
        if re.fullmatch(r"SRC=@0x[0-9a-f]+", item):
            origin = int(item.split('@', 1)[1], 16)
            if origin % 16 == 0:
                return origin
    return None


def _attrs_with_src(attr_text: str, line: int, file: str | None) -> str:
    items = [item for item in _attr_items(attr_text) if not item.startswith(_common.QRC_SRC_ATTR_PREFIX)]
    value = f"{int(line)}:{file}" if file else f"{int(line)}"
    items.append(f"{_common.QRC_SRC_ATTR_PREFIX}{value}")
    return ",".join(items)


def _map_new_row_attrs(tokens: list[str], context: str, orig_len: int | None = None) -> list[str]:
    """The canonical offset-list attrs of a .map ``new`` line's ``tokens``, which may also name, once,
    the input row the new row copies verbatim (``COPYOF=0x<origin>``, cuda-edit's
    Instruction::copy_of). With ``orig_len``, the original body's length in bytes, the origin must be
    one of its instructions, as cuda-edit apply requires."""
    copies = [t for t in tokens if t.startswith(_common.QRC_COPYOF_ATTR_PREFIX)]
    if len(copies) > 1:
        raise ValueError(f"{context}: more than one {_common.QRC_COPYOF_ATTR_PREFIX}")
    if copies and _copyof_value(copies[0]) is None:
        raise ValueError(f"{context}: bad copy origin `{copies[0]}`; want "
                         f"{_common.QRC_COPYOF_ATTR_PREFIX}0x<origin>, 16-byte aligned, lowercase hex")
    if copies and orig_len is not None and _copyof_value(copies[0]) >= orig_len:
        raise ValueError(f"{context}: copy origin {_copyof_value(copies[0]):#x} is no instruction of "
                         f"the original body ({orig_len:#x} bytes)")
    return _canonical_offset_attrs([t for t in tokens if t not in copies], context)


def _canonical_offset_attrs(attrs: list[str], context: str) -> list[str]:
    seen: dict[str, str] = {}
    out: list[str] = []
    for attr in attrs:
        canonical = _common.MAP_OFFSET_ATTR_CANONICAL.get(attr)
        if canonical is None:
            raise ValueError(f"{context}: unknown offset-list attribute `{attr}`")
        if canonical in seen:
            raise ValueError(
                f"{context}: duplicate offset-list attribute `{attr}` "
                f"(already specified as `{seen[canonical]}`)"
            )
        seen[canonical] = attr
        out.append(canonical)
    return out


# call-time imports at the bottom break the cycles
from kerneltools.sassedit import common as _common  # noqa: E402
from kerneltools.sassedit import jtcopy as _jtcopy  # noqa: E402
