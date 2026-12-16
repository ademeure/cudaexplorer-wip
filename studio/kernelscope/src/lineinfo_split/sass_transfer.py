"""Convert external SASS listings to the existing base-relative text editor.

NVIDIA/inline listings use absolute PCs or labels; hsass uses original-row
provenance and the assembler's own branch spelling. Never feed one as the other.
"""
from __future__ import annotations

import re

_LABEL = re.compile(r"^[A-Za-z_.$][\w.$]*:$")
_ORIGIN = re.compile(r"^\[(0x[0-9a-fA-F]+|\d+|NEW)\]\s*", re.I)
_ADDR = re.compile(r"^/\*\s*([0-9a-fA-F]+)\s*\*/\s*")
_CTRL = re.compile(r"^\{[^{}]*\}\s*")
_BRANCH = re.compile(
    r"^(?P<head>(?:@\S+\s+)?(?:"
    r"(?:BRA(?:\.\w+)*|CALL\.REL(?:\.\w+)*)\s+(?:(?:!?U?P\d+|!?UPT|!?PT|~?URZ|~?UR\d+),\s*)*"
    # a register inverted (`BRA.DIV ~UR4, ...`) and BSSY's predicate operand
    # (`BSSY !P1, B2, ...`) as rsi_core.sass_text.PCREL_RE reads them
    # (KNOWN_DEFECTS D152)
    r"|BSSY(?:\.\w+)*\s+(?:!?P\d+,\s*|!?PT,\s*)?B\d+,\s*"
    # WARPSYNC.COLLECTIVE [Rmask,] target and .ALL (no mask): only the
    # .COLLECTIVE forms carry one (kernelbox PCREL_RE; KNOWN_DEFECTS D150)
    r"|WARPSYNC(?:\.\w+)*\.COLLECTIVE(?:\.\w+)*\s+(?:(?:!?P\d+|!?PT|R\d+|RZ),\s*)*"
    r"(?!!?(?:P\d+|PT|R\d+|RZ)\s*;?\s*$)"
    r"|RET\.REL(?:\.\w+)*\s+.*?\s+))"
    r"(?P<target>`\([\w.$]+\)|[\w.$]+|-0x[\da-fA-F]+)\s*$")


def _norm(s):
    return re.sub(r"\s+", " ", s.strip().rstrip(";")).strip()


def parse_listing(text, function=None):
    """Parse one function, retaining controls, PCs, labels and source lines."""
    rows, labels = [], {}
    pending = []
    block_comment = False
    selected = True
    for lineno, raw in enumerate(text.lstrip("\ufeff").splitlines(), 1):
        s = raw.strip()
        header = re.match(r"Function\s*:\s*(\S+)", s)
        section = re.match(r'\.section\s+\.text\.([^,\s]+)', s)
        if header or section:
            selected = (header or section).group(1) == function if function else True
            if function is None and rows:
                raise ValueError("Upload one function at a time.")
            continue
        if not selected:
            continue
        # Keep an address comment; discard other NVIDIA metadata/encoding comments.
        address = _ADDR.match(s)
        addr = int(address.group(1), 16) if address else None
        if address:
            s = s[address.end():]
        clean = ""
        while s:
            if block_comment:
                end = s.find("*/")
                if end < 0:
                    s = ""
                else:
                    s, block_comment = s[end + 2:], False
            else:
                start = s.find("/*")
                if start < 0:
                    clean += s
                    break
                clean += s[:start]
                s, block_comment = s[start + 2:], True
        s = clean.split("//", 1)[0].strip()
        if not s or s.startswith("#"):
            continue
        if _LABEL.fullmatch(s):
            label = s[:-1]
            if label in labels or label in pending:
                raise ValueError(f"Line {lineno}: duplicate label {label}.")
            pending.append(label)
            continue
        if s.startswith(".") or re.fullmatch(r"(?:code for sm_\w+|arch = .*|code version = .*|"
                                               r"producer = .*|host = .*|compile_size = .*|headerflags = .*|Fatbin (?:elf|ptx) code:|=+|[{}])", s):
            continue
        origin = _ORIGIN.match(s)
        if origin:
            token = origin.group(1)
            addr = "NEW" if token.upper() == "NEW" else int(token, 16 if token.lower().startswith("0x") else 10)
            s = s[origin.end():]
        ctrl = _CTRL.match(s)
        span = ctrl.group().strip() if ctrl else ""
        if ctrl:
            s = s[ctrl.end():]
        s = _norm(s)
        if not re.match(r"^(?:@!?U?P(?:\d+|T)\s+)?[A-Z][A-Z0-9_.]*(?:\s|$)", s) or ";" in s:
            raise ValueError(f"Line {lineno}: expected one SASS instruction per line: {s!r}")
        pc = len(rows) * 16
        for label in pending:
            labels[label] = pc
        pending.clear()
        rows.append(dict(addr=addr, sass=s, ctrl=span, line=lineno))
    if block_comment:
        raise ValueError("Unterminated block comment.")
    for label in pending:
        labels[label] = len(rows) * 16
    if not rows:
        raise ValueError("No SASS instructions found for the selected function.")
    return rows, labels


def _resolved(sass, labels):
    m = _BRANCH.match(sass)
    if not m:
        return sass, None
    token = m['target']
    label = token[2:-1] if token.startswith('`(') else token
    if label in labels:
        target = labels[label]
    else:
        try:
            target = int(token, 0)
        except ValueError:
            raise ValueError(f"Unresolved branch target {token!r}.") from None
    return m['head'] + hex(target), target


def normalize_upload(text, base_text, original_insns, *, function, format="listing"):
    """Canonicalize unchanged rows against the real base dump, preserving bytes.

    Address-free listings must have the original row count (positional identity).
    Explicit addresses identify original rows; [NEW] is available for insertions.
    Native hsass already carries the assembler's spelling and is passed through.
    """
    if format == "hsass":
        return text.lstrip("\ufeff")
    if format != "listing":
        raise ValueError("import_format must be listing or hsass")
    rows, labels = parse_listing(text, function)
    base_rows, _ = parse_listing(base_text)
    base = {r['addr']: r for r in base_rows}
    original_rows = []
    original_labels = {}
    pending = []
    for ins in original_insns:
        if ins.label is not None:
            pending.append(ins.label)
        else:
            for label in pending:
                original_labels[label] = ins.addr
            pending.clear()
            original_rows.append(ins)
    for label in pending:
        original_labels[label] = len(original_rows) * 16
    originals = {ins.addr: ins for ins in original_rows}
    if any(r['addr'] is None for r in rows):
        if any(r['addr'] is not None for r in rows) or len(rows) != len(base_rows):
            raise ValueError("Address-free SASS must contain the complete original instruction count. "
                             "For insertions/deletions, retain addresses and use [NEW] for inserted rows.")
        for row, orig in zip(rows, base_rows):
            row['addr'] = orig['addr']
    # Labels refer to positions in the uploaded listing. Convert to original
    # target identities before the existing retargeter moves those identities.
    by_address = {r["addr"]: r for r in rows if r["addr"] != "NEW"}
    seen = set()
    result = []
    for row in rows:
        origin = row['addr']
        if origin != 'NEW':
            if origin not in base or origin in seen:
                raise ValueError(f"Line {row['line']}: unknown or duplicate original address {origin:#x}.")
            seen.add(origin)
        sass, target = _resolved(row['sass'], labels)
        ins = originals.get(origin)
        old_sass = _resolved(_norm(ins.sass), original_labels)[0] if ins else None
        if target is not None:
            token = _BRANCH.match(row['sass'])['target']
            symbolic = token.startswith('`(') or token in labels
            if symbolic:
                target_row = rows[target // 16] if target % 16 == 0 and 0 <= target // 16 < len(rows) else None
            else:
                target_row = by_address.get(target)
            if target_row is None:
                # An unchanged external CALL can target code outside this function.
                if sass == old_sass:
                    stamp = hex(origin)
                    result.append(f"[{stamp}] {row['ctrl'] + ' ' if row['ctrl'] else ''}{base[origin]['sass']} ;")
                    continue
                raise ValueError(f"Line {row['line']}: branch target is outside the uploaded function.")
            target_origin = target_row['addr']
            if origin == 'NEW' or target_origin == 'NEW':
                raise ValueError(f"Line {row['line']}: branches involving [NEW] rows require native hsass offsets.")
            head = _BRANCH.match(sass)['head']
            # Preserve the base's canonical symbolic spelling for an unchanged
            # branch. Changed targets use the assembler's relative displacement.
            if head + hex(target_origin) == old_sass:
                sass = base[origin]['sass']
            else:
                sass = head + hex(target_origin - origin)
        elif sass == old_sass:
            sass = base[origin]['sass']
        stamp = 'NEW' if origin == 'NEW' else hex(origin)
        result.append(f"[{stamp}] {row['ctrl'] + ' ' if row['ctrl'] else ''}{sass} ;")
    return '\n'.join(result) + '\n'
