"""Jump-table copies in a recipe: the ``insert`` op's ``jump_tables``,
``jump_table_offset`` and ``copy_origins``, and the ``jump_table_run`` op,
lowered to the ``.map`` lines cuda-edit reads (cudaparsers/EDITING.md 4d).

A duplicated body that keeps a real ``BRX`` in its copy needs that ``BRX`` to
read its own run of ``.nv.constant2.<kernel>``: cuda-edit
doubles the section, writes the copy's run at the original's plus S, and
adds the copy ``BRX``'s EIATTR_INDIRECT_BRANCH_TARGETS record. The recipe
names the copy's rows by index inside the insert op, because only
apply-project knows each row's final offset (the scheduler may add NOP rows
after the op ran). So the op leaves ROW MARKERS, which travel with their rows
through every later pass, and the ``.map`` writer turns them into offsets:

    JTCOPY=<brx>          the copy BRX of the original BRX at input pc <brx>
    JTOFF=<S>             the S the caller added to the copied LDC
    JTTGT=<brx>:<k>       target k (record order) of that copy BRX
    COPYOF=<origin>       this inserted row is the copy of the input row <origin>
    JTRUN=<offset>        an input BRX (origin row) reads the run at <offset>

``JTCOPY``/``JTOFF``/``JTTGT``/``COPYOF`` sit on inserted rows only,
``JTRUN`` on an original row only. None of them is a cuda-edit offset-list
attribute (``attrs._offset_attr_items`` strips them), and a recipe's own
``attrs`` cannot carry them: the ops write them.

The ``.map`` lines (``map_header_lines``):

    jtcopy <brx> <16*copy row> <16*target row 0> ... <16*target row n-1>
    jtcopy-offset <S>
    jtrun <brx origin> <offset>

THE SEAMS for the scheduler of record: ``declarations`` (the
parsed set, rows and S), ``copy_row_map`` (``{copy row: the input origin it
copies}``, the map through which the scheduler derives a copy BRX's
landings from the original's), ``copy_landings`` (the declared landings,
an equality cross-check only, never the proof), and ``parse_reports``
(cuda-edit's ``jtcopy@1`` records, which apply-project relays on its
output and notes as the session fact ``jtcopy``).

A recipe's declarations are checked against the dump's cubin when the
``edit`` verb applies it (``check_program``: cuda-edit's own refusals,
early, plus the copy row map against the record); cuda-edit checks them
again, and the jump-table gate (jumptables.py) judges the bytes it wrote.
A ``jump_table_run`` offset must come from cuda-edit's ``jtcopy@1`` line:
the runs of a doubled table repeat, and a declared run's bytes are all
anyone can check, so a run named by guess could pair a BRX with the other
half's words."""
from __future__ import annotations

import json
import re

__all__ = ["COPY_ATTR_PREFIX", "OFFSET_ATTR_PREFIX", "TARGET_ATTR_PREFIX",
           "COPYOF_ATTR_PREFIX", "RUN_ATTR_PREFIX", "REPORT_TAG", "is_marker",
           "is_new_row_marker", "is_origin_row_marker", "check_marker", "mark_insert",
           "mark_run", "declarations", "copy_row_map", "copy_landings",
           "map_header_lines", "check_program", "report_lines", "parse_reports", "run_ops",
           "has_markers"]

COPY_ATTR_PREFIX = "JTCOPY="
OFFSET_ATTR_PREFIX = "JTOFF="
TARGET_ATTR_PREFIX = "JTTGT="
COPYOF_ATTR_PREFIX = "COPYOF="
RUN_ATTR_PREFIX = "JTRUN="
#: cuda-edit apply's stdout line for a kernel that copied jump tables
REPORT_TAG = "jtcopy@1"

_HEX = r"0x[0-9a-f]+"
_COPY_RE = re.compile(r"^JTCOPY=(%s)$" % _HEX)
_OFFSET_RE = re.compile(r"^JTOFF=(%s)$" % _HEX)
_TARGET_RE = re.compile(r"^JTTGT=(%s):(\d+)$" % _HEX)
_COPYOF_RE = re.compile(r"^COPYOF=(%s)$" % _HEX)
_RUN_RE = re.compile(r"^JTRUN=(%s)$" % _HEX)
_NEW_ROW = (COPY_ATTR_PREFIX, OFFSET_ATTR_PREFIX, TARGET_ATTR_PREFIX, COPYOF_ATTR_PREFIX)


def is_new_row_marker(item: str) -> bool:
    return item.startswith(_NEW_ROW)


def is_origin_row_marker(item: str) -> bool:
    return item.startswith(RUN_ATTR_PREFIX)


def is_marker(item: str) -> bool:
    return is_new_row_marker(item) or is_origin_row_marker(item)


def has_markers(attrs: list[str]) -> bool:
    """Might any row carry a marker? A substring test, so a program with
    none (every program but a copy's) pays no parse."""
    return any(a and ("JT" in a or COPYOF_ATTR_PREFIX in a) for a in attrs)


def _parse(item: str):
    """``(kind, value...)`` of a well-formed marker, None for none; a 16-byte
    aligned pc, a 4-byte aligned run (ValueError otherwise)."""
    for kind, rx in (("copy", _COPY_RE), ("offset", _OFFSET_RE), ("target", _TARGET_RE),
                     ("copyof", _COPYOF_RE), ("run", _RUN_RE)):
        m = rx.match(item)
        if m is None:
            continue
        v = int(m.group(1), 16)
        if kind in ("copy", "target", "copyof") and v % 16:
            raise ValueError(f"jump-table attr `{item}`: the pc is not 16-byte aligned")
        if kind == "run" and v % 4:
            raise ValueError(f"jump-table attr `{item}`: a run is 4-byte aligned")
        return (kind, v, int(m.group(2))) if kind == "target" else (kind, v)
    if is_marker(item):
        raise ValueError(f"bad jump-table attr `{item}`")
    return None


def check_marker(item: str, idx: int) -> None:
    """Refuse a malformed marker (the provenance check calls this)."""
    try:
        _parse(item)
    except ValueError as exc:
        raise ValueError(f"instruction {idx}: {exc}") from None


def _root(text: str) -> str:
    """A row's opcode root, guard and modifiers dropped (``@P0 BRX.U`` -> BRX)."""
    parts = (text or "").split(";", 1)[0].split()
    if parts and parts[0].startswith("@"):
        parts = parts[1:]
    return parts[0].split(".", 1)[0] if parts else ""


def _hex(v: int) -> str:
    return f"0x{v:x}"


def _int(value: object, field: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{field} must be an integer, not boolean")
    if isinstance(value, int):
        v = value
    elif isinstance(value, str):
        try:
            v = int(value, 0)
        except ValueError as exc:
            raise ValueError(f"{field} must be an integer literal, got {value!r}") from exc
    else:
        raise ValueError(f"{field} must be an integer literal, got {value!r}")
    if v < 0:
        raise ValueError(f"{field} must not be negative, got {value!r}")
    return v


def _add(attrs: list[str], row: int, item: str) -> None:
    from kerneltools.sassedit import attrs as _attrs
    items = _attrs._attr_items(attrs[row])
    if item not in items:
        items.append(item)
    attrs[row] = ",".join(items)


def mark_insert(op: dict, op_index: int, start: int, attrs: list[str],
                new_texts: list[str]) -> list[dict]:
    """Lower an insert op's ``jump_tables`` (``[{"brx", "row", "targets"}]``,
    row and targets indices into its ``instructions``), ``jump_table_offset``
    (S, required with them) and ``copy_origins`` (one entry per instruction:
    the input origin the row copies, or null; required with them) onto the
    rows it just inserted at ``start`` (``new_texts``: their decoded texts, in
    op order). Refuses a marker in the op's own ``attrs``.
    -> the op report's ``jump_tables`` entries."""
    from kerneltools.sassedit import attrs as _attrs
    count = len(new_texts)
    where0 = f"recipe operation {op_index}"
    for k in range(count):
        smuggled = [i for i in _attrs._attr_items(attrs[start + k]) if is_marker(i)]
        if smuggled:
            raise ValueError(
                f"{where0}: attrs[{k}] carries the reserved jump-table marker(s) "
                f"{', '.join(smuggled)}; name a copy's jump tables with jump_tables, "
                f"jump_table_offset and copy_origins, a run with a jump_table_run op")
    tables = op.get("jump_tables")
    offset = op.get("jump_table_offset")
    origins = op.get("copy_origins")
    if origins is not None:
        if not isinstance(origins, list) or len(origins) != count:
            raise ValueError(f"{where0}: copy_origins must list one entry per inserted "
                             f"instruction ({count}): the input origin it copies, or null")
        for k, o in enumerate(origins):
            if o is None:
                continue
            pc = _int(o, f"{where0} copy_origins[{k}]")
            if pc % 16:
                raise ValueError(f"{where0}: copy_origins[{k}] 0x{pc:x} is not 16-byte aligned")
            _add(attrs, start + k, COPYOF_ATTR_PREFIX + _hex(pc))
    if tables is None:
        if offset is not None:
            raise ValueError(f"{where0}: jump_table_offset needs jump_tables")
        return []
    if not isinstance(tables, list) or not tables:
        raise ValueError(f"{where0}: jump_tables must be a non-empty list")
    if offset is None:
        raise ValueError(f"{where0}: jump_tables needs jump_table_offset (the S added to each "
                         "copied jump-table LDC; cuda-edit checks it is its own)")
    if origins is None:
        raise ValueError(f"{where0}: jump_tables needs copy_origins (the input origin each "
                         "inserted row copies, null for a row of your own): the scheduler of "
                         "record derives a copy BRX's landings through that map")
    s = _int(offset, f"{where0} jump_table_offset")
    seen_brx: set = set()
    seen_row: set = set()
    out = []
    for n, t in enumerate(tables):
        where = f"{where0} jump_tables[{n}]"
        if not isinstance(t, dict) or set(t) - {"brx", "row", "targets"} \
                or not {"brx", "row", "targets"} <= set(t):
            raise ValueError(f"{where}: want an object with brx, row and targets")
        brx = _int(t["brx"], f"{where} brx")
        if brx % 16:
            raise ValueError(f"{where}: brx 0x{brx:x} is not 16-byte aligned")
        row = _int(t["row"], f"{where} row")
        targets = t["targets"]
        if not isinstance(targets, list) or not targets:
            raise ValueError(f"{where}: targets must be a non-empty list of row indices")
        targets = [_int(x, f"{where} targets[{k}]") for k, x in enumerate(targets)]
        for r in [row] + targets:
            if not 0 <= r < count:
                raise ValueError(f"{where}: row {r} is outside the op's {count} instructions")
        if brx in seen_brx:
            raise ValueError(f"{where}: the BRX at 0x{brx:x} is copied twice")
        if row in seen_row:
            raise ValueError(f"{where}: row {row} is the copy of two BRXs")
        seen_brx.add(brx)
        seen_row.add(row)
        if _root(new_texts[row]) not in ("BRX", "BRXU"):
            raise ValueError(f"{where}: row {row} ({new_texts[row]!r}) is not a BRX/BRXU")
        if origins[row] is None or _int(origins[row], "copy_origins") != brx:
            raise ValueError(f"{where}: copy_origins[{row}] is {origins[row]!r}; the copy of the "
                             f"BRX at 0x{brx:x} must name it")
        _add(attrs, start + row, COPY_ATTR_PREFIX + _hex(brx))
        _add(attrs, start + row, OFFSET_ATTR_PREFIX + _hex(s))
        for k, r in enumerate(targets):
            _add(attrs, start + r, f"{TARGET_ATTR_PREFIX}{_hex(brx)}:{k}")
        out.append({"brx": _hex(brx), "row": row, "targets": targets})
    return out


def mark_run(op: dict, op_index: int, idx: int, origins: list[str], attrs: list[str],
             words_decoded: list[str]) -> dict:
    """Lower a ``jump_table_run`` op (``offset``, on the BRX row ``idx`` its
    ``origin`` picked) onto that row. A second run for the same BRX refuses."""
    from kerneltools.sassedit import attrs as _attrs
    where = f"recipe operation {op_index} (jump_table_run)"
    if "offset" not in op:
        raise ValueError(f"{where}: needs offset (the run's byte offset, from jtcopy@1)")
    off = _int(op["offset"], f"{where} offset")
    if off % 4:
        raise ValueError(f"{where}: offset 0x{off:x} is not 4-byte aligned")
    if origins[idx] == "new":
        raise ValueError(f"{where}: row {idx} is an inserted row; a run belongs to an input BRX")
    if _root(words_decoded[idx]) not in ("BRX", "BRXU"):
        raise ValueError(f"{where}: row {idx} ({words_decoded[idx]!r}) is not a BRX/BRXU")
    items = _attrs._attr_items(attrs[idx])
    had = [i for i in items if i.startswith(RUN_ATTR_PREFIX)]
    if had:
        raise ValueError(f"{where}: the BRX at origin {origins[idx]} already declares its run "
                         f"({had[0]})")
    attrs[idx] = ",".join(items + [RUN_ATTR_PREFIX + _hex(off)])
    return {"index": op_index, "op": "jump_table_run", "at_index": idx,
            "origin": origins[idx], "offset": _hex(off)}


def declarations(origins: list[str], attrs: list[str], *, label: str = "") -> dict | None:
    """The rows' declarations, parsed (THE SEAM), or None when there are
    none: ``{"copies": [{"brx": input pc, "row": copy row, "targets": [rows
    in record order]}] (by row), "offset": S | None, "runs": {input BRX pc:
    run offset}, "copy_of": {row: input origin}}``. Refuses (ValueError) an
    inconsistent set: a marker on the wrong kind of row, a BRX copied by
    two rows, a copy whose targets are not 0..n-1 each once (a later edit
    deleted one), targets or an S with no copy, two S values, a run declared
    twice, two rows that copy one input row."""
    from kerneltools.sassedit import attrs as _attrs
    if not has_markers(attrs):
        return None
    at = f"{label}: " if label else ""
    copies: dict[int, int] = {}
    targets: dict[int, dict[int, int]] = {}
    offsets: dict[int, int] = {}
    runs: dict[int, int] = {}
    copy_of: dict[int, int] = {}
    copied: dict[int, int] = {}
    for row, (origin, text) in enumerate(zip(origins, attrs)):
        for item in _attrs._attr_items(text):
            try:
                tok = _parse(item)
            except ValueError as exc:
                raise ValueError(f"{at}row {row}: {exc}") from None
            if tok is None:
                continue
            kind = tok[0]
            if kind == "run":
                if origin == "new":
                    raise ValueError(f"{at}row {row} declares a jump-table run but is an "
                                     "inserted row")
                b = int(origin, 0)
                if b in runs:
                    raise ValueError(f"{at}the BRX at {origin} declares two runs")
                runs[b] = tok[1]
                continue
            if origin != "new":
                raise ValueError(f"{at}row {row} (origin {origin}) carries `{item}`, which only "
                                 "an inserted row may")
            if kind == "copy":
                if tok[1] in copies:
                    raise ValueError(f"{at}two rows ({copies[tok[1]]} and {row}) are the copy of "
                                     f"the BRX at 0x{tok[1]:x}")
                if row in copies.values():
                    raise ValueError(f"{at}row {row} is the copy of two BRXs")
                copies[tok[1]] = row
            elif kind == "offset":
                offsets.setdefault(tok[1], row)
            elif kind == "target":
                got = targets.setdefault(tok[1], {})
                if tok[2] in got:
                    raise ValueError(f"{at}rows {got[tok[2]]} and {row} are both target {tok[2]} "
                                     f"of the copy of the BRX at 0x{tok[1]:x}")
                got[tok[2]] = row
            else:
                if row in copy_of:
                    raise ValueError(f"{at}row {row} names two input rows it copies")
                if tok[1] in copied:
                    raise ValueError(f"{at}rows {copied[tok[1]]} and {row} both copy the input "
                                     f"row 0x{tok[1]:x}")
                copy_of[row], copied[tok[1]] = tok[1], row
    if len(offsets) > 1:
        raise ValueError(f"{at}the copies name more than one jump_table_offset: "
                         + " ".join(_hex(s) for s in sorted(offsets)))
    off_rows = set(offsets.values())
    stray = sorted(r for r in off_rows if r not in copies.values())
    if stray:
        raise ValueError(f"{at}row {stray[0]} names a jump_table_offset but copies no BRX")
    out = []
    for brx in sorted(set(copies) | set(targets)):
        if brx not in copies:
            raise ValueError(f"{at}the copy of the BRX at 0x{brx:x} has targets but no BRX row")
        got = targets.get(brx, {})
        if not got or sorted(got) != list(range(len(got))):
            raise ValueError(f"{at}the copy of the BRX at 0x{brx:x} names targets "
                             f"{sorted(got)}, not 0..n-1 each once")
        out.append({"brx": brx, "row": copies[brx], "targets": [got[k] for k in range(len(got))]})
    if not out and not runs and not copy_of:
        return None
    return {"copies": sorted(out, key=lambda c: c["row"]),
            "offset": next(iter(offsets)) if offsets else None,
            "runs": dict(sorted(runs.items())), "copy_of": copy_of}


def copy_row_map(origins: list[str], attrs: list[str]) -> dict[int, int]:
    """``{inserted row: the input origin it copies}`` (``COPYOF``): the map
    the scheduler of record derives a copy BRX's landings through. {} when
    there is none; ValueError when the markers are inconsistent."""
    d = declarations(origins, attrs)
    return dict(d["copy_of"]) if d else {}


def copy_landings(origins: list[str], attrs: list[str]) -> dict[int, tuple[int, ...]]:
    """``{16 * copy BRX row: (16 * target row, ...)}``: the landings the
    recipe DECLARED for each copy BRX, on the edited program's 16*row grid.
    An equality cross-check for the landings the scheduler derives, never
    the proof. {} when there are none; ValueError when inconsistent."""
    d = declarations(origins, attrs)
    if not d:
        return {}
    return {16 * c["row"]: tuple(16 * t for t in c["targets"]) for c in d["copies"]}


def map_header_lines(origins: list[str], attrs: list[str]) -> list[str]:
    """The ``.map`` header lines the rows' markers declare (``declarations``
    refuses an inconsistent set); [] when there are none."""
    d = declarations(origins, attrs)
    if not d:
        return []
    lines = ["jtcopy " + " ".join([_hex(c["brx"])] + [_hex(16 * r) for r in
                                                      [c["row"]] + c["targets"]])
             for c in d["copies"]]
    if d["offset"] is not None:
        lines.append(f"jtcopy-offset {_hex(d['offset'])}")
    lines += [f"jtrun {_hex(b)} {_hex(r)}" for b, r in d["runs"].items()]
    return lines


def check_program(origins: list[str], attrs: list[str], words: list[int],
                  cubin_data: bytes, kernel: str, *, label: str) -> dict | None:
    """The edited program's declarations (``declarations``), refused
    (ValueError) before anything is applied when the dump's cubin cannot
    serve them, as cuda-edit would refuse them: a copied BRX with no input
    record or two, a copy row that is not a BRX/BRXU of the original's
    kind, a target count other than the record's, an arch with no verified
    BRX immediate layout, a ``jump_table_offset`` that is not S, a doubled
    table past 0x8000, a run declared where the input does not hold its
    BRX's entries, a copied BRX whose run is found more than once and not
    declared. And the copy row map against the record: each copy target
    copies the input row the record lists at its place, and every copied
    origin is a row of the input kernel."""
    from kerneltools.sassedit import jumptables as _jt
    d = declarations(origins, attrs, label=label)
    if not d:
        return None
    if not d["copies"] and not d["runs"]:
        # a copy row map alone (every dual copy carries one, the compare
        # chain's too): no table to judge it against
        return d
    try:
        tables = _jt.kernel_jump_tables(cubin_data)
    except ValueError as exc:
        raise ValueError(f"{label}: the dump's cubin jump-table records cannot be read "
                         f"({exc})") from None
    base = tables.get(kernel)
    if base is None or base.get("table") is None:
        raise ValueError(f"{label}: the recipe declares jump-table copies or runs, but {kernel} "
                         "has no EIATTR_INDIRECT_BRANCH_TARGETS record and .nv.constant2 in "
                         "the dump's cubin")
    sm = _jt.cubin_sm(bytes(cubin_data))
    text_len = len(base["text"])
    for row, o in sorted(d["copy_of"].items()):
        if o >= text_len:
            raise ValueError(f"{label}: row {row} copies the input row 0x{o:x}, past the kernel's "
                             f"0x{text_len:x} bytes")
    found, why = _jt.input_runs(base, sm, d["runs"], kernel)
    for b in d["runs"]:
        if b in why:
            raise ValueError(f"{label}: {why[b]}")
    records: dict[int, list] = {}
    for b, ts in base["records"]:
        records.setdefault(b, []).append(list(ts))
    for c in d["copies"]:
        b, row = c["brx"], c["row"]
        at = f"{label}: the copy of the BRX at 0x{b:x} (row {row})"
        if b not in records:
            raise ValueError(f"{at}: the input has no jump-table record there (its records: "
                             + (" ".join(_hex(r) for r in sorted(records)) or "none") + ")")
        if len(records[b]) > 1:
            raise ValueError(f"{at}: the input has {len(records[b])} records there")
        want = _jt.brx_kind(base["text"][b:b + 16])
        got = _jt.brx_kind(int(words[row]).to_bytes(16, "little")) if row < len(words) else None
        if want is None or got != want:
            raise ValueError(f"{at} is {got or 'no BRX/BRXU'}, not a {want or 'BRX'} like the "
                             "original")
        if _jt.brx_imm(base["text"][b:b + 16], sm) is None:
            raise ValueError(f"{at}: no verified BRX immediate layout on sm_{sm}")
        rec = records[b][0]
        if len(c["targets"]) != len(rec):
            raise ValueError(f"{at} names {len(c['targets'])} target(s); the input record lists "
                             f"{len(rec)}")
        for k, (r, t) in enumerate(zip(c["targets"], rec)):
            # the landing is the first row of the target's copy: rows of the
            # caller's own (no COPYOF: SASS Trace's records) may run first
            q = r
            while q < len(origins) and q not in d["copy_of"] and origins[q] == "new":
                q += 1
            got_o = d["copy_of"].get(q)
            if got_o != t:
                raise ValueError(f"{at}: target {k} is row {r}, the copy of "
                                 f"{'no input row' if got_o is None else _hex(got_o)}"
                                 f"{'' if q == r else f' (at row {q})'}; the record's target {k} "
                                 f"is the input row 0x{t:x}")
        if d["copy_of"].get(row) != b:
            raise ValueError(f"{at}: the copy row map does not name it the copy of 0x{b:x}")
        if b not in found:
            raise ValueError(f"{label}: {why.get(b, 'the run of the BRX at 0x%x is not found' % b)}")
    if d["copies"]:
        size = len(base["table"])
        S = _jt.copy_offset(size, base.get("table_align"))
        if d["offset"] != S:
            raise ValueError(
                f"{label}: jump_table_offset {_hex(d['offset']) if d['offset'] is not None else '(none)'}"
                f" is not this kernel's copy offset: S = {_hex(S)} (.nv.constant2.{kernel} holds "
                f"{_hex(size)} bytes, rounded up to max(sh_addralign, 16))")
        if S + size > _jt.DOUBLED_LIMIT:
            raise ValueError(f"{label}: the doubled .nv.constant2.{kernel} would end at "
                             f"{_hex(S + size)}, past {_hex(_jt.DOUBLED_LIMIT)} (a copied LDC's "
                             "immediate is a signed 16-bit field)")
    return d


def run_ops(report: dict, map_text: str, target: str) -> list[dict]:
    """The ``jump_table_run`` ops a later edit of the applied (doubled)
    kernel needs, from one ``jtcopy@1`` record and the ``.map`` that built
    it (THE SEAM for a stage-2 recipe): per copy, the original BRX at its
    offset in the applied body reading ``run``, and the copy BRX (``copy``,
    already an applied-body offset) reading ``copy_run``. The record's
    ``brx`` is an INPUT offset: a prologue inserted before the body moves
    the original, so it is placed through ``map_text``. ValueError when the
    map does not keep the original BRX. A BRX the copy did not carry reads
    a run the doubled table repeats too: an edit that rewrites it must
    declare it the same way (its two places: the run and the run plus S)."""
    from kerneltools.sassedit import jumptables as _jt
    d = _jt.map_declarations(map_text, always=True)
    at = {o: 16 * i for i, o in enumerate(d["origins"]) if o is not None}
    ops = []
    for c in report["copies"]:
        b = at.get(int(c["brx"]))
        if b is None:
            raise ValueError(f"the map does not keep the input BRX at {_hex(int(c['brx']))} "
                             f"whose copy jtcopy@1 reports")
        for origin, off in ((b, c["run"]), (c["copy"], c["copy_run"])):
            ops.append({"op": "jump_table_run", "target": target, "origin": _hex(int(origin)),
                        "offset": _hex(int(off))})
    return ops


def report_lines(stdout: str) -> list[str]:
    """cuda-edit apply's ``jtcopy@1`` lines, verbatim."""
    return [ln for ln in (stdout or "").splitlines() if ln.startswith(REPORT_TAG + " ")]


def parse_reports(stdout: str) -> list[dict]:
    """The ``jtcopy@1`` objects of a stdout (cuda-edit's or apply-project's
    relay: THE SEAM a caller reads ``copy_run`` from for a later
    ``jump_table_run``); a line that does not parse, or lacks a field of the
    contract (cudaparsers EDITING.md 4d), refuses."""
    out = []
    for ln in report_lines(stdout):
        try:
            obj = json.loads(ln[len(REPORT_TAG) + 1:])
        except ValueError as exc:
            raise ValueError(f"a {REPORT_TAG} line does not parse: {ln[:200]!r}") from exc
        ok = (isinstance(obj, dict) and isinstance(obj.get("kernel"), str)
              and isinstance(obj.get("cubin"), str) and isinstance(obj.get("section"), str)
              and all(type(obj.get(k)) is int for k in ("offset", "bytes_before", "bytes_after"))
              and isinstance(obj.get("copies"), list)
              and all(isinstance(c, dict)
                      and all(type(c.get(k)) is int for k in ("brx", "copy", "run", "copy_run"))
                      and all(isinstance(c.get(k), list) and all(type(x) is int for x in c[k])
                              for k in ("targets", "entries"))
                      for c in obj["copies"]))
        if not ok:
            raise ValueError(f"a {REPORT_TAG} line lacks a field of its contract (kernel, cubin, "
                             f"section, offset, bytes_before, bytes_after, copies[brx, copy, run, "
                             f"copy_run, targets, entries]): {ln[:200]!r}")
        out.append(obj)
    return out
