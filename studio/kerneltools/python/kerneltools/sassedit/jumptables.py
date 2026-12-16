"""Does every jump table of an applied cubin land where its record says? An older cuda-edit leaves a
moved switch's table stale, so the shipped bytes are checked on their own, every run located in the
input as cuda-edit locates it; anything unreadable refuses (docs/VERIFY_THE_ARTEFACT.md,
SASS_EDITING.md "Jump tables after the apply").

A kernel whose ``.map`` declares jump-table copies (``jtcopy``) or runs (``jtrun``; cudaparsers
EDITING.md §4d, sassedit/jtcopy.py) is judged by the map's provenance, not by BRX immediate: a verbatim
copy's BRX has the original's immediate and target count. A copy reads its original's run at
``run + S`` (``copy_offset``) and must list the declared targets; the doubled table is the input's
size plus ``S``, zero between, its second half the first again outside the copies' runs. Which run a
BRX's ``LDC`` reads is not checked: ``jtrun`` and the caller's ``+ S`` are trusted, as in cuda-edit.
"""
from __future__ import annotations

import struct
from pathlib import Path
from typing import Optional

# jtcopy.py reads the SM as jumptables.cubin_sm too, so the jump-table tests fake it by patching it here
from rsi_core import nvinfo_tables as _nvinfo_tables
from rsi_core.edit_suspension import cubin_sm

__all__ = ["brx_imm", "brx_kind", "copy_offset", "kernel_copy_offset", "kernel_jump_tables", "check",
           "check_container", "has_records", "is_cubin", "refuse_stale_tables",
           "input_runs", "map_declarations", "parse_map_line", "report_problems", "JumpRecords",
           "jump_records", "COPY_ALIGN", "DOUBLED_LIMIT", "MAP_HEADS", "REPORT_TAG"]

_SHT_NOBITS = 8
BRX_OPCODE = 0x949      # bits 0..12, bit 91 clear
BRXU_OPCODE = 0x958     # bits 0..12, bit 91 set
_OLD_LAYOUT = frozenset({75, 80, 86, 89})
_NEW_LAYOUT = frozenset({90, 100, 103, 110, 120, 121})
_EIFMT_SVAL = 0x04
# A copy's half aligns to the widest constant load, LDCU.128 (sm_100+): cudaparsers copy_offset.
COPY_ALIGN = 16
# A register-indexed LDC's immediate is a signed 16-bit field: a copied load cannot add S past it.
DOUBLED_LIMIT = 0x8000
# The .map heads that declare jump-table copies and runs (cudaparsers TOOLCHAIN.md).
MAP_HEADS = ("jtcopy", "jtcopy-offset", "jtrun")
# cuda-edit apply's stdout line per kernel that copied tables.
REPORT_TAG = "jtcopy@1"


def _map_uint(text: str) -> Optional[int]:
    from kerneltools.sassedit import project as _project
    return _project._parse_map_uint(text, 32)


def parse_map_line(parts: list, where: str):
    """One ``MAP_HEADS`` line checked as cuda-edit checks it: ``("jtcopy", brx, copy, [targets])``,
    ``("jtcopy-offset", S)`` or ``("jtrun", brx, offset)``; ValueError names ``where``."""
    head, rest = parts[0], list(parts[1:])
    vals = [_map_uint(w) for w in rest]
    bad = [w for w, v in zip(rest, vals) if v is None]
    if bad:
        raise ValueError("%s: bad %s value `%s`" % (where, head, bad[0]))
    if head == "jtcopy":
        if len(vals) < 3:
            raise ValueError("%s: jtcopy needs <brx> <copy> and at least one target" % where)
        odd = [v for v in vals if v % 16]
        if odd:
            raise ValueError("%s: jtcopy offset %#x is not 16-byte aligned" % (where, odd[0]))
        return ("jtcopy", vals[0], vals[1], vals[2:])
    if head == "jtcopy-offset":
        if len(vals) != 1:
            raise ValueError("%s: jtcopy-offset needs exactly one value" % where)
        return ("jtcopy-offset", vals[0])
    if head == "jtrun":
        if len(vals) != 2:
            raise ValueError("%s: jtrun needs exactly <brx> <offset>" % where)
        return ("jtrun", vals[0], vals[1])
    raise ValueError("%s: `%s` is no jump-table header" % (where, head))


def map_declarations(map_text: str, label: str = ".map", *,
                     always: bool = False) -> Optional[dict]:
    """A ``.map``'s jump-table declarations, or None without any (``always``: the origins anyway):
    ``{"origins": [input offset or None per new row], "copies": [{"brx", "copy", "targets"}], "offset":
    S | None, "runs": {input BRX: run offset}}``. ValueError on an unreadable line or a repeated header."""
    resource_heads = ("regcount", "shared", "frame")
    origins, copies, runs, offset = [], [], {}, None
    for n, raw in enumerate(map_text.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        where = "%s: map line %d" % (label, n)
        if parts[0] in MAP_HEADS:
            got = parse_map_line(parts, where)
            if got[0] == "jtcopy":
                copies.append({"brx": got[1], "copy": got[2], "targets": list(got[3])})
            elif got[0] == "jtcopy-offset":
                if offset is not None:
                    raise ValueError("%s: duplicate jtcopy-offset header" % where)
                offset = got[1]
            else:
                if got[1] in runs:
                    raise ValueError("%s: the BRX at %#x is declared twice" % (where, got[1]))
                runs[got[1]] = got[2]
            continue
        if parts[0] in resource_heads:
            continue
        if parts[0] == "new":
            origins.append(None)
            continue
        o = _map_uint(parts[0])
        if o is None:
            raise ValueError("%s: bad origin `%s`" % (where, parts[0]))
        origins.append(o)
    if not copies and not runs and offset is None and not always:
        return None
    return {"origins": origins, "copies": copies, "offset": offset, "runs": runs}


def declares(decl: Optional[dict]) -> bool:
    """Does ``decl`` (``map_declarations``) declare copies, an S or runs?"""
    return bool(decl) and bool(decl.get("copies") or decl.get("runs")
                               or decl.get("offset") is not None)


def report_problems(reports: list, decls: dict, bases: dict) -> list:
    """cuda-edit's parsed ``jtcopy@1`` reports against what the maps asked (``decls``: ``{(cubin dir,
    kernel): map_declarations}``, ``bases``: ``{cubin dir: input bytes}``): every kernel whose map copies
    a table has exactly one, whose S, sizes, copies and runs are this module's; no other kernel has one.
    ``[(kind, text)]`` as ``check``."""
    import json
    probs, by = [], {}
    for r in reports:
        try:
            key = (str(r["cubin"]), str(r["kernel"]))
            theirs = [{k: c[k] for k in ("brx", "copy", "targets", "run", "copy_run")}
                      for c in r["copies"]]
            head = (r["offset"], r["bytes_before"], r["bytes_after"])
        except (KeyError, TypeError) as exc:
            probs.append(("declared", "cuda-edit printed a %s line without %s: %s"
                          % (REPORT_TAG, exc, json.dumps(r)[:200])))
            continue
        if key in by:
            probs.append(("declared", "cuda-edit printed two %s lines for %s:%s"
                          % ((REPORT_TAG,) + key)))
        by[key] = (head, theirs)
    want = {k: d for k, d in decls.items() if d and d.get("copies")}
    for key in sorted(set(by) - set(want)):
        probs.append(("declared", "cuda-edit reports jump-table copies for %s:%s, which its map "
                               "does not declare" % key))
    for key in sorted(want):
        cdir, kernel = key
        if key not in by:
            probs.append(("declared", "%s:%s: the map copies jump tables, but cuda-edit printed no "
                                   "%s line for it" % (cdir, kernel, REPORT_TAG)))
            continue
        try:
            data = bytes(bases[cdir])
            base = kernel_jump_tables(data).get(kernel)
        except (KeyError, ValueError, TypeError):
            base = None
        if base is None or base.get("table") is None:
            probs.append(("declared", "%s:%s: the input's jump tables cannot be read to check "
                                   "cuda-edit's %s line" % (cdir, kernel, REPORT_TAG)))
            continue
        d = want[key]
        size = len(base["table"])
        S = copy_offset(size, base.get("table_align"))
        found, _why = input_runs(base, cubin_sm(data), d.get("runs") or {}, kernel)
        mine = [{"brx": c["brx"], "copy": c["copy"], "targets": list(c["targets"]),
                 "run": found.get(c["brx"]),
                 "copy_run": found[c["brx"]] + S if c["brx"] in found else None}
                for c in d["copies"]]
        head, theirs = by[key]
        order = lambda cs: sorted(cs, key=lambda c: (c["copy"], c["brx"]))
        if head != (S, size, S + size) or order(theirs) != order(mine):
            probs.append(("declared", "%s:%s: cuda-edit's %s line (S %#x, %#x -> %#x bytes, copies "
                                   "%s) is not what the map asked of this input (S %#x, %#x -> "
                                   "%#x, copies %s)"
                          % (cdir, kernel, REPORT_TAG, head[0], head[1], head[2],
                             json.dumps(order(theirs)), S, size, S + size,
                             json.dumps(order(mine)))))
    return probs


def copy_offset(size: int, addralign: int | None) -> int:
    """``S``, where a duplicated body's half of ``.nv.constant2.<kernel>`` starts: the input section's
    size rounded up to ``max(sh_addralign, 16)`` (cudaparsers EDITING.md §4d)."""
    a = max(int(addralign or 0), COPY_ALIGN)
    return (int(size) + a - 1) // a * a


def kernel_copy_offset(data: bytes, kernel: str) -> Optional[tuple]:
    """``(S, size)`` of ``data``'s ``.nv.constant2.<kernel>``: the one S every caller reads, cuda-edit's
    included; None without that section, ValueError when the ELF cannot be read."""
    from rsi_core.elf_sections import iter_sections
    data = bytes(data)
    for name, hdr, _off, size in iter_sections(data, strict=True):
        if name == ".nv.constant2." + kernel:
            return copy_offset(size, struct.unpack_from("<Q", data, hdr + 0x30)[0]), size
    return None


def brx_kind(word: bytes) -> Optional[str]:
    """``"BRX"`` or ``"BRXU"`` (opcode and bit 91, as ``brx_imm`` reads them), else None."""
    if len(word) != 16:
        return None
    w = int.from_bytes(word, "little")
    return {(BRX_OPCODE, 0): "BRX", (BRXU_OPCODE, 1): "BRXU"}.get(((w & 0xfff), (w >> 91) & 1))


def _brx_imm_py(word: bytes, sm: int) -> Optional[int]:
    if len(word) != 16:
        return None
    w = int.from_bytes(word, "little")
    if ((w & 0xfff), (w >> 91) & 1) not in ((BRX_OPCODE, 0), (BRXU_OPCODE, 1)):
        return None
    high = (w >> 34) & ((1 << 48) - 1)
    low = (w >> 16) & 0xff
    if sm in _OLD_LAYOUT:
        if low:
            return None
        field, bits = high, 48
    elif sm in _NEW_LAYOUT:
        field, bits = low | (high << 8), 56
    else:
        return None
    if field >> (bits - 1):
        field -= 1 << bits
    return field * 4


def brx_imm(word: bytes, sm: int) -> Optional[int]:
    """The signed byte displacement of a BRX/BRXU word on ``sm``, or None (not one, unknown layout, stray
    bits). Bits [34, 82) hold ``imm / 4`` on sm_75-89; from sm_90 bits [16, 24) hold its low 8 bits
    (cudaparsers jumptable.rs, checked against nvdisasm)."""
    from rsi_core import cudaparsers_native as _cn
    return _cn.choose("brx_imm", lambda: _cn.brx_imm(word, sm), lambda: _brx_imm_py(word, sm))


def _records_py(info: bytes):
    out = []
    for rec in _nvinfo_tables.records(info):
        if rec.attr != _nvinfo_tables.BRANCH_TARGETS:
            continue
        if rec.fmt != _EIFMT_SVAL:
            raise ValueError("an EIATTR_INDIRECT_BRANCH_TARGETS that carries no body")
        body = rec.payload
        q = 0
        while q < len(body):
            if q + 12 > len(body):
                raise ValueError("a truncated EIATTR_INDIRECT_BRANCH_TARGETS record")
            branch, count = struct.unpack_from("<QI", body, q)
            q += 12
            if count == 0 or q + 4 * count > len(body):
                raise ValueError("an EIATTR_INDIRECT_BRANCH_TARGETS record of %d targets" % count)
            out.append((branch, list(struct.unpack_from("<%dI" % count, body, q))))
            q += 4 * count
    return out


def _records(info: bytes):
    """``[(branch, [targets])]`` of one ``.nv.info.<k>``; ValueError on framing it cannot read."""
    from rsi_core import cudaparsers_native as _cn

    def native():
        parsed = _cn.nvinfo_parse(info)
        if parsed is _cn.OUTSIDE or parsed is _cn.REFUSED:
            return parsed
        out = []
        for fmt, attr, body in parsed:
            if attr != _nvinfo_tables.BRANCH_TARGETS:
                continue
            if fmt != _EIFMT_SVAL:
                return _cn.REFUSED
            q = 0
            while q < len(body):
                if q + 12 > len(body):
                    return _cn.REFUSED
                branch, count = struct.unpack_from("<QI", body, q)
                q += 12
                if count == 0 or q + 4 * count > len(body):
                    return _cn.REFUSED
                out.append((branch, list(struct.unpack_from("<%dI" % count, body, q))))
                q += 4 * count
        return out

    return _cn.choose("nvinfo_parse", native, lambda: _records_py(info))


# Non-relocation vendor sections in the supported CUDA images. Mercury is a second
# instruction encoding with its own symbols, relocations and targets.
_ORIGINAL_METADATA = {
    0x70000000: ".nv.info", 0x70000001: ".nv.callgraph", 0x70000008: ".nv.merc.nv.global",
    0x70000015: ".nv.merc.nv.shared", 0x70000016: ".nv.capmerc.text",
    0x7000007D: ".nv.merc.nv.constant", 0x70000083: ".nv.merc.nv.info",
    0x70000084: ".nv.merc.nv.constant", 0x70000085: ".nv.merc.symtab",
    0x70000086: ".nv.compat", 0x7000008A: ".nv.merc.nv.callgraph",
}


def fixed_original_sections(data: bytes, kernel: str) -> bool:
    """Whether loader relocations leave this kernel's instructions, table and branch records fixed."""
    from rsi_core.elf_sections import sections
    table = sections(data, plain=True)
    if struct.unpack_from("<HH", data, 16) != (2, 190):  # ET_EXEC, EM_CUDA
        return False
    names = {prefix + kernel for prefix in (".text.", ".nv.constant2.", ".nv.info.")}
    protected = {i for i, section in enumerate(table) if section.name in names}
    if len(protected) != len(names) or {table[i].name for i in protected} != names:
        return False
    for section in table:
        if not section.size:
            continue
        kind, name = section.type, section.name
        if kind in (4, 9, 0x70000082):  # SHT_RELA, SHT_REL, CUDA Mercury RELA
            if not (0 < section.info < len(table) and 0 < section.link < len(table)):
                return False
            if section.info in protected:
                return False
            if kind == 0x70000082 and not (
                    name.startswith(".nv.merc.rela.") and table[section.link].type == 0x70000085
                    and table[section.info].name.startswith((".nv.merc.", ".nv.capmerc."))):
                return False
        elif kind in _ORIGINAL_METADATA:
            prefix = _ORIGINAL_METADATA[kind]
            if name != prefix and not name.startswith(prefix + "."):
                return False
        elif kind not in (1, 2, 3, 7, 8) or name.startswith((".rel", ".nv.rel", ".nv.resolvedrel")):
            # Unknown metadata, dynamic relocations and vendor relocations without a section target.
            return False
    return True


def kernel_jump_tables(data: bytes) -> dict:
    """``{kernel: {"records", "text", "table", "table_align"}}`` for every kernel with jump-table
    records (``table_align``: the table's sh_addralign); ValueError when the ELF or a record cannot be
    read."""
    from rsi_core.elf_sections import iter_sections
    data = bytes(data)
    secs = {}
    aligns = {}
    for name, hdr, off, size in iter_sections(data, strict=True):
        # a NOBITS section's offset describes memory, and cuda-edit may place it anywhere
        if struct.unpack_from("<I", data, hdr + 4)[0] == _SHT_NOBITS:
            body = b""
        elif off + size > len(data):
            raise ValueError("section %s runs past the end of the cubin" % name)
        else:
            body = data[off:off + size]
        if name in secs:
            raise ValueError("two sections named %s" % name)
        secs[name] = body
        aligns[name] = struct.unpack_from("<Q", data, hdr + 0x30)[0]
    out = {}
    for name, body in secs.items():
        if not name.startswith(".nv.info.") or name == ".nv.info.":
            continue
        kernel = name[len(".nv.info."):]
        recs = _records(body)
        if not recs:
            continue
        text = secs.get(".text." + kernel)
        if text is None:
            raise ValueError("kernel %s has jump-table records but no .text section" % kernel)
        out[kernel] = {"records": recs, "text": text, "table": secs.get(".nv.constant2." + kernel),
                       "table_align": aligns.get(".nv.constant2." + kernel)}
    return out


class JumpRecords(dict):
    """``{BRX offset: (target offsets, ...)}`` in table order, as ``kernel_jump_tables`` reads them, and
    ``runs``: ``{BRX offset: where its entries start in the kernel's .nv.constant2}`` for each record
    ``input_runs`` locates (an ambiguous or unreadable one has none). The landings' bounded-index proof
    reads the runs. The repr names them, so a key built from the records (plan._post_key) names them
    too."""

    def __init__(self, records=(), runs=None):
        super().__init__(records)
        self.runs = dict(runs or {})

    def __repr__(self):
        return "JumpRecords(%s, runs=%r)" % (dict.__repr__(self), sorted(self.runs.items()))

    def __reduce__(self):
        return (JumpRecords, (dict(self), self.runs))


def jump_records(row: dict, kernel: str, sm) -> "JumpRecords":
    """One ``kernel_jump_tables`` row's records with their runs (``JumpRecords``); no runs when the
    SM, the kernel's text or a record cannot be read."""
    records = {int(b): tuple(int(t) for t in ts) for b, ts in row.get("records") or ()}
    runs = {}
    if records and sm and row.get("text") is not None:
        try:
            runs = input_runs(row, sm, {}, kernel)[0]
        except (ValueError, struct.error):
            runs = {}
    return JumpRecords(records, runs)


def _entries(branch, targets, imm):
    """The table words ``t - (branch + 16) - imm``, or None when one does not fit 32 bits."""
    out = []
    for t in targets:
        e = t - (branch + 16) - imm
        if not -(1 << 31) <= e < (1 << 31):
            return None
        out.append(e & 0xffffffff)
    return out


def _runs(table: bytes, entries) -> list:
    want = struct.pack("<%dI" % len(entries), *entries)
    return [p for p in range(0, len(table) - len(want) + 1, 4) if table[p:p + len(want)] == want]


def _words(table: bytes, at: int, count: int):
    return list(struct.unpack_from("<%dI" % count, table, at))


def _hex(xs):
    return "[" + " ".join("%#x" % x for x in xs) + "]"


def _pair(out_recs, base_recs, out_imms, base_imms):
    """Each output record's input record index, None, or "ambiguous" when several share its target count
    and BRX immediate (deleting the first of two paired the survivor with the deleted run)."""
    pairs = []
    for (_b, ts), imm in zip(out_recs, out_imms):
        ks = [k for k, (_b0, ts0) in enumerate(base_recs)
              if len(ts0) == len(ts) and base_imms[k] == imm and imm is not None]
        pairs.append(ks[0] if len(ks) == 1 else ("ambiguous" if ks else None))
    return pairs


_ORIG_BRX_IMM = brx_imm


def _brx_rows(text: bytes, sm) -> list:
    """Byte offsets of every decodable BRX/BRXU word in ``text``."""
    if sm is None or len(text) < 16:
        return []
    if brx_imm is not _ORIG_BRX_IMM:
        return [p for p in range(0, len(text) - 15, 16) if brx_imm(text[p:p + 16], sm) is not None]
    n = len(text) // 16
    aligned = bytes(text[:n * 16])
    from rsi_core import cudaparsers_native as _cn
    imms = _cn.choose(
        "brx_imm_batch",
        lambda: _cn.brx_imm_batch(aligned, sm),
        lambda: [_brx_imm_py(aligned[p:p + 16], sm) for p in range(0, n * 16, 16)],
    )
    return [i * 16 for i, v in enumerate(imms) if v is not None]


def _kernel_texts(data: bytes) -> dict:
    from rsi_core.elf_sections import iter_sections
    data = bytes(data)
    return {name[len(".text."):]: data[off:off + size]
            for name, _hdr, off, size in iter_sections(data, strict=True)
            if name.startswith(".text.") and off + size <= len(data)}


def input_runs(base: dict, sm, runs: dict, kernel: str) -> tuple:
    """``({BRX: run offset}, {BRX: why not})``: where the input kernel ``base`` (a
    ``kernel_jump_tables`` row) holds each record's own entries, as cuda-edit locates them: the
    declared ``runs`` (``jtrun``), which must hold them, else the one 4-aligned place that does."""
    table = base.get("table") or b""
    got, why = {}, {}
    seen = {}
    for b, ts in base["records"]:
        seen[b] = seen.get(b, 0) + 1
    for b, ts in base["records"]:
        where = "%s: the input BRX at %#x" % (kernel, b)
        if seen[b] > 1:
            why[b] = "%s has %d records" % (where, seen[b])
            continue
        imm = brx_imm(base["text"][b:b + 16], sm) if b % 16 == 0 and sm else None
        old = _entries(b, ts, imm) if imm is not None else None
        if old is None:
            why[b] = "%s is no BRX/BRXU word whose immediate this check can decode on sm_%s" % (
                where, sm)
            continue
        if b in runs:
            r = int(runs[b])
            if r % 4 or r < 0 or r + 4 * len(old) > len(table) or _words(table, r, len(old)) != old:
                why[b] = ("%s is declared (jtrun) to read the run at .nv.constant2.%s+%#x, which "
                          "does not hold its entries %s" % (where, kernel, r, _hex(old)))
                continue
            got[b] = r
            continue
        at = _runs(table, old)
        if len(at) == 1:
            got[b] = at[0]
        else:
            why[b] = ("%s: its entries %s are %s in the input's .nv.constant2.%s%s" % (
                where, _hex(old), "found %d times" % len(at) if at else "not found", kernel,
                ", so which run it reads is ambiguous; declare it (jump_table_run)" if at else ""))
    for b in runs:
        if b not in seen:
            why[b] = ("%s: a jtrun declares the BRX at %#x, which has no input record" % (kernel, b))
    return got, why


def _check_declared(kernel: str, rec: dict, base: Optional[dict], decl: dict, sm) -> list:
    """The problems of one kernel judged by its ``.map``'s provenance (module doc): ``rec`` and ``base``
    the output's and input's ``kernel_jump_tables`` rows, ``decl`` the map's ``map_declarations``."""
    probs = []
    if not isinstance(decl, dict) or not isinstance(decl.get("origins"), list) or any(
            not isinstance(c, dict) or not {"brx", "copy", "targets"} <= set(c)
            for c in decl.get("copies") or ()):
        return [("declared", "%s: the jump-table declarations given are not a map's "
                             "(jumptables.map_declarations)" % kernel)]
    if base is None:
        return [("wrong", "%s: the map %s, but the input has no jump-table record for it"
                 % (kernel, "declares jump-table copies or runs" if declares(decl)
                    else "moves rows of a kernel with jump-table records"))]
    table, text = rec["table"], rec["text"]
    btable = base.get("table") or b""
    origins = list(decl.get("origins") or ())
    copies = {int(c["copy"]): c for c in decl.get("copies") or ()}
    runs = {int(b): int(r) for b, r in (decl.get("runs") or {}).items()}
    base_recs = {b: list(ts) for b, ts in base["records"]}
    found, why = input_runs(base, sm, runs, kernel)
    for b in sorted(why):
        if b in runs:
            probs.append(("declared", why[b]))
    row_of = {o: 16 * i for i, o in enumerate(origins) if o is not None}
    S = copy_offset(len(btable), base.get("table_align"))
    copy_runs = []
    if copies:
        given = decl.get("offset")
        if given is not None and int(given) != S:
            probs.append(("wrong", "%s: the map's jtcopy-offset is %#x, but the input's "
                                   ".nv.constant2.%s (%#x bytes) puts the copy at S = %#x"
                          % (kernel, int(given), kernel, len(btable), S)))
        if S + len(btable) > DOUBLED_LIMIT:
            probs.append(("wrong", "%s: the doubled .nv.constant2.%s would end at %#x, past %#x"
                          % (kernel, kernel, S + len(btable), DOUBLED_LIMIT)))
        if len(table) != S + len(btable):
            probs.append(("wrong", "%s: the output's .nv.constant2.%s holds %#x bytes; a copy "
                                   "needs S + the input's = %#x + %#x"
                          % (kernel, kernel, len(table), S, len(btable))))
            return probs
        if any(table[len(btable):S]):
            probs.append(("wrong", "%s: the bytes between the input's .nv.constant2.%s and its "
                                   "copy (%#x..%#x) are not zero" % (kernel, kernel, len(btable), S)))
        for c in copies.values():
            b = int(c["brx"])
            if b in found:
                copy_runs.append((found[b], found[b] + 4 * len(base_recs.get(b, ()))))
        stray = [i for i in range(len(btable))
                 if table[S + i] != table[i] and not any(lo <= i < hi for lo, hi in copy_runs)]
        if stray:
            probs.append(("wrong", "%s: the copy half of .nv.constant2.%s differs from the first "
                                   "half outside the copies' runs (at +%#x%s)"
                          % (kernel, kernel, S + stray[0],
                             " and %d more byte(s)" % (len(stray) - 1) if len(stray) > 1 else "")))
    if not copies and len(table) != len(btable):
        probs.append(("wrong", "%s: the output's .nv.constant2.%s holds %#x bytes, the input's "
                               "%#x, and the map copies no table" % (kernel, kernel, len(table),
                                                                    len(btable))))
    dup = sorted({p for p, _ts in rec["records"]
                  if sum(1 for q, _t in rec["records"] if q == p) > 1})
    for p in dup:
        probs.append(("wrong", "%s: the output has %d records for the BRX at %#x" % (
            kernel, sum(1 for q, _t in rec["records"] if q == p), p)))
    seen = set()
    claimed: list = []          # the original records' runs, which an edit may rewrite
    for p, ts in rec["records"]:
        where = "%s: the BRX at %#x" % (kernel, p)
        word = text[p:p + 16] if p % 16 == 0 else b""
        imm = brx_imm(word, sm) if sm is not None else None
        if imm is None:
            probs.append(("wrong", "%s is no BRX/BRXU word whose immediate this check can "
                                   "decode on sm_%s" % (where, sm)))
            continue
        want = _entries(p, ts, imm)
        if want is None:
            probs.append(("wrong", "%s (imm %#x): a target lies outside the 32-bit jump-table "
                                   "range" % (where, imm)))
            continue
        row = p // 16
        origin = origins[row] if p % 16 == 0 and row < len(origins) else "?"
        if origin == "?":
            probs.append(("wrong", "%s is past the map's %d rows" % (where, len(origins))))
            continue
        lands = lambda got: [p + 16 + imm + (e - (1 << 32) if e >> 31 else e) for e in got]
        if origin is None:
            c = copies.get(p)
            if c is None:
                probs.append(("wrong", "%s is a row the edit added, and no jtcopy line declares "
                                       "it, yet the output has a record for it" % where))
                continue
            seen.add(p)
            b = int(c["brx"])
            declared = [int(t) for t in c["targets"]]
            if list(ts) != declared:
                probs.append(("wrong", "%s (the copy of the input BRX at %#x) lists the targets %s; "
                                       "its jtcopy line declares %s" % (where, b, _hex(ts), _hex(declared))))
                continue
            if b not in base_recs:
                probs.append(("wrong", "%s copies the input BRX at %#x, which has no input record"
                              % (where, b)))
                continue
            if len(declared) != len(base_recs[b]):
                # every index the original's table admits lands in the copy too
                probs.append(("wrong", "%s (the copy of the input BRX at %#x) lists %d target(s); "
                                       "the input record lists %d"
                              % (where, b, len(declared), len(base_recs[b]))))
                continue
            if brx_kind(word) != brx_kind(base["text"][b:b + 16] if b % 16 == 0 else b""):
                probs.append(("wrong", "%s is not a %s like the input BRX at %#x it copies"
                              % (where, brx_kind(base["text"][b:b + 16]) or "BRX", b)))
                continue
            if b not in found:
                probs.append(("declared" if "declare it" in why.get(b, "") else "wrong",
                              "%s copies the input BRX at %#x, whose run cannot be located (%s)"
                              % (where, b, why.get(b, "unknown"))))
                continue
            at = found[b] + S
            got = _words(table, at, len(want)) if at + 4 * len(want) <= len(table) else []
            if got != want:
                probs.append(("wrong", "%s (imm %#x, the copy of the input BRX at %#x) reads the run "
                                       "at .nv.constant2.%s+%#x: %s, which lands on %s; its targets "
                                       "are %s (entries %s)"
                              % (where, imm, b, kernel, at, _hex(got), _hex(lands(got)),
                                 _hex(ts), _hex(want))))
            continue
        b = int(origin)
        if b not in base_recs:
            probs.append(("wrong", "%s (input %#x) has no input jump-table record to locate the "
                                   "run it loads" % (where, b)))
            continue
        if sum(1 for q, _t in base["records"] if q == b) > 1:
            # two input records for one BRX: which targets it lands on is not known
            probs.append(("wrong", "%s (input %#x): the input has %d records for that BRX"
                          % (where, b, sum(1 for q, _t in base["records"] if q == b))))
            continue
        moved = [row_of.get(t) for t in base_recs[b]]
        if None in moved or moved != list(ts):
            probs.append(("wrong", "%s lists the targets %s; the input record at %#x, moved by the "
                                   "map, names %s" % (where, _hex(ts), b,
                                                      " ".join("-" if t is None else "%#x" % t
                                                               for t in moved))))
            continue
        if b in runs:
            if b in why:
                continue                          # named above
            at = [runs[b]]
        else:
            bimm = brx_imm(base["text"][b:b + 16], sm) if b % 16 == 0 else None
            old = _entries(b, base_recs[b], bimm) if bimm is not None else None
            # every place that holds its entries, a run another BRX declares included: a
            # declaration names where that BRX reads, never that no other BRX reads there too
            at = _runs(btable, old) if old is not None else []
            if not at:
                if old != want:
                    probs.append(("wrong", "%s needs new jump-table entries %s, but the input's "
                                           ".nv.constant2.%s holds no run of its own entries %s"
                                  % (where, _hex(want), kernel, _hex(old or []))))
                continue
            if len(at) > 1 and old != want:
                # which place it loads is unknown: a repaired one proves nothing about the others
                probs.append(("declared", "%s needs new jump-table entries %s, but the input's "
                                          ".nv.constant2.%s holds its old entries %s at %d places "
                                          "(%s), so which it loads is ambiguous; declare it "
                                          "(jump_table_run, from cuda-edit's jtcopy@1 line)"
                              % (where, _hex(want), kernel, _hex(old), len(at),
                                 " ".join("%#x" % q for q in at))))
                continue
            # entries unchanged at several places: it loads one, so every one must still hold them
        claimed.extend((q, q + 4 * len(want)) for q in at)
        for q in at:
            got = _words(table, q, len(want)) if q + 4 * len(want) <= len(table) else []
            if got != want:
                bimm = brx_imm(base["text"][b:b + 16], sm) if b % 16 == 0 else None
                old = _entries(b, base_recs[b], bimm) if bimm is not None else None
                kind = "stale" if got == old and old != want else "wrong"
                probs.append((kind, "%s (imm %#x) reads the run at .nv.constant2.%s+%#x: %s, "
                                    "which lands on %s; its targets are %s (entries %s)"
                              % (where, imm, kernel, q, _hex(got), _hex(lands(got)),
                                 _hex(ts), _hex(want))))
                break
    for p in sorted(set(copies) - seen):
        probs.append(("wrong", "%s: the jtcopy line declares a copy BRX at %#x, which has no "
                               "record in the output" % (kernel, p)))
    # a doubled table's first half is the input's, only its runs regenerated
    if len(table) >= len(btable):
        moved = [i for i in range(len(btable)) if table[i] != btable[i]
                 and not any(lo <= i < hi for lo, hi in claimed)]
        if moved:
            probs.append(("wrong", "%s: .nv.constant2.%s+%#x differs from the input outside "
                                   "every original record's run%s" % (
                                       kernel, kernel, moved[0],
                                       " (and %d more byte(s))" % (len(moved) - 1)
                                       if len(moved) > 1 else "")))
    else:
        probs.append(("wrong", "%s: the output's .nv.constant2.%s (%#x bytes) is shorter than "
                               "the input's (%#x)" % (kernel, kernel, len(table), len(btable))))
    return probs


def check(out_data: bytes, base_data: Optional[bytes] = None,
          decls: Optional[dict] = None) -> list:
    """``[(kind, text)]`` problems of ``out_data``'s jump tables: ``stale`` (the BRX's run still holds
    the input's entries), ``declared`` (the map's declarations, or cuda-edit's report of them, cannot
    be judged or disagree) or ``wrong``. Without ``base_data`` every record refuses (its run cannot be
    located). ``decls`` (``{kernel: map_declarations(..., always=True)}``) are judged by provenance;
    other kernels pair records by BRX immediate. A kernel that is the input's byte for byte passes."""
    decls = {k: d for k, d in (decls or {}).items() if d}
    probs = []
    try:
        outk = kernel_jump_tables(out_data)
    except ValueError as exc:
        return [("wrong", "the output cubin's jump-table records cannot be read (%s)" % exc)]
    basek = {}
    if base_data is not None:
        try:
            basek = kernel_jump_tables(base_data)
        except ValueError as exc:
            return [("wrong", "the input cubin's jump-table records cannot be read (%s)" % exc)]
    if not outk and not basek:
        return [("declared", "%s: the map declares jump-table copies or runs, but neither the "
                             "input nor the output has a jump-table record" % k)
                for k in sorted(decls) if declares(decls[k])]
    sm = cubin_sm(bytes(out_data))
    # a BRX left without a record reads a table no record describes
    try:
        texts = _kernel_texts(out_data)
    except ValueError as exc:
        return [("wrong", "the output cubin's sections cannot be read (%s)" % exc)]
    for kernel in sorted(set(outk) | set(basek)):
        covered = {b for b, _ts in outk.get(kernel, {}).get("records", ())}
        if sm is None and kernel in basek:
            probs.append(("wrong", "%s: the output cubin names no SM, so its BRX words "
                                   "cannot be read" % kernel))
            continue
        for p in _brx_rows(texts.get(kernel, b""), sm):
            if p not in covered:
                probs.append(("wrong", "%s: the BRX at %#x has no EIATTR_INDIRECT_BRANCH_TARGETS "
                                       "record in the output%s" % (
                                           kernel, p, " (the input had records)"
                                           if kernel in basek else "")))
    for kernel in sorted(k for k in set(decls) - set(outk) if declares(decls[k])):
        probs.append(("declared", "%s: the map declares jump-table copies or runs, but the "
                                  "output has no jump-table record for it" % kernel))
    for kernel, rec in sorted(outk.items()):
        text, table = rec["text"], rec["table"]
        if table is None:
            probs.append(("wrong", "%s: jump-table records but no .nv.constant2.%s" % (kernel, kernel)))
            continue
        base = basek.get(kernel)
        if base is not None and rec["text"] == base["text"] and rec["table"] == base["table"] \
                and [(b, list(ts)) for b, ts in rec["records"]] == \
                [(b, list(ts)) for b, ts in base["records"]] \
                and sm is not None and sm == cubin_sm(bytes(base_data)):   # and the same arch
            continue                    # the input's kernel, byte for byte: nothing to judge
        if kernel in decls:
            probs += _check_declared(kernel, rec, base, decls[kernel], sm)
            continue
        imms = []
        for b, _ts in rec["records"]:
            word = text[b:b + 16] if b % 16 == 0 else b""
            imms.append(brx_imm(word, sm) if sm is not None else None)
        base_imms = []
        if base is not None:
            base_imms = [brx_imm(base["text"][b:b + 16], sm) if b % 16 == 0 and sm else None
                         for b, _ts in base["records"]]
        pairs = _pair(rec["records"], base["records"], imms, base_imms) \
            if base is not None else [None] * len(rec["records"])
        for (b, ts), imm, k in zip(rec["records"], imms, pairs):
            where = "%s: the BRX at %#x" % (kernel, b)
            if imm is None:
                probs.append(("wrong", "%s is no BRX/BRXU word whose immediate this check "
                                       "can decode on sm_%s" % (where, sm)))
                continue
            want = _entries(b, ts, imm)
            if want is None:
                probs.append(("wrong", "%s (imm %#x): a target lies outside the 32-bit "
                                       "jump-table range" % (where, imm)))
                continue
            lands = lambda got: [b + 16 + imm + (e - (1 << 32) if e >> 31 else e) for e in got]
            if k is None or k == "ambiguous":
                # a run elsewhere in .nv.constant2 proves nothing about the one this BRX reads
                probs.append(("wrong", "%s (imm %#x) must read %s for its targets %s, but %s"
                              % (where, imm, _hex(want), _hex(ts),
                                 "no input cubin was given to locate the run it loads"
                                 if base_data is None else
                                 "the input has no jump-table record for %s to locate "
                                 "the run it loads" % kernel if base is None else
                                 "two or more input BRXs have its immediate and target "
                                 "count, so which run it loads is ambiguous"
                                 if k == "ambiguous" else
                                 "no input BRX has its immediate and target count, so "
                                 "the run it loads cannot be located")))
                continue
            b0, ts0 = base["records"][k]
            old = _entries(b0, ts0, base_imms[k])
            at = _runs(base["table"] or b"", old) if old is not None else []
            if not at:
                # the input's table lacks its own run (filled at load): only an edit needing no new
                # entries can be shown right
                if old != want:
                    probs.append(("wrong", "%s needs new jump-table entries %s, but the input's "
                                           ".nv.constant2.%s holds no run of its own entries %s, "
                                           "so the table cannot be checked"
                                  % (where, _hex(want), kernel, _hex(old or []))))
                continue
            if len(at) > 1 and old != want:
                # two copies: which one this BRX loads is unknown (cuda-edit refuses this too)
                probs.append(("wrong", "%s needs new jump-table entries %s, but the input's "
                                       ".nv.constant2.%s holds its old entries %s at %d places "
                                       "(%s), so which copy it loads is ambiguous"
                              % (where, _hex(want), kernel, _hex(old), len(at),
                                 " ".join("%#x" % q for q in at))))
                continue
            held = [p + 4 * len(want) <= len(table) and _words(table, p, len(want)) == want for p in at]
            if all(held):
                continue
            p = at[held.index(False)]
            got = _words(table, p, len(want)) if p + 4 * len(want) <= len(table) else []
            kind = "stale" if got == old and old != want else "wrong"
            probs.append((kind, "%s (imm %#x) reads the run at .nv.constant2.%s+%#x: %s, "
                                "which lands on %s; its targets are %s (entries %s)"
                          % (where, imm, kernel, p, _hex(got), _hex(lands(got)),
                             _hex(ts), _hex(want))))
    return probs


def is_cubin(data: bytes) -> bool:
    """An EM_CUDA (190) ELF: a cubin, not a fatbin or host binary."""
    return len(data) >= 0x14 and data[:4] == b"\x7fELF" and \
        struct.unpack_from("<H", data, 0x12)[0] == 190


def has_records(data: bytes) -> bool:
    """Any jump-table record in ``data``; True when they cannot be read (fail closed)."""
    try:
        return bool(kernel_jump_tables(data))
    except ValueError:
        return True


def check_container(extracted, bases: dict, decls: Optional[dict] = None) -> list:
    """``check`` over a container's embedded cubins: ``bases`` maps dump index to input bytes,
    ``extracted()`` returns the output's cubins, ``decls`` is ``{index: check's decls}``. A failed
    extraction or a lost record is a problem."""
    decls = decls or {}
    need = {i for i, b in bases.items() if b is None or has_records(b) or decls.get(i)}
    if not need:
        return []
    try:
        got = extracted()
    except ValueError as exc:
        return [("wrong", "the output is a container whose cubins cannot be extracted to "
                          "check their jump tables (%s)" % exc)]
    probs = []
    for i in sorted(i for i in need if bases.get(i) is None):
        probs.append(("wrong", "cubin %d of the input cannot be read, so its jump tables "
                               "cannot be checked" % i))
    for i in sorted(need - set(got)):
        probs.append(("wrong", "cubin %d carries jump-table records in the input but is "
                               "missing from the output" % i))
    for i, data in sorted(got.items()):
        if i in need and bases.get(i) is None:
            continue
        probs += [(k, "cubin %d: %s" % (i, t))
                  for k, t in check(data, bases.get(i), decls.get(i))]
    return probs


def refuse_stale_tables(out, base: Optional[bytes], cuda_edit, *, discard=None,
                        container=None, decls: Optional[dict] = None, extra=()) -> None:
    """Refuse (after ``discard()``) when ``check`` finds a problem in ``out``; a container goes through
    ``container``, and without one an unreadable cubin refuses. ``decls``: ``check``'s, for a cubin;
    ``extra``: the caller's problems (cuda-edit's ``jtcopy@1`` lines against what the map asked)."""
    data = Path(out).read_bytes()
    if is_cubin(data):
        probs = check(data, base, decls)
    elif container is not None:
        probs = container()
    else:
        probs = [("wrong", "the output is not a cubin, and no way to read the cubins it "
                           "embeds was given")]
    _refuse(list(probs) + list(extra), out, cuda_edit, discard)


def _refuse(probs, out, cuda_edit, discard) -> None:
    from kerneltools.sassedit import common as _common
    if not probs:
        return
    if discard is not None:
        discard()
    else:
        Path(out).unlink(missing_ok=True)
    kinds = {k for k, _t in probs}
    if kinds == {"declared"}:
        # the map's jump-table declarations are at fault, not the binary
        head = "the jump tables cannot be judged by the maps' declarations"
        fix = ("The fix: name each BRX's run with a jump_table_run op (from cuda-edit's "
               "jtcopy@1 line) or correct the recipe's jump_tables.")
    else:
        head = ("the jump table was not regenerated: cuda-edit at %s predates table "
                "regeneration" % cuda_edit) if "stale" in kinds else (
            "a jump table cuda-edit at %s wrote does not land on its targets" % cuda_edit)
        fix = ("The fix: rebuild cudaparsers (cargo build --release) or point CUDA_EDIT at a "
               "cuda-edit with jump-table regeneration.")
    raise _common.refusal(
        "jump-table", "%s (removed %s):\n%s\n%s"
        % (head, out, "\n".join("  - " + t for _k, t in probs), fix))
