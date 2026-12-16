"""Cubin instruction access for SASS editing: read a kernel's 16-byte words with their control
fields, encode control fields, assemble SASS text, and write same-size patches.

Reading needs only the stdlib and rsi_core.ctrl, so disassembly with control bits always works.
Writes belong to cudaparsers (`cuda-edit patch-words`, which checks each slot still holds the word
read here). The text assembler (sass-isa sass_assemble and its schema) is an optional backend:
without it, text editing raises a clear error while byte editing still works."""
from __future__ import annotations

import os
from numbers import Integral
from types import MappingProxyType
from kerneltools.sassedit import session as _session
from rsi_core import ctrl as _ctrl
from rsi_core.elf_sections import iter_sections
from typing import Mapping, NamedTuple, Optional


INSTR_BYTES = 16
# ELF e_machine of a CUDA cubin
EM_CUDA = 190


# this package's name for each control field -> rsi_core.ctrl's (which owns the bits); 7 = no barrier
CTRL_NAMES = {"stall": "stall", "yield": "yield", "wr_barrier": "wbar",
              "rd_barrier": "rbar", "wait_mask": "wait", "reuse": "reuse"}
# Reuse is an operand-cache hint. It changes no scheduling dependency.
SCHED_FIELDS = tuple(name for name in CTRL_NAMES if name != "reuse")


def control_limit(field: str) -> int:
    """The largest raw value of the control field ``field`` (this package's name)."""
    return (1 << _ctrl.CTRL_FIELDS[CTRL_NAMES[field]][1]) - 1


def put_control(word: int, fields: dict) -> int:
    """``word`` (a 128-bit instruction) with the named control fields set (None keeps one). Values are
    range-checked, never masked: a stall of 99 wrapping to 3 is a wrong edit nobody would catch."""
    for field, value in fields.items():
        if value is None:
            continue
        try:
            word = _ctrl.put(word, CTRL_NAMES[field], value)
        except ValueError as exc:
            # Keep the editor's field names and its wrap diagnostic.
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise ValueError(f"control field {field!r} requires an integer, got {value!r}") from exc
            limit, iv = control_limit(field), int(value)
            raise ValueError("control field %r=%d out of range [0,%d] (%d-bit field); it would silently wrap to %d"
                             % (field, iv, limit, limit.bit_length(), iv & limit)) from exc
    return word


def decode_control_word(ic: int) -> dict:
    """The control fields of a 128-bit instruction word, in this package's names."""
    return {ours: _ctrl.get(ic, theirs) for ours, theirs in CTRL_NAMES.items()}


#: the largest stall a yield bit of 1 encodes (yield_predict.hard_rule): a stall of 0, or of 12 or more,
#: needs yield 0. The CUDA 13.5 schemas' control_legality tables route no word that breaks this on sm_100a
#: or sm_120a, but a path that never routes the word it ships (patch-words, apply) has only this package's
#: own check to name the field
YIELD_MAX_STALL = 11
#: the code that starts the refusal of a word whose stall of 12 or more carries yield 1
UNENCODABLE_YIELD = "unencodable_yield"
#: the code that starts the export's refusal of a word whose instruction bits route but whose control word
#: the schema's control_legality table refuses for some other reason (a write barrier on an instruction
#: without a register result, a read barrier on a control op, a reuse bit it cannot honour)
ILLEGAL_CONTROL = "illegal_control"


def yield_rule_broken(stall: int, yield_: int) -> str | None:
    """Why a stall and yield pair has no encoding, e.g. "stall 12 with yield 1: a stall of 12 or more
    needs yield 0", else None."""
    if not int(yield_):
        return None
    if int(stall) > YIELD_MAX_STALL:
        return "stall %d with yield 1: a stall of 12 or more needs yield 0" % int(stall)
    if int(stall) == 0:
        return "stall 0 with yield 1: a stall of 0 needs yield 0"
    return None


def unsupported_controls(control: dict):
    """Yield the reasons an ordinary schedule cannot represent these decoded controls."""
    why = yield_rule_broken(control["stall"], control["yield"])
    if why:
        yield f"the schema rejects {why}"
    for name in ("wr_barrier", "rd_barrier"):
        if control[name] == 6:
            yield f"{name} 6 is reserved in the scheduler"


def refuse_unencodable_yield(rows_words, *, label: str) -> None:
    """Refuse with ``unencodable_yield`` when a word about to ship has a stall of 12 or more with yield
    1. ``rows_words`` are ``(row, 128-bit word)`` pairs. Stall 0 with yield 1 is not judged here, because
    no edit path is known to write it; rawword.py refuses it for a raw word."""
    for i, w in rows_words:
        c = decode_control_word(int(w))
        if c["yield"] and c["stall"] > YIELD_MAX_STALL:
            raise ValueError(
                "%s: %s: row %d (pc 0x%x, word %032x) has %s. For a checked edit, "
                "keep the stall at 11 or less, or clear the yield"
                % (UNENCODABLE_YIELD, label, i, 16 * i, int(w),
                   yield_rule_broken(c["stall"], c["yield"])))


def decode_control(enc: bytes) -> dict:
    """Decode the scheduling control word of a 16-byte instruction encoding."""
    return decode_control_word(int.from_bytes(enc[:INSTR_BYTES], "little"))


def encode_control(enc: bytes, *, stall=None, yield_=None, wr_barrier=None,
                   rd_barrier=None, wait_mask=None, reuse=None) -> bytes:
    """One complete instruction with the named control fields replaced (None keeps one)."""
    if len(enc) != INSTR_BYTES:
        raise ValueError(f"expected one {INSTR_BYTES}-byte instruction, got {len(enc)} bytes")
    ic = put_control(int.from_bytes(enc, "little"),
                     {"stall": stall, "yield": yield_, "wr_barrier": wr_barrier,
                      "rd_barrier": rd_barrier, "wait_mask": wait_mask, "reuse": reuse})
    return ic.to_bytes(INSTR_BYTES, "little")


def control_str(enc: bytes, *, reuse: bool = False) -> str:
    """The control span of an encoding (``{S13 Y W- R- B1}``, rsi_core.ctrl.span); ``reuse=True``
    appends ``reuse=<4 bits>`` when any is set, for outputs that show no instruction text."""
    word = int.from_bytes(enc[:INSTR_BYTES], "little")
    out = _ctrl.span(word)
    bits = _ctrl.get(word, "reuse")
    if reuse and bits:
        out += " reuse=%s" % format(bits, "04b")
    return out


def decode_instr(idx: int, disasm: str, enc: bytes) -> dict:
    """The per-instruction dict of find_hazards and the CLI: ``yield`` is the raw bit (1 = keep issuing)."""
    ctrl = decode_control(enc)
    dest, reads = _analyze.dest_and_reads(disasm)
    op = _analyze.strip_pred(disasm).split()[0] if disasm.strip() else ""
    return {"idx": idx, "disasm": disasm, "op": op, "stall": ctrl["stall"],
            "yield": ctrl["yield"],
            "wr_barrier": ctrl["wr_barrier"], "wait_mask": ctrl["wait_mask"],
            "control": control_str(enc),
            "dest": dest, "reads": reads}


class CubinText:
    """Bounds-checked ELF64 reader of kernel ``.text.*`` sections; it never writes."""

    def __init__(self, data: bytes):
        self.data = bytes(data)
        self.sections = self._parse_sections()  # name -> (off, size)

    def _parse_sections(self) -> dict:
        d = self.data
        return {
            name: (off, size)
            for name, _base, off, size in iter_sections(d, strict=True)
            if name.startswith(".text.") and off + size <= len(d)
        }

    def kernel_names(self):
        return [n[len(".text."):] for n in self.sections]

    def _section(self, kernel: Optional[str]):
        if kernel is None:
            if len(self.sections) != 1:
                raise ValueError("multiple kernels; specify one of %s" % self.kernel_names())
            return next(iter(self.sections.values()))
        key = ".text." + kernel
        if key not in self.sections:
            # ValueError, as on the multi-kernel path, so the CLI catches it
            raise ValueError("no kernel %r (have %s)" % (kernel, self.kernel_names()))
        return self.sections[key]

    def rows(self, kernel: Optional[str] = None) -> int:
        """How many instructions the kernel holds, from its section's size alone."""
        return self._section(kernel)[1] // INSTR_BYTES

    def instructions(self, kernel: Optional[str] = None):
        """[(idx, file_offset, enc16)] of the kernel's instruction stream."""
        off, size = self._section(kernel)
        n = size // INSTR_BYTES
        return [(i, off + i * INSTR_BYTES,
                 bytes(self.data[off + i * INSTR_BYTES: off + (i + 1) * INSTR_BYTES]))
                for i in range(n)]

    def kernel_name(self, kernel: Optional[str]) -> str:
        """``kernel``, or the only kernel's name when it is None."""
        self._section(kernel)  # the same checks and errors
        return kernel if kernel is not None else self.kernel_names()[0]


# seconds `cuda-edit patch-words` may run; a hung child refuses the write
PATCH_WORDS_TIMEOUT_S = 120


def _cuda_edit_overridden() -> bool:
    """True when $CUDA_EDIT names a non-default binary or locate_cuda_edit was replaced."""
    if _tools.locate_cuda_edit is not _ORIG_LOCATE_CUDA_EDIT:
        return True
    raw = (os.environ.get("CUDA_EDIT") or "").strip()
    if not raw:
        return False
    from rsi_core import paths as _paths
    try:
        p = os.path.realpath(os.path.expanduser(raw))
        root = _paths.unit_root("cudaparsers")
        for prof in ("release", "debug"):
            cand = os.path.join(root, "target", prof, "cuda-edit")
            if os.path.isfile(cand):
                return p != os.path.realpath(cand)
    except (OSError, _paths.Unresolved):
        return True
    return True


def _patch_words_subproc(data: bytes, name: str, lines: list[str]) -> bytes:
    import subprocess
    import tempfile
    try:
        exe = _tools.locate_cuda_edit()
    except SystemExit as exc:
        raise ValueError("same-size writes go through cuda-edit patch-words: %s" % exc) from None
    with tempfile.TemporaryDirectory(prefix="kbox_patch_words_") as d:
        src, out, plist = (os.path.join(d, n) for n in ("in.cubin", "out.cubin", "patches.txt"))
        with open(src, "wb") as f:
            f.write(data)
        with open(plist, "w") as f:
            f.writelines(lines)
        try:
            proc = subprocess.run([str(exe), "patch-words", src, name, out, plist],
                                  capture_output=True, text=True, timeout=PATCH_WORDS_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            raise ValueError("cuda-edit patch-words ran longer than %d s: refusing the write"
                             % PATCH_WORDS_TIMEOUT_S) from None
        if proc.returncode != 0:
            raise ValueError("cuda-edit patch-words refused the write: %s"
                             % (proc.stderr.strip() or "exit %d" % proc.returncode))
        with open(out, "rb") as f:
            return f.read()


def patch_words(data: bytes, kernel: Optional[str], words: dict, rows: Optional[dict] = None, *,
                notes: Optional[list] = None) -> bytes:
    """``data`` with ``kernel``'s instructions replaced (``words``: index -> 16-byte encoding), through
    `cudaparsers_native` or `cuda-edit patch-words`, which checks each slot first and refuses a compressed
    section or a non-CUDA ELF. The output must be the input with exactly those slots replaced, and its tables of
    code offsets must still hold (:func:`check_tables`). ``rows`` names, for a writer that moves
    instructions between slots, the input index each changed slot's instruction came from (index ->
    index; a slot it does not name keeps its own). A write that changes a slot also clears every
    .reuse flag of the patched kernel that a later read could hit stale (:func:`stale_reuse_words`,
    the reported case), so it may replace more slots than ``words`` names, and notes each cleared flag
    (``reuse_cleared``, one line on stderr) once the write has passed every check here. A caller with a
    gate of its own after this one passes ``notes`` (a list), which takes the note instead, and records it
    once its last gate has passed (reuse_cache.record_notes). On a suspended arch a clear that
    would change control refuses, naming the flags. Raises IndexError for an index outside the kernel,
    ValueError otherwise."""
    return _patch_slots(data, kernel, words, rows, notes, exact=False)


def _patch_slots(data, kernel, words, rows, notes, *, exact: bool) -> bytes:
    """Keep cuda-edit's bounds and byte checks for both ordinary and experimental writes.

    Only a forced experiment keeps a requested control pattern verbatim, including reuse bits.
    Its caller records the unverified verdict before returning the bytes.
    """
    ct = CubinText(data)
    name = ct.kernel_name(kernel)
    off, size = ct._section(kernel)

    def changed_slots(words):
        lines, pairs, native_patches = [], [], []
        for idx in sorted(words):
            enc = bytes(words[idx])
            if len(enc) != INSTR_BYTES:
                raise ValueError("encoding must be %d bytes" % INSTR_BYTES)
            if not (0 <= idx < size // INSTR_BYTES):
                raise IndexError("instruction index %d out of range" % idx)
            old = ct.data[off + idx * INSTR_BYTES: off + (idx + 1) * INSTR_BYTES]
            if old != enc:
                pairs.append((old, enc))
                addr = idx * INSTR_BYTES
                lines.append("%x %x %x\n" % (addr, int.from_bytes(old, "little"),
                                             int.from_bytes(enc, "little")))
                native_patches.append((addr, old, enc))
        return lines, pairs, native_patches
    lines, pairs, native_patches = changed_slots(words)
    if not lines:
        return bytes(data)
    from kerneltools.sassedit import suspension as _suspension
    what = "patch-words of %s" % name
    # no changed control field on a suspended arch (suspension.py), the caller's own words first
    _suspension.check_slots(data, pairs, what)
    cleared, reuse_note = (None, None) if exact else stale_reuse_words(data, name, words, rows)
    if cleared:
        words = {**words, **cleared}
        lines, pairs, native_patches = changed_slots(words)
        try:
            _suspension.check_slots(data, pairs, what)
        except ValueError as e:
            raise _suspended_clear(name, reuse_note, e) from None
    if not exact:
        refuse_unencodable_yield(
            ((idx, int.from_bytes(bytes(words[idx]), "little")) for idx in sorted(words)),
            label=what)
    from rsi_core import cudaparsers_native as _cn
    if _cn.mode() != "shadow-strict" and _cuda_edit_overridden():
        new = _patch_words_subproc(data, name, lines)
    else:
        new = _cn.choose(
            "patch_words",
            lambda: _cn.patch_words(data, name, native_patches),
            lambda: _patch_words_subproc(data, name, lines),
        )
    # the output must be the input with exactly the named slots replaced: any other byte refuses
    want = bytearray(data)
    for idx in words:
        want[off + idx * INSTR_BYTES: off + (idx + 1) * INSTR_BYTES] = bytes(words[idx])
    if new != bytes(want):
        diff = next((i for i in range(min(len(new), len(want))) if new[i] != want[i]),
                    min(len(new), len(want)))
        raise ValueError("cuda-edit patch-words wrote other bytes than the named "
                         "slots (%d bytes out, %d expected; first difference at "
                         "file offset %#x): refusing the write"
                         % (len(new), len(want), diff))
    # a CUDA cubin whichever binary wrote it: a CUDA_EDIT stand-in must not widen that
    machine = int.from_bytes(new[18:20], "little") if len(new) >= 20 else None
    if new[:4] != b"\x7fELF" or machine != EM_CUDA:
        raise ValueError("patch_words: the cubin is not a CUDA ELF (e_machine %s, want %d): "
                         "refusing the write" % (machine, EM_CUDA))
    check_tables(data, new, name, rows, trial=exact)
    if reuse_note is not None and notes is not None:
        notes.append(reuse_note)
    elif reuse_note is not None:    # noted only once the words are sure to ship
        import sys
        from kerneltools.sassedit import reuse_cache as _reuse
        _reuse.record_notes([reuse_note], file=sys.stderr)
    return new


def _suspended_clear(kernel: str, note: Optional[dict], exc: ValueError) -> ValueError:
    """The refusal of a patch on a suspended arch whose words change no control field but whose .reuse
    clear would: it names the flags the rule must clear, then gives the suspended-arch refusal's own words."""
    from kerneltools.sassedit import common as _common
    from kerneltools.sassedit import reuse_cache as _reuse
    flags = ", ".join("row %d %s slot %s (%s)" % (f["row"], f["register"], f["slot"], f["reason"])
                      for f in (note or {}).get("flags", [])[:8])
    return _common.refusal(_reuse.REFUSAL_KIND, (
        "%s: kernel %s: the stale .reuse rule must clear the .reuse flag(s) %s, and clearing them changes control bits, "
        "which this arch's suspended edits refuse (KI-327): %s" % (_reuse.REFUSAL_KIND, kernel, flags, exc)))


def stale_reuse_words(data: bytes, kernel: str, words: dict, rows: Optional[dict] = None) -> tuple:
    """The slots :func:`patch_words` must also write so that ``kernel``, patched with ``words``, ships no .reuse
    flag the rule of the reported case does not keep (reuse_cache.py), as ({index: 16-byte cleared word}, the note that names
    each cleared flag or None), over the whole patched kernel. The caller records the note once the words ship. A
    flag whose window the patch left as the input had it (reuse_cache.kept_as_input, the input being ``data``'s
    kernel with ``rows`` naming moved slots) ships unjudged. Of the rest, a flag whose bit the caller's word added
    (the input word at ``rows.get(i, i)`` lacks it) refuses (kind ``stale_reuse``), naming the flag to drop: the
    caller wrote it on purpose. Every other flag the rule does not keep is cleared. A patched kernel with no bit
    122..125 set anywhere is not decoded at all. An SM with no operand schema (sm_86, sm_87) has no rule to judge
    with, so every flag whose window the patch touched is cleared (reuse_cache.clear_words). Another section that
    one launch may run with the kernel is judged too, and refuses the patch when it holds a flag that must go
    (:func:`refuse_connected_reuse`). An ELF whose header names no SM gets no clear, as suspension.check_slots
    leaves it alone: cuda-edit's own checks judge it."""
    from kerneltools.sassedit import reuse_cache as _reuse
    from kerneltools.sassedit import suspension as _suspension
    sm = _suspension.cubin_sm(data)
    if not sm:
        return {}, None
    ct = CubinText(data)
    before = [int.from_bytes(enc, "little") for _i, _off, enc in ct.instructions(kernel)]
    after = list(before)
    for idx, enc in words.items():
        after[idx] = int.from_bytes(bytes(enc), "little")
    new, note = {}, None
    if any((w >> _reuse.REUSE_BIT0) & 0xF for w in after):
        rows = rows or {}

        def added(d):
            if d.row in words and not before[rows.get(d.row, d.row)] >> (_reuse.REUSE_BIT0 + d.slot) & 1:
                return "the caller's new word, whose flag the input word at that slot lacked"
            return None
        new, note = _reuse.clear_words(after, sm, kernel=kernel, cannot_clear=added, before=before,
                                       source=[rows.get(i, i) for i in range(len(after))])
    shipped = list(after)
    for idx, w in new.items():
        shipped[idx] = w
    # cuda-edit patch-words leaves the relocation tables as they are, so each slot keeps its own row's
    # relocations, whatever word ``rows`` moved there: Sections' rows by place
    refuse_connected_reuse(data, {kernel: shipped}, sm)
    return {idx: w.to_bytes(INSTR_BYTES, "little") for idx, w in new.items()}, note


#: the ELF section types of a relocation table (SHT_REL, SHT_RELA) and the size of one entry of each
_RELOCATION_ENTRY = {9: 16, 4: 24}
#: SHT_SYMTAB, the size of one Elf64_Sym, the offsets of its st_info and st_shndx, SHF_ALLOC, the symbol types
#: whose undefined symbol may be code (STT_NOTYPE, STT_FUNC), ET_REL, and the st_shndx values that name no section
#: of the cubin and still say where the symbol is (SHN_ABS, SHN_COMMON: a value, or data)
_SHT_SYMTAB, _SYMBOL_ENTRY, _SYMBOL_INFO, _SYMBOL_SHNDX, _SHF_ALLOC = 2, 24, 4, 6, 0x2
_MAYBE_CODE_TYPES = (0, 2)
_ET_REL = 1
_SHN_PLAIN = (0xFFF1, 0xFFF2)
#: the section a relocation names when its symbol may be code in any section (code_addresses)
ANY_SECTION = "*"
#: what a relocation names when its symbol is code outside the cubin (code_addresses)
EXTERNAL = "<external>"


class CodeAddresses(NamedTuple):
    """The code addresses a cubin's relocations write, and where (code_addresses).
    - ``named``: {.text section: the .text sections whose code addresses its own relocations write into its
      words, ANY_SECTION among them for a symbol that may be code anywhere and EXTERNAL for code outside the
      cubin}.
    - ``taken``: every section whose code address some relocation of a loaded section writes, a .text section
      or a data one (.nv.constant*, .nv.global.init), its own baked return addresses included: the
      address-taken sections.
    - ``relocated``: {.text section: the rows a loaded relocation patches (r_offset // 16), whatever it names},
      none by default."""
    named: dict
    taken: frozenset
    relocated: Mapping = MappingProxyType({})


def code_addresses(data: bytes) -> Optional[CodeAddresses]:
    """The code addresses the cubin ``data``'s REL and RELA tables write (CodeAddresses). An entry names a symbol
    (r_info's high 32 bits, in the table's symbol table), and the symbol's section (st_shndx) is where the address
    points: a .text section, or, for an undefined symbol of no type or a function type, code outside the cubin.
    In a linked cubin that is EXTERNAL, a function the driver provides (vprintf, __assertfail, malloc), which
    returns to its caller and runs no code of the cubin. In a relocatable one (ET_REL, `nvcc -dc`) it is
    ANY_SECTION, since the function another object defines may call back into any section of this one. Symbol 0
    names no section, so its entry writes a plain value, and so does a symbol at SHN_ABS or SHN_COMMON; any other
    st_shndx past the section table (SHN_XINDEX) is ANY_SECTION. A table of a section that is not loaded
    (SHF_ALLOC clear: the debug tables) writes nothing a warp reads. None when the cubin cannot be read, a table
    or its symbol table lies outside it, an entry names a symbol past its table, or a table that names a .text
    section is of another form, so that nothing can be told from them; a .nv.merc. table describes Mercury's
    copy, not the SASS, as in linked_edit._check_relocations."""
    from rsi_core.elf_sections import sections
    try:
        table = sections(data)
    except ValueError:
        return None
    relocatable = int.from_bytes(data[16:18], "little") == _ET_REL
    named: dict = {}
    taken: set = set()
    relocated: dict = {}
    for s in table:
        size = _RELOCATION_ENTRY.get(s.type)
        if size is None:
            if (s.name is not None and ".text." in s.name and "rel" in s.name.split(".text.", 1)[0]
                    and s.size > 0 and ".nv.merc." not in s.name):
                return None         # a relocation table of .text that this cannot read
            continue
        target = table[s.info] if s.info < len(table) else None
        symtab = table[s.link] if s.link < len(table) else None
        if (target is None or symtab is None or symtab.type != _SHT_SYMTAB or s.offset + s.size > len(data)
                or s.size % size or symtab.offset + symtab.size > len(data)):
            return None
        if not target.flags & _SHF_ALLOC:
            continue
        here = target.name[len(".text."):] if (target.name or "").startswith(".text.") else None
        for at in range(s.offset, s.offset + s.size, size):
            if here is not None:
                relocated.setdefault(here, set()).add(int.from_bytes(data[at:at + 8], "little") // INSTR_BYTES)
            symbol = int.from_bytes(data[at + 12:at + 16], "little")
            if (symbol + 1) * _SYMBOL_ENTRY > symtab.size:
                return None
            entry = symtab.offset + symbol * _SYMBOL_ENTRY
            kind = data[entry + _SYMBOL_INFO] & 0xF
            home = int.from_bytes(data[entry + _SYMBOL_SHNDX:entry + _SYMBOL_SHNDX + 2], "little")
            home_name = (table[home].name or "") if 0 < home < len(table) else ""
            if home_name.startswith(".text."):
                code = home_name[len(".text."):]
            elif symbol and home == 0 and kind in _MAYBE_CODE_TYPES:
                code = ANY_SECTION if relocatable else EXTERNAL
            elif symbol and home >= len(table) and home not in _SHN_PLAIN:
                code = ANY_SECTION
            else:
                continue            # a data address or a plain value
            taken.add(code)
            if here is not None:
                named.setdefault(here, set()).add(code)
    return CodeAddresses({name: frozenset(codes) for name, codes in named.items()}, frozenset(taken),
                         {name: frozenset(rows) for name, rows in relocated.items()})


class Sections:
    """The .text sections of the cubin ``data`` as an edit ships them, each read once: ``changed`` ({name: words})
    over ``data``'s words, and ``shipped(name)`` for an unchanged section that may ship other words than
    ``data``'s (a workspace bin an earlier round wrote): (its words, each row's origin as ``origins`` gives one,
    or None to match rows by place), or None. ``texts(name)`` is reuse_cache.decoded_texts' (texts, whether the
    SM has a schema). ``key(name)`` keys the session's memos of a section: the SM, the decoder's schema
    (reuse_cache.schema_identity) and the words' sha256, all that a judgement of the words reads. ``origins``
    ({changed name: each row's origin, the input row of ``data``'s section whose relocations patch it, None for
    a row no relocation follows}) gives each row's relocations (sources, input_rows); a section with no origins
    keeps each row's relocations at its own place, as cuda-edit patch-words does."""

    def __init__(self, data: bytes, changed: dict, sm: int, shipped=None, origins=None):
        self.data, self.sm, self.shipped = data, sm, shipped
        self.ct = CubinText(data)
        self.names = self.ct.kernel_names()
        self.changed = {name: list(w) for name, w in changed.items()}
        self.origins = dict(origins or {})
        self._words = dict(self.changed)
        self._rewritten = set(self.changed)
        self._texts: dict = {}
        self._keys: dict = {}
        self._schema = None

    def input_words(self, name: str) -> list:
        """The section's words in ``data``."""
        return [int.from_bytes(e, "little") for _i, _o, e in self.ct.instructions(name)]

    def words(self, name: str) -> list:
        if name not in self._words:
            got = self.shipped(name) if self.shipped is not None else None
            self._words[name] = self.input_words(name)
            if got is not None:
                words, origins = list(got[0]), got[1]
                in_place = origins is None or list(origins) == list(range(len(words)))
                if words != self._words[name] or not in_place:
                    self._words[name] = words
                    self._rewritten.add(name)
                    if origins is not None:
                        self.origins[name] = list(origins)
        return self._words[name]

    def rewritten(self, name: str) -> bool:
        """Whether the section is changed, or ships a workspace bin whose words or origins differ from ``data``'s
        (a delete and reinsert of the same word drops the row's relocations)."""
        self.words(name)
        return name in self._rewritten

    def texts(self, name: str) -> tuple:
        from kerneltools.sassedit import reuse_cache as _reuse
        if name not in self._texts:
            self._texts[name] = _reuse.decoded_texts(self.words(name), self.sm, kernel=name)
        return self._texts[name]

    def key(self, name: str) -> tuple:
        import hashlib
        from kerneltools.sassedit import reuse_cache as _reuse
        if self._schema is None:
            self._schema = (self.sm,) + _reuse.schema_identity(self.sm)
        if name not in self._keys:
            words = b"".join(w.to_bytes(INSTR_BYTES, "little") for w in self.words(name))
            self._keys[name] = self._schema + (hashlib.sha256(words).hexdigest(),)
        return self._keys[name]

    def facts(self, name: str) -> tuple:
        """reuse_cache.section_facts of the section's texts, kept on the session under key(name), so an unchanged
        section is decoded once a session, not on every edit."""
        from kerneltools.sassedit import reuse_cache as _reuse
        memo = _session.current().reuse_sections
        key = self.key(name)
        if key not in memo:
            if len(memo) >= UNCHANGED_MEMO_MAX:
                memo.clear()
            memo[key] = _reuse.section_facts(self.texts(name)[0])
        return memo[key]

    def sources(self, name: str) -> list:
        """Each row's origin in section ``name``: the input row whose relocations patch it, or None."""
        origins = self.origins.get(name)
        return list(origins) if origins is not None else list(range(len(self.words(name))))

    def in_place(self, name: str) -> bool:
        """Whether section ``name`` ships each input row at its own place: the input's words, each row its own
        origin."""
        words = self.words(name)
        return words == self.input_words(name) and self.sources(name) == list(range(len(words)))

    def input_rows(self, name: str) -> frozenset:
        """The rows of section ``name`` that ship the input word their origin names, so the relocations that
        patched that word patch it as they did. A row an edit wrote, or moved where no relocation follows it
        (origin None) or where another row's relocations patch it, is not one."""
        before = self.input_words(name)
        return frozenset(i for i, (w, src) in enumerate(zip(self.words(name), self.sources(name)))
                         if src is not None and 0 <= src < len(before) and before[src] == w)


def connected_sections(sections: Sections) -> dict:
    """{unchanged section with a reuse bit set: the changed section it joins}: the sections one warp may
    run together with a changed one, read from where each section's transfers and the cubin's relocations may
    lead, on the safe side.

    In a relocatable cubin (ET_REL, `nvcc -dc`), another object's kernel may call any global function or take its
    address at link time, and its functions may call back, so every flagged section joins an edit there (the
    simplest sound form). In a linked cubin, a warp runs one kernel launch: it starts at
    a kernel entry, in that entry's section, and goes from section S to another section T only when S may leave
    to T.
    1. a relocation in S writes an address of T's code into S's words (code_addresses: a relocated CALL.ABS, JMP
       or BRA, or a baked address);
    2. S holds a transfer whose target a register or memory holds (reuse_cache.section_facts: a return through a
       register, BRX, JMX, CALLU, a CALL through a register), and T is address-taken: some relocation of a loaded
       section, code or data (a constant bank, a global's initial value), writes an address of T's code. A load
       places each section on its own, so no other address of T can reach a register or memory;
    3. S may leave to every section when section_facts finds a row that may go anywhere (a row it cannot route,
       a relative target outside the section, misaligned or unreadable, a RET through RZ among them, a last row
       that may run on), an absolute target with no relocation naming code in S, or a relocation whose symbol may
       be code in any section (ANY_SECTION). A driver function a linked cubin calls (EXTERNAL) runs none of the
       cubin's code and returns to its caller, so it leads to no section.
    4. S may leave to every section, whatever relocations it holds, when this edit, or the earlier round that
       wrote the workspace bin S ships, did not leave each row of S in place (Sections.in_place) and
       a. wrote or moved an absolute transfer (a row that is not one of Sections.input_rows), which no relocation
          follows;
       b. wrote a row whose origin a relocation patches (Sections.sources, CodeAddresses.relocated), whatever
          kind of row it is, as the relocation then writes into the edit's word, or left a relocated input row
          shipping as no input row (rewritten, deleted, or deleted and reinserted), so a baked address such as a
          return-address MOV loses its relocation;
       c. S holds an LEPC row: an LEPC reads its
          own pc, so a written or moved row may make it name any code, another section's among them, which a
          call or jump through a register then reaches with no relocation taking that address. ptxas's own
          `LEPC R20, 0x20` before `CALL.ABS.NOINC R2` (a driver call's return address) in a section left in place
          keeps the model above.
    A launch of K runs the closure of "may leave to" from K's section, and when a changed section is in that run,
    every other flagged section of the run joins it. The model is per launch, not a closure across launches:
    where kernels K0 and K1 both call device function F and no relocation takes K1's address, an edit of K0 joins
    F (K0's run holds K0 and F) and never K1, so this K0/K1/F case is no hazard: no warp runs both K0 and
    K1, and K1's flags only meet F's rows, which the edit of K0 leaves as they are. A kernel that bakes its own
    return address before a CALL.ABS is address-taken, though, so F's return may land in it on the safe side, and
    then K0's run holds K1. Where the symbol table or a relocation table cannot be read, or the symbol table
    names no kernel entry, every section joins."""
    from kerneltools.sassedit import linked as _linked
    from kerneltools.sassedit import reuse_cache as _reuse
    s = sections
    flagged = [n for n in s.names if n not in s.changed
               and any((w >> _reuse.REUSE_BIT0) & 0xF for w in s.words(n))]
    if not flagged:
        return {}
    first = sorted(s.changed)[0]
    if int.from_bytes(s.data[16:18], "little") == _ET_REL:
        return {n: first for n in flagged}
    try:
        fns = _linked.functions(s.data)
    except ValueError:
        fns = []
    code = code_addresses(s.data)
    entries = sorted({f.section for f in fns if f.layout == _linked.KERNEL} & set(s.names))
    if code is None or not entries:
        return {n: first for n in flagged}
    everywhere = frozenset(s.names)
    leaves: dict = {}

    def edited_anywhere(n):     # point 4
        if not s.rewritten(n) or s.in_place(n):
            return False
        kept, sources = s.input_rows(n), s.sources(n)
        patched = {r for r in code.relocated.get(n, ()) if r < len(s.input_words(n))}
        written = [i for i in range(len(sources)) if i not in kept]
        if any(sources[i] in patched for i in written) or patched - {sources[i] for i in kept}:
            return True                                                 # b
        texts = s.texts(n)[0]
        return (any(_reuse.root_of(t) == "LEPC" for t in texts)        # c
                or any(_reuse.transfer_target(texts[i]) == "absolute" for i in written))   # a

    def leaves_to(n):
        if n not in leaves:
            facts = s.facts(n)
            named = code.named.get(n, frozenset())
            out = named | (code.taken if facts.register else frozenset())
            if facts.anywhere or ANY_SECTION in out or (facts.absolute and not named) or edited_anywhere(n):
                out = everywhere
            leaves[n] = (out & everywhere) - {n}
        return leaves[n]
    joined: dict = {}
    for k in entries:
        run, todo = {k}, [k]
        while todo:
            for t in leaves_to(todo.pop()) - run:
                run.add(t)
                todo.append(t)
        for c in sorted(set(s.changed) & run):
            for n in flagged:
                if n in run and n != c:
                    joined.setdefault(n, c)
    return joined


#: the sections a session found clean (refuse_connected_reuse, clear_connected_reuse), and each section's
#: section_facts (Sections.facts), before each memo starts over
UNCHANGED_MEMO_MAX = 4096


def _judge_connected(data: bytes, changed: dict, sm: Optional[int], shipped, judge, origins=None) -> None:
    """``judge(name, joined, words, texts, schema, arch)`` on each section of ``data`` that a launch may run with a
    section of ``changed`` (:func:`connected_sections`) and that the session has not found clean; it answers
    whether the section is clean. The session remembers each clean section under Sections.key: only a flag whose
    window reaches a transfer is judged, and every such walk ends in a reason to clear whatever the classifier
    reads, so the verdict rests on the words, the SM and the schema alone. A cubin with one .text section joins
    nothing."""
    from kerneltools.sassedit import sched as _sched
    if not sm:
        return
    s = Sections(data, changed, sm, shipped, origins)
    if len(s.names) < 2:
        return
    joined = connected_sections(s)
    if not joined:
        return
    arch = _sched._sched_arch_for_sm(sm)
    memo = _session.current().reuse_unchanged
    for name, c in sorted(joined.items()):
        key = s.key(name)
        if key in memo:
            continue
        texts, has_schema = s.texts(name)
        if judge(name, c, s.words(name), texts, has_schema, arch):
            if len(memo) >= UNCHANGED_MEMO_MAX:
                memo.clear()
            memo.add(key)


def refuse_connected_reuse(data: bytes, changed: dict, sm: Optional[int], shipped=None, origins=None) -> None:
    """The stale .reuse rule across .text sections: refuse (kind ``stale_reuse``) an edit of the sections ``changed`` ({name: its
    words as they ship}) of the cubin ``data`` when another section that a launch may run with one of them
    (:func:`connected_sections`) holds a .reuse flag the rule must clear (reuse_cache.refuse_unchanged). The edit
    ships that section's bytes as they are, so it cannot clear the flag, and a transfer may carry its
    entry into the changed rows or bring one back from them. ``shipped`` and ``origins`` as :class:`Sections`
    takes them. apply-project and patch_words judge this way; the in-place function edit clears instead
    (:func:`clear_connected_reuse`)."""
    from kerneltools.sassedit import reuse_cache as _reuse

    def judge(name, c, words, texts, schema, arch):
        _reuse.refuse_unchanged(texts, words, arch, kernel=name, changed=c, schema=schema)
        return True
    _judge_connected(data, changed, sm, shipped, judge, origins)


def clear_connected_reuse(data: bytes, changed: dict, sm: Optional[int]) -> dict:
    """{section: ({row: cleared word}, note)} for each section of ``data`` that a launch may run with a section of
    ``changed`` ({name: its words as they ship}) and that holds a .reuse flag the rule must clear
    (reuse_cache.clear_unchanged): the words an in-place function edit writes there (linked_edit).
    Only reuse bits change, every cleared word reads as the same row without its .reuse
    (reuse_cache.check_redecoded, which names both sections when it refuses), and a set bit no port names or a
    check that cannot load still refuses."""
    from kerneltools.sassedit import reuse_cache as _reuse
    out: dict = {}

    def judge(name, c, words, texts, schema, arch):
        new, note = _reuse.clear_unchanged(texts, words, arch, kernel=name, changed=c, schema=schema)
        if note is not None:
            out[name] = (new, note)
        return note is None
    _judge_connected(data, changed, sm, None, judge)
    return out


def check_tables(before: bytes, after: bytes, kernel: str, rows: Optional[dict] = None, *,
                 trial: bool = False) -> None:
    """Refuse (ValueError, kind ``nvinfo_tables``) an in-place edit of ``kernel`` that leaves a table
    of code offsets in its ``.nv.info`` wrong: a listed instruction changed kind, an EXIT appeared
    or went with its table unchanged, or a table cuda-edit cannot rewrite sits over changed code
    (rsi_core.nvinfo_tables). ``rows`` as :func:`patch_words` takes it."""
    from rsi_core import nvinfo_tables as _tables
    n = len(CubinText(after).instructions(kernel))
    origin = [i * INSTR_BYTES for i in range(n)]
    for slot, src in (rows or {}).items():
        origin[slot] = src * INSTR_BYTES
    kinds = None
    if trial:
        from kerneltools.sassedit import force_words
        kinds = force_words.table_kinds(after)
    problems = _tables.check_cubin(before, after, {kernel: origin}, kinds=kinds)
    if problems:
        hint = ("\nA fixed-slot trial keeps the original tables. Use an ordinary edit to place "
                "the instruction first, then force its control bits." if trial else "")
        exc = ValueError("nvinfo_tables: the edit would leave the .nv.info tables of code offsets "
                         "wrong, so nothing was written:\n  " + "\n  ".join(problems[:12]) + hint)
        exc.kind = "nvinfo_tables"  # type: ignore[attr-defined]
        raise exc


def assembler_for_schema_path(path):
    """One assembler per schema file per session, keyed by realpath, so this module and sass_workflow
    never load one schema twice. A schema file that holds other bytes than this session first read
    refuses: the session's memos are keyed by path, so the process must restart. The same
    bytes under a new identity (a hard link, a touch) are no change."""
    import sass_assemble  # type: ignore
    key = os.path.realpath(path)
    cache = _session.current().assemblers

    def unchanged():
        try:
            _tools.schema_file_unchanged(path)  # as spelled: a symlink too
            if os.path.abspath(str(path)) != key:
                _tools.schema_file_unchanged(key)
        except _tools.SchemaFileChanged as e:
            raise sass_assemble.SchemaChangedError(str(e)) from e
    unchanged()
    asm = cache.get(key)
    if asm is not None and getattr(asm, "schema_changed", False):
        raise sass_assemble.SchemaChangedError(
            f"the schema at {key} changed on disk after this process loaded "
            "it; its KernelBox caches still hold the old schema, so edits "
            "refuse rather than mix the two: restart the process")
    if asm is None:
        asm = sass_assemble.load(key)
        unchanged()  # replaced while it loaded: not cached
        cache[key] = asm
    return asm


def assembler_dir() -> Optional[str]:
    """The sass-isa root whose schemas the assembler reads, or None: rsi_core.paths.unit_root
    ("sass-isa"), where KBOX_SASS_ASSEMBLER_DIR (a Modal image's overlay, which proves itself as a
    root) is an alias of SASS_ISA_ROOT, when the tools/ that sched.tools_on_path imports the
    assembler from (rsi_core.paths.tools_dir) holds sass_assemble.py. An override that does not prove
    itself is refused, never skipped."""
    try:
        from rsi_core import paths
    except ImportError:
        return None
    from kerneltools.sassedit import sched as _sched
    name = _sched._set_override("SASS_ISA_TOOLS")      # the override that picks the tools, if any
    try:
        tools, root = paths.tools_dir(), paths.unit_root("sass-isa")
        if not os.path.isfile(os.path.join(tools, "sass_assemble.py")):
            raise paths.Unresolved("sass-isa", name, f"{tools} does not hold sass_assemble.py")
        return root
    except paths.Unresolved:
        if name:
            raise  # a set override that does not prove itself
        return None


def assembler_available() -> bool:
    """Whether the optional SASS-text assembler backend is present; without it assemble() raises."""
    return assembler_dir() is not None


def deferred_verify():
    """Batch the oracle cross-checks of a loop of assemble() calls into one nvdisasm probe at block exit
    (~115 ms once instead of per row). Still fail-closed: it raises OracleMismatchError at exit,
    before the encodings are used. A no-op when verification is off or the checkout predates the API."""
    import contextlib

    @contextlib.contextmanager
    def _noop():
        yield

    if not _oracle_verify_default() or assembler_dir() is None:
        return _noop()
    from kerneltools.sassedit import sched as _sched
    _sched.tools_on_path()
    try:
        import sass_assemble
        return sass_assemble.deferred_oracle_verify()
    except (ImportError, AttributeError):
        return _noop()


def assemble_verified(asm, text: str, *, control=None, reuse=None, oracle_verify: bool = True):
    """``asm.assemble`` with the nvdisasm cross-check of the produced bytes: the one seam onto
    sass_assemble's ``oracle_verify``. A checkout predating it fails closed while verification is on.
    An ATOM or ATOMG word on sm_80 to sm_89 gets the edited kernel's descriptor pair in its hidden field,
    or refuses where none is known (``kernel_pair_word``)."""
    try:
        result = asm.assemble(text, control=control, reuse=reuse, oracle_verify=oracle_verify)
    except TypeError as exc:
        # only "unexpected keyword argument 'oracle_verify'" means an old checkout; another TypeError
        # that mentions it is a real failure and must not downgrade to the unverified call
        msg = str(exc)
        if "oracle_verify" not in msg or "unexpected keyword argument" not in msg:
            raise
        if oracle_verify:
            raise RuntimeError(
                "the resolved sass-isa checkout's tools/sass_assemble.py predates "
                "oracle_verify= (the nvdisasm cross-check that catches silent wrong "
                "bits from a wrong schema). Update the checkout, or set "
                "SASS_ASSEMBLE_ORACLE_VERIFY=0 to assemble schema-verified only.") from exc
        result = asm.assemble(text, control=control, reuse=reuse)
    word = kernel_pair_word(asm, text, result)
    if word != result["ic"]:
        result = dict(result, ic=word)      # the assembler may hand back its own cached dict
    return result


def _arch_of(asm) -> Optional[str]:
    arch_of = getattr(asm, "_schema_arch", None) or getattr(asm, "_dir_arch", None)
    return (arch_of() or None) if callable(arch_of) else None


def kernel_pair_word_needed(asm, text: str, result: dict) -> bool:
    """``hidden_desc.kernel_pair_word_needed`` for an ``asm.assemble`` ``result``: its word depends on the
    kernel it lands in, so no cache may keep it."""
    from kerneltools.sassedit import hidden_desc
    return hidden_desc.kernel_pair_word_needed(result.get("sass") or text, result["ic"], _arch_of(asm))


def kernel_pair_word(asm, text: str, result: dict) -> int:
    """``hidden_desc.kernel_pair_word`` for the word of an ``asm.assemble`` ``result`` built from ``text``,
    read with the instruction the engine parsed (``result["sass"]``: no comments, guard and operands as
    encoded, so no comment form can hide a root or add a `desc[...]` or a URk; a test
    double's result without one is read from ``text``), on the arch its schema models (its "arch" key or its
    schemas/<arch>/ directory: a schema copied elsewhere still names its arch)."""
    from kerneltools.sassedit import hidden_desc
    return hidden_desc.kernel_pair_word(result.get("sass") or text, result["ic"], _arch_of(asm))


def _oracle_verify_default() -> bool:
    """Author-facing assembly is nvdisasm-verified unless SASS_ASSEMBLE_ORACLE_VERIFY turns it off."""
    raw = os.environ.get("SASS_ASSEMBLE_ORACLE_VERIFY")
    if raw is None or not raw.strip():
        return True
    return raw.strip().lower() not in ("0", "false", "no", "off")


def assemble(text: str, arch: str = "sm_120a", *, stall=1, yield_=0, wr_barrier=7,
             rd_barrier=7, wait_mask=0, reuse=None, oracle_verify=None) -> bytes:
    """SASS text -> 16-byte encoding with explicit control bits through the optional backend
    (RuntimeError when absent). The produced word is decoded back through nvdisasm and refused on
    disagreement (OracleMismatchError): a schema wrong about a field emits bytes nvdisasm reads
    differently on 0.3-2.4% of legal texts. ``oracle_verify`` None follows SASS_ASSEMBLE_ORACLE_VERIFY.

    The assembler emits operand ``.reuse`` flags from the text; dropping them halves a
    bank-conflicted dual-issue stream (FADD.RM 1.98 vs 3.86), and a slot whose register the row writes
    must never get one. Edit from a real disassembly: it assembles the compute ops from
    their exact canonical form, not texture, surface, tensor, atomic or control ops (edit those by raw
    encoding)."""
    d = assembler_dir()
    if d is None:
        raise RuntimeError(
            "SASS text assembler backend not found. Set KBOX_SASS_ASSEMBLER_DIR (or SASS_ISA_ROOT) to an "
            "sass-isa checkout (with tools/sass_assemble.py + schemas/<arch>/schema.json), "
            "or edit by raw 16-byte encoding instead (encode_control/patch_words).")
    from kerneltools.sassedit import sched as _sched
    _sched.tools_on_path()
    schema = os.path.join(d, "schemas", arch, "schema.json")
    if not os.path.exists(schema) and arch == "sm_103a":
        schema = os.path.join(d, "schema.json")  # legacy flat root = sm_103a
    r = assemble_verified(
        assembler_for_schema_path(schema), text,
        control={"stall": stall, "yield": yield_, "wr_barrier": wr_barrier,
                 "rd_barrier": rd_barrier, "wait_mask": wait_mask},
        reuse=reuse,
        oracle_verify=(_oracle_verify_default() if oracle_verify is None
                       else bool(oracle_verify)))
    return r["ic"].to_bytes(INSTR_BYTES, "little")


# imported last: import cycles are harmless
from kerneltools.sassedit import tools as _tools  # noqa: E402
from kerneltools.sassedit import analyze as _analyze  # noqa: E402
_ORIG_LOCATE_CUDA_EDIT = _tools.locate_cuda_edit
