"""Prove that an original CUDA ELF entry cannot reach its local helper functions."""

from io import BytesIO
import struct

import contract_guard
from analyze_deps import classify_cached
from rsi_core.edit_suspension import cubin_sm

from .surface import STALL, VERIFY


_VERIFY_ARCHES = frozenset(("sm_100a", "sm_120a", "sm_103a"))


# These instructions cannot transfer control. Add a form here only when that
# fact holds for the entire root, including its modifier spellings.
ENTRY_OPS = frozenset(("HFMA2", "IMAD", "LDC", "LDCU", "MOV", "STG", "ULDC", "UMOV"))
DEBUG_SECTIONS = frozenset((".debug_line", ".debug_frame", ".nv_debug_line_sass"))
SHF_ALLOC = 2
SHF_EXECINSTR = 4
STO_CUDA_ENTRY = 0x10
ELF64_SYM_SIZE = 24
ELF64_SYM_OTHER = 5
MERC_RELA = 0x70000082

# CUDA metadata kinds in the eligible ptxas cubins. An unknown nonempty
# vendor section may describe load-time relocations, so it cannot prove an entry.
CUDA_METADATA = {
    0x70000000: (".nv.info",),
    0x70000001: (".nv.callgraph",),
    0x70000015: (".nv.merc.nv.shared.reserved.0",),
    0x70000083: (".nv.merc.nv.info",),
    0x70000085: (".nv.merc.symtab",),
    0x70000086: (".nv.compat",),
    0x7000008A: (".nv.merc.nv.callgraph",),
}


def straight_exit(texts):
    """Return the exit row of an entry with a proven straight-line prefix."""
    for row, text in enumerate(texts):
        root = classify_cached(text, allow_guess=True)[3]
        if root == "EXIT" and text.rstrip(" ;") == "EXIT":
            return row
        if root not in ENTRY_OPS:
            return None
    return None


def _vendor_metadata(elf, section, symbol):
    """Recognize CUDA metadata and relocations confined to the Mercury image."""
    kind = section["sh_type"]
    name = section.name
    if kind == MERC_RELA:
        target_index, symbol_table = section["sh_info"], section["sh_link"]
        if not (0 < target_index < elf.num_sections() and 0 < symbol_table < elf.num_sections()):
            return False
        target = elf.get_section(target_index)
        symbols = elf.get_section(symbol_table)
        return (name.startswith(".nv.merc.rela.")
                and target.name in (f".nv.capmerc.text.{symbol}", ".nv.merc.debug_frame",
                                    ".nv.merc.debug_line", ".nv.merc.nv_debug_line_sass")
                and not target["sh_flags"] & (SHF_ALLOC | SHF_EXECINSTR)
                and symbols.name == ".nv.merc.symtab" and symbols["sh_type"] == 0x70000085)
    if (kind, name) in ((0x70000000, f".nv.info.{symbol}"),
                        (0x70000016, f".nv.capmerc.text.{symbol}"),
                        (0x70000083, f".nv.merc.nv.info.{symbol}")):
        return True
    return name in CUDA_METADATA.get(kind, ())


def _runtime_relocates(elf, section_index, symbol):
    from elftools.elf.relocation import RelocationSection
    from elftools.elf.sections import SymbolTableSection

    for section in elf.iter_sections():
        if not section["sh_size"]:
            continue
        kind = section["sh_type"]
        if kind == "SHT_RELR" or section.name.startswith((".nv.resolvedrel", ".nv.reloc")):
            return True
        if isinstance(kind, int):
            if not _vendor_metadata(elf, section, symbol):
                return True
            continue
        if not isinstance(section, RelocationSection):
            continue
        target_index = section["sh_info"]
        if target_index >= elf.num_sections() or target_index in (0, section_index):
            return True
        target = elf.get_section(target_index)
        if target.name in DEBUG_SECTIONS and not target["sh_flags"] & (SHF_ALLOC | SHF_EXECINSTR):
            continue
        if not 0 < section["sh_link"] < elf.num_sections():
            return True
        symbols = elf.get_section(section["sh_link"])
        if not isinstance(symbols, SymbolTableSection) or any(
                symbols.get_symbol(reloc["r_info_sym"])["st_shndx"] == section_index
                for reloc in section.iter_relocations()):
            return True
    return False


def entry_proof(elf, section_index, symbol, kernel):
    """Prove entry reachability for a kernel already matched to its native section."""
    from elftools.elf.sections import SymbolTableSection

    if (elf.elfclass != 64 or not elf.little_endian or elf["e_machine"] not in ("EM_CUDA", 190)
            or elf["e_type"] != "ET_EXEC"):
        return None
    exit_row = straight_exit(kernel["texts"])
    section_end = len(kernel["his"]) * 16
    if exit_row is None or kernel["addrs"] != list(range(0, section_end, 16)):
        return None
    executable_sections = [i for i, section in enumerate(elf.iter_sections())
                           if section["sh_flags"] & SHF_EXECINSTR]
    if executable_sections != [section_index] or _runtime_relocates(elf, section_index, symbol):
        return None
    exit_pc = kernel["addrs"][exit_row]
    symbols = []
    for table in elf.iter_sections():
        if not isinstance(table, SymbolTableSection):
            continue
        # pyelftools discards the CUDA entry flag when it decodes Elf64_Sym.st_other.
        raw = table.data()
        if table["sh_entsize"] != ELF64_SYM_SIZE or len(raw) % ELF64_SYM_SIZE:
            return None
        symbols.extend((s, bool(raw[ELF64_SYM_SIZE * i + ELF64_SYM_OTHER] & STO_CUDA_ENTRY))
                       for i, s in enumerate(table.iter_symbols()) if s["st_shndx"] == section_index)
    entries = [s for s, is_entry in symbols if is_entry]
    if len(entries) != 1:
        return None
    entry = entries[0]
    if (entry.name != symbol or entry["st_value"] != 0 or entry["st_size"] != section_end
            or entry["st_info"]["type"] != "STT_FUNC" or entry["st_info"]["bind"] != "STB_GLOBAL"):
        return None
    others = [s for s, _ in symbols if s is not entry and s["st_info"]["type"] != "STT_SECTION"]
    if any(s["st_info"]["bind"] != "STB_LOCAL" for s in others):
        return None
    ranges = sorted((s["st_value"], s["st_value"] + s["st_size"])
                    for s in others if s["st_info"]["type"] == "STT_FUNC")
    if (not ranges or any(not exit_pc < lo < hi <= section_end or lo % 16 or hi % 16
                          for lo, hi in ranges)
            or any(end > start for (_, end), (start, _) in zip(ranges, ranges[1:]))):
        return None
    return {"mechanism": "control_flow", "entry_exit_row": exit_row, "local_helpers": len(ranges)}


def proven_exit(arch, texts, his, addrs, words, cubin):
    """Return the last reachable row after binding words to the named original ELF entry."""
    if arch not in _VERIFY_ARCHES or len(texts) != len(his) or len(his) != len(words):
        return None
    if straight_exit(texts) is None:
        return None
    data, symbol = cubin
    if not symbol or cubin_sm(data) != int(arch[3:-1]):
        return None
    try:
        from elftools.common.exceptions import ELFError
        from elftools.elf.elffile import ELFFile
    except ImportError:
        return None

    try:
        elf = ELFFile(BytesIO(data))
        sections = [(i, sec) for i, sec in enumerate(elf.iter_sections())
                    if sec.name == f".text.{symbol}"]
        if len(sections) != 1:
            return None
        section_index, section = sections[0]
        if (section["sh_type"] != "SHT_PROGBITS"
                or not section["sh_flags"] & SHF_ALLOC or section["sh_size"] != len(words) * 16):
            return None
        raw = section.data()
        if len(raw) != len(words) * 16 or any(
                word != ((high << 64) | low)
                for word, (low, high) in zip(words, struct.iter_unpack("<QQ", raw))):
            return None
        proof = entry_proof(elf, section_index, symbol,
                             {"texts": texts, "his": his, "addrs": addrs})
    except (ELFError, OSError, ValueError, KeyError, IndexError, struct.error):
        return None
    return proof["entry_exit_row"] if proof else None


def unreachable(record, exit_row):
    return (record.family == VERIFY and record.unit == STALL
            and record.kind in ("raw", "war", "waw")
            and not isinstance(record.raw, contract_guard.ContractRecord)
            and record.producer is not None and record.consumer is not None
            and max(record.producer, record.consumer) > exit_row)
