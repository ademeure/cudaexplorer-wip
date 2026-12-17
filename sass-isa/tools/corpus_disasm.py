"""nvdisasm extraction for the corpus index: per-kernel SASS, source frames, PTX line maps and
elided data islands."""
from __future__ import annotations

import collections
import os
import re
import shutil
import struct
import subprocess
import sys

_PYLIBS = os.environ.get("CORPUS_PYLIBS")
if _PYLIBS and _PYLIBS not in sys.path:
    sys.path.insert(0, _PYLIBS)
try:
    from elftools.elf.elffile import ELFFile  # type: ignore
    HAVE_ELFTOOLS = True
except Exception:  # pragma: no cover - environment dependent
    HAVE_ELFTOOLS = False
from rsi_core import cudaparsers_native as _cp_native  # noqa: E402
from rsi_core import nvdisasm as nvd  # noqa: E402

ARCH_TOKEN_RE = re.compile(r'sm_[1-9]\d*[a-z]?\Z')


_TEXT_SECTION_RE = re.compile(r'^\s*\.section\s+(\.text\.[A-Za-z0-9_$]+)')
_TARGET_RE = re.compile(r'^\s*\.target\s+(\S+)')
_SASS_RE = re.compile(
    r'/\*([0-9a-fA-F]+)\*/\s+(.+?);'
    r'(?:\s*/\*\s*0x[0-9a-fA-F]+\s*\*/)?\s*$')
_BARE_HEX_RE = re.compile(r'^\s*/\*\s*0x([0-9a-fA-F]+)\s*\*/\s*$')
_NVDISASM_ARCH_RE = re.compile(r"'(SM\d+a?)'", re.IGNORECASE)
_SASS_WITH_HEX_RE = re.compile(
    r'/\*([0-9a-fA-F]+)\*/\s+(.+?);\s*'
    r'/\*\s*0x([0-9a-fA-F]+)\s*\*/\s*$')


def _nvdisasm(cubin_path: str, nvdisasm: str, timeout: int = 40,
               src: bool = False) -> str | None:
    # -hex is required: nvdisasm can print an opcode it has no name for blank with its encoding words, and without
    # them it is indistinguishable from an elided data island. cache=False: an index build reads
    # each cubin once and -c -hex output runs to hundreds of MB.
    flags = ('-gi', '-c', '-hex') if src else ('-c', '-hex')
    try:
        # One MiB/s of cubin keeps giant library cubins within budget on a busy host.
        timeout = max(
            timeout, min(300, os.path.getsize(cubin_path) / (1 << 20)))
    except OSError:
        return None
    def run():
        return nvd.disasm(cubin_path, *flags, cache=False, timeout=timeout, exe=nvdisasm,
                          soft=True)
    res = run()
    if res.error == 'admission-timeout':
        # No slot freed up: nvdisasm never ran, so this is no verdict. Retry once, then refuse the
        # build.
        res = run()
        if res.error == 'admission-timeout':
            raise RuntimeError(
                f'nvdisasm slot admission timed out twice ({timeout:.0f} s) '
                f'for {cubin_path}: the host is saturated and the cubin was '
                f'never disassembled; lower -j or raise --nvdisasm-timeout')
    if res.error is None:
        return res.text
    if res.error == 'timeout' or res.error.startswith('spawn:'):
        return None
    # `-gi` can fail without line-info, and "error-lines" (nvdisasm error text with exit 0) must not
    # be stored as clean: retry plain `-c`, then skip the cubin.
    if src:
        return _nvdisasm(cubin_path, nvdisasm, timeout=timeout, src=False)
    return None


def inspect_nvdisasm(requested: str,
                     arches: frozenset[str]) -> dict[str, object]:
    found = shutil.which(os.path.expanduser(requested))
    if found is None:
        raise ValueError(f'nvdisasm executable not found: {requested!r}')
    path = os.path.realpath(found)
    if not os.path.isfile(path) or not os.access(path, os.X_OK):
        raise ValueError(f'nvdisasm is not an executable file: {path!r}')

    def query(option: str) -> str:
        try:
            proc = subprocess.run(
                [path, option], capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ValueError(f'nvdisasm {option} failed: {exc}') from exc
        output = (proc.stdout + '\n' + proc.stderr).strip()
        if proc.returncode != 0:
            detail = ' '.join(output.split())[:300]
            raise ValueError(
                f'nvdisasm {option} exited {proc.returncode}: {detail}')
        return output

    try:
        ident = nvd.identity(path)
    except nvd.Unavailable as exc:
        raise ValueError(f'nvdisasm --version failed: {exc}') from exc
    version = ' '.join(ident.banner.split())
    supported = {
        match.group(1).lower()
        for match in _NVDISASM_ARCH_RE.finditer(query('--help'))
    }
    required = {arch.replace('sm_', 'sm', 1).lower() for arch in arches}
    missing = sorted(required - supported)
    if missing:
        raise ValueError(
            f'nvdisasm {version!r} does not support: {", ".join(missing)}')

    return {
        'path': path,
        'sha256': ident.sha256,
        'version': version,
        'supported_arches': sorted(supported),
    }


# nvdisasm emits the whole inline chain as consecutive marker lines, deepest first; the line without
# `inlined at` is the top frame.
_SRC_MARKER_RE = re.compile(
    r'//## File "([^"]+)", line (\d+)'
    r'(?:\s+inlined at "([^"]+)", line (\d+))?')

# Kept frames per address: the deepest, the deepest in a translation unit (user code under library
# headers), and the top. Middle header frames (depth ~9 in CCCL) would grow the srcmap ~3x.
_TU_EXT_RE = re.compile(r'\.(?:cu|c|cc|cpp|cxx)$', re.IGNORECASE)


def _chain_to_frames(chain: list) -> list:
    """Deepest-first chain -> flat [f0, l0, f1, l1, ...] of the kept frames."""
    keep = [chain[0]]
    tu = next((fr for fr in chain if _TU_EXT_RE.search(fr[0])), None)
    if tu is not None and tu not in keep:
        keep.append(tu)
    if chain[-1] not in keep:
        keep.append(chain[-1])
    return [x for fr in keep for x in fr]


def disasm_sass_and_src_by_func(stdout: str):
    """Parse `nvdisasm -gi -c` output into (arch, {fn: [(addr, sass)]}, {fn: {addr: frames}})."""
    lines = stdout.splitlines()
    arch = ''
    for ln in lines[:40]:
        m = _TARGET_RE.match(ln)
        if m:
            arch = m.group(1)
            break
    section_ixs = [(i, m.group(1))
                   for i, ln in enumerate(lines)
                   for m in [_TEXT_SECTION_RE.match(ln)] if m]
    if not section_ixs:
        return arch, {}, {}
    section_ixs.append((len(lines), None))
    sass_out: dict[str, list[tuple[int, str]]] = {}
    src_out: dict[str, dict[int, list]] = {}
    for (start, name), (end, _) in zip(section_ixs[:-1], section_ixs[1:]):
        rows: list[tuple[int, str]] = []
        smap: dict[int, list] = {}
        seen: set[int] = set()
        chain: list = []
        cur_src = None
        section_lines = lines[start:end]
        skip_hex_line = -1
        for line_index, raw in enumerate(section_lines):
            if line_index == skip_hex_line:
                continue
            sm = _SRC_MARKER_RE.search(raw)
            if sm:
                # Each marker line's File frame is the previous line's `inlined at`, so this walks
                # outward.
                chain.append((sm.group(1), int(sm.group(2))))
                if sm.group(3) is None:
                    cur_src = _chain_to_frames(chain)
                    chain = []
                continue
            if chain:
                # Block cut short: keep what we have.
                cur_src = _chain_to_frames(chain)
                chain = []
            m = _SASS_RE.search(raw.rstrip())
            if not m:
                lo_match = _BARE_HEX_RE.fullmatch(raw)
                hi_match = (_BARE_HEX_RE.fullmatch(section_lines[line_index + 1])
                            if line_index + 1 < len(section_lines) else None)
                if lo_match and hi_match:
                    lo = lo_match.group(1).zfill(16)
                    hi = hi_match.group(1).zfill(16)
                    if len(lo) == 16 and len(hi) == 16:
                        addr = rows[-1][0] + 0x10 if rows else 0
                        if addr not in seen:
                            seen.add(addr)
                            rows.append((
                                addr,
                                f'__UNKNOWN_INSTRUCTION 0x{hi}{lo}',
                            ))
                            if cur_src is not None:
                                smap[addr] = list(cur_src)
                        skip_hex_line = line_index + 1
                continue
            sass = m.group(2).strip()
            if sass.startswith('.'):
                continue
            addr = int(m.group(1), 16)
            if addr in seen:
                continue
            seen.add(addr)
            rows.append((addr, sass))
            # A normal -hex instruction's next line is its high word, not an unnamed instruction.
            if (line_index + 1 < len(section_lines)
                    and _BARE_HEX_RE.fullmatch(section_lines[line_index + 1])):
                skip_hex_line = line_index + 1
            if cur_src is not None:
                smap[addr] = list(cur_src)
        if not rows:
            continue
        fn = name[len('.text.'):] if name.startswith('.text.') else name
        sass_out[fn] = rows
        if smap:
            src_out[fn] = smap
    return arch, sass_out, src_out


def disasm_sass_by_func(stdout: str) -> tuple[str, dict[str, list[tuple[int, str]]]]:
    """Parse nvdisasm -c -hex output into (arch, {funcname: [(addr, sass), ...]})."""
    arch, sass_out, _src = disasm_sass_and_src_by_func(stdout)
    return arch, sass_out


def disasm_encodings_by_func(stdout: str) -> dict[str, dict[int, str]]:
    """Parse -hex output into {function: {address: lo_hex+hi_hex}}, the order enumerator sidecars
    record.

    Kept apart from the SASS parser so its return contract never changes; unnamed instructions
    occupy the next 16-byte address as in disasm_sass_and_src_by_func.
    """
    lines = stdout.splitlines()
    section_ixs = [(i, m.group(1))
                   for i, line in enumerate(lines)
                   for m in [_TEXT_SECTION_RE.match(line)] if m]
    if not section_ixs:
        return {}
    section_ixs.append((len(lines), None))
    out: dict[str, dict[int, str]] = {}
    for (start, name), (end, _next) in zip(section_ixs[:-1], section_ixs[1:]):
        encodings: dict[int, str] = {}
        last_addr: int | None = None
        section_lines = lines[start:end]
        skip_hex_line = -1
        for line_index, raw in enumerate(section_lines):
            if line_index == skip_hex_line:
                continue
            matched = _SASS_WITH_HEX_RE.search(raw.rstrip())
            if matched:
                high = (_BARE_HEX_RE.fullmatch(section_lines[line_index + 1])
                        if line_index + 1 < len(section_lines) else None)
                if high is None:
                    continue
                lo_hex = matched.group(3).zfill(16).lower()
                hi_hex = high.group(1).zfill(16).lower()
                if len(lo_hex) != 16 or len(hi_hex) != 16:
                    continue
                addr = int(matched.group(1), 16)
                encodings.setdefault(addr, lo_hex + hi_hex)
                last_addr = addr
                skip_hex_line = line_index + 1
                continue
            low = _BARE_HEX_RE.fullmatch(raw)
            high = (_BARE_HEX_RE.fullmatch(section_lines[line_index + 1])
                    if line_index + 1 < len(section_lines) else None)
            if low is None or high is None:
                continue
            lo_hex = low.group(1).zfill(16).lower()
            hi_hex = high.group(1).zfill(16).lower()
            if len(lo_hex) != 16 or len(hi_hex) != 16:
                continue
            addr = (last_addr + 16) if last_addr is not None else 0
            encodings.setdefault(addr, lo_hex + hi_hex)
            last_addr = addr
            skip_hex_line = line_index + 1
        if encodings:
            fn = name[len('.text.'):] if name.startswith('.text.') else name
            out[fn] = encodings
    return out


def elf_encodings_by_func(cubin_path: str,
                          sass_by_fn: dict[str, list[tuple[int, str]]]
                          ) -> dict[str, dict[int, str]]:
    """Exact 128-bit words from .text.<function> as low_display_hex + high_display_hex (each 8-byte
    half reversed). Missing or misaligned sections yield no entry."""
    if not HAVE_ELFTOOLS:
        return {}
    out: dict[str, dict[int, str]] = {}
    try:
        with open(cubin_path, 'rb') as stream:
            elf = ELFFile(stream)
            for function, rows in sass_by_fn.items():
                section = elf.get_section_by_name('.text.' + function)
                if section is None:
                    continue
                data = section.data()
                encodings = {}
                for addr, _sass in rows:
                    if addr < 0 or addr % 16 or addr + 16 > len(data):
                        continue
                    word = data[addr:addr + 16]
                    encodings[addr] = (
                        word[:8][::-1].hex() + word[8:][::-1].hex())
                if encodings:
                    out[function] = encodings
    except Exception:
        return {}
    return out


def _decode_uleb(b, i):
    v = 0; s = 0
    while True:
        byte = b[i]; i += 1
        v |= (byte & 0x7f) << s
        if (byte & 0x80) == 0:
            return v, i
        s += 7


def _decode_sleb(b, i):
    v = 0; s = 0
    while True:
        byte = b[i]; i += 1
        v |= (byte & 0x7f) << s
        s += 7
        if (byte & 0x80) == 0:
            if byte & 0x40:
                v |= -(1 << s)
            return v, i


def _parse_line_program(data, rela_by_offset):
    """[(addr, line, func)] of .nv_debug_line_sass, natively or not as CUDAPARSERS_NATIVE says. Its
    caller reads any exception as "no line map", except the bridge's own errors."""
    return _cp_native.choose('corpus_disasm._parse_line_program',
                             lambda: _cp_native.line_rows(data, rela_by_offset),
                             lambda: _parse_line_program_py(data, rela_by_offset))


def _parse_line_program_py(data, rela_by_offset):
    header_length = struct.unpack_from('<I', data, 6)[0]
    min_instr_len = data[10]
    line_base = struct.unpack_from('<b', data, 12)[0]
    line_range = data[13]
    opcode_base = data[14]
    std_op_lens = list(data[15:15 + opcode_base - 1])
    prog_start = 10 + header_length
    addr = 0; line = 1; current_func = None
    rows = []
    p = prog_start
    while p < len(data):
        op = data[p]; p += 1
        if op == 0:
            ext_len, p = _decode_uleb(data, p)
            ext_op = data[p]; p += 1
            if ext_op == 1:
                addr = 0; line = 1; current_func = None
            elif ext_op == 2:
                addr = struct.unpack_from('<Q', data, p)[0]
                if rela_by_offset is not None:
                    sym = rela_by_offset.get(p)
                    if sym is not None:
                        current_func = sym
                p += 8
            else:
                p += ext_len - 1
        elif op < opcode_base:
            if op == 1:
                rows.append((addr, line, current_func))
            elif op == 2:
                v, p = _decode_uleb(data, p); addr += v * min_instr_len
            elif op == 3:
                v, p = _decode_sleb(data, p); line += v
            elif op == 4:
                v, p = _decode_uleb(data, p)
            elif op == 5:
                v, p = _decode_uleb(data, p)
            elif op in (6, 7):
                pass
            elif op == 8:
                addr += ((255 - opcode_base) // line_range) * min_instr_len
            elif op == 9:
                v = struct.unpack_from('<H', data, p)[0]; p += 2; addr += v
            else:
                n = std_op_lens[op - 1]
                for _ in range(n):
                    _, p = _decode_uleb(data, p)
        else:
            adj = op - opcode_base
            addr += (adj // line_range) * min_instr_len
            line += line_base + (adj % line_range)
            rows.append((addr, line, current_func))
    return rows


def _read_line_rela(elf):
    rela = elf.get_section_by_name('.rela.nv_debug_line_sass')
    if rela is None:
        return {}
    symtab = elf.get_section(rela.header.sh_link)
    out = {}
    for entry in rela.iter_relocations():
        sym = symtab.get_symbol(entry['r_info_sym'])
        out[int(entry['r_offset'])] = sym.name
    return out


def _read_line_inputs(cubin_path):
    """(line_data, ptx_data, rela) of a cubin, (None, ptx_data, None) when it has no line program,
    or None when it has no PTX, natively or not as CUDAPARSERS_NATIVE says."""
    return _cp_native.choose('corpus_disasm._read_line_inputs',
                             lambda: _cp_native.cubin_line_inputs(cubin_path, ptx_alone=True),
                             lambda: _read_line_inputs_py(cubin_path))


def _read_line_inputs_py(cubin_path):
    with open(cubin_path, 'rb') as fh:
        elf = ELFFile(fh)
        line_sec = elf.get_section_by_name('.nv_debug_line_sass')
        ptx_sec = elf.get_section_by_name('.nv_debug_ptx_txt')
        if ptx_sec is None:
            return None
        ptx_data = ptx_sec.data()
        if line_sec is None:
            return None, ptx_data, None
        return line_sec.data(), ptx_data, _read_line_rela(elf)


def extract_ptx_and_linemap(cubin_path):
    """(ptx_text | None, {func: {sass_addr: ptx_line}} | None); PTX line numbers are 1-based like
    DWARF."""
    if not HAVE_ELFTOOLS:
        return None, None
    try:
        got = _read_line_inputs(cubin_path)
    except _cp_native.NativeError:
        raise           # a missing library or a parity failure is no unreadable cubin
    except Exception:
        return None, None
    if got is None:
        return None, None
    line_data, ptx_data, rela = got
    if line_data is None:
        # PTX present but no line program: still surface the PTX text.
        return ptx_data.replace(b'\x00', b'\n').decode('utf-8', 'replace'), None
    ptx_lines = ptx_data.split(b'\x00')
    ptx_text = '\n'.join(l.decode('utf-8', 'replace') for l in ptx_lines)
    try:
        rows = _parse_line_program(line_data, rela)
    except _cp_native.NativeError:
        raise           # a missing library or a parity failure is no missing line map
    except Exception:
        return ptx_text, None
    by_func: dict[str, dict[int, int]] = collections.defaultdict(dict)
    fallback = None
    for addr, line, func in rows:
        key = func if func is not None else fallback
        by_func[key if key is not None else '__nofunc__'][addr] = line
    return ptx_text, dict(by_func)


# Source text per kernel: referenced lines plus context, read once per file; even a giant header
# contributes only the lines its SASS touched.
_SRC_FILE_CACHE: dict[str, list[str] | None] = {}
SRC_CTX = 10


def _read_src_lines(path: str) -> list[str] | None:
    cached = _SRC_FILE_CACHE.get(path, 0)
    if cached != 0:
        return cached
    try:
        with open(path, 'r', errors='replace') as fh:
            data = fh.read().split('\n')
    except OSError:
        data = None
    if len(_SRC_FILE_CACHE) < 4096:
        _SRC_FILE_CACHE[path] = data
    return data


def remap_src_path(path: str, root_map=()) -> str:
    """The path to read for a source file the line info names: with the first (OLD, NEW) of root_map
    whose OLD is the path or a folder above it, OLD replaced by NEW, else the path as named. The builder
    sorts root_map longest OLD first (build_corpus_index.parse_src_root_map), so a deeper OLD wins.
    The name is compared in the same normal form as OLD (no //, /./ or x/..), so a name that climbs
    out of OLD with .. is read as named, never from beside NEW."""
    if not root_map:
        return path
    normal = os.path.normpath(path)
    for old, new in root_map:
        if normal == old or normal.startswith(old + '/'):
            return new + normal[len(old):]
    return path


def collect_src_text(srcmap: dict[int, list], root_map=()) -> dict[str, dict]:
    """srcmap -> {file: {line_str: text}} for every kept frame's line +/- SRC_CTX; unreadable files
    are skipped. Each file is read through remap_src_path (--src-root-map, for sources fetched again
    in another folder) and keyed by the path the line info names, so a remapped index names the same
    files as one built where the sources were."""
    want: dict[str, set] = collections.defaultdict(set)
    for _addr, v in srcmap.items():
        for i in range(0, len(v), 2):
            want[v[i]].add(v[i + 1])
    out: dict[str, dict] = {}
    for f, lns in want.items():
        lines = _read_src_lines(remap_src_path(f, root_map))
        if not lines:
            continue
        n = len(lines)
        keep: set = set()
        for ln in lns:
            for k in range(ln - SRC_CTX, ln + SRC_CTX + 1):
                if 1 <= k <= n:
                    keep.add(k)
        out[f] = {str(k): lines[k - 1] for k in sorted(keep)}
    return out


def _fill_rows_from_data(rows, data):
    """Restore address contiguity where nvdisasm elides in-text data islands.

    Turing-era kernels embed indirect-branch tables in .text, which search.v3 (address = row*16)
    cannot express as gaps. Each missing slot becomes an inert row carrying the section bytes in a
    comment. Slots past `data` stay unfilled so the packer still rejects an inconsistent kernel.
    """
    filled = []
    expected = 0
    for addr, sass in rows:
        while expected < addr and expected + 16 <= len(data):
            word = data[expected:expected + 16].hex()
            filled.append(
                (expected, f"NOP ; /* nvdisasm-elided data word 0x{word} */")
            )
            expected += 16
        filled.append((addr, sass))
        expected = addr + 16
    return filled


# Branch tables are hundreds of bytes; a section dominated by non-code would only flood the index.
_ISLAND_FILL_CAP = 64 * 1024


def _apply_island_policy(sass_by_fn, section_data, cap=_ISLAND_FILL_CAP):
    """Fill small islands; exclude kernels whose gaps exceed `cap`, returning [(function,
    gap_bytes)]."""
    dropped = []
    for fn, data in section_data.items():
        rows = sass_by_fn[fn]
        gap = rows[0][0] + sum(
            b[0] - a[0] - 16 for a, b in zip(rows, rows[1:]) if b[0] - a[0] > 16
        )
        if gap > cap:
            del sass_by_fn[fn]
            dropped.append((fn, gap))
            continue
        sass_by_fn[fn] = _fill_rows_from_data(rows, data)
    return sass_by_fn, dropped


def _fill_elided_islands(cubin_path, sass_by_fn):
    gapped = [
        fn for fn, rows in sass_by_fn.items()
        if rows and (rows[0][0] != 0
                     or any(b[0] - a[0] != 16 for a, b in zip(rows, rows[1:])))
    ]
    if not gapped or not HAVE_ELFTOOLS:
        return sass_by_fn
    section_data = {}
    with open(cubin_path, 'rb') as fh:
        elf = ELFFile(fh)
        for fn in gapped:
            section = elf.get_section_by_name('.text.' + fn)
            if section is not None:
                section_data[fn] = section.data()
    sass_by_fn, dropped = _apply_island_policy(sass_by_fn, section_data)
    for fn, gap in dropped:
        print(f'[island-skip] {os.path.basename(cubin_path)}:{fn}: '
              f'{gap} elided bytes exceed fill cap {_ISLAND_FILL_CAP}',
              flush=True)
    return sass_by_fn
