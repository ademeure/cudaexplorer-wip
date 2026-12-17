"""Synthetic PTX for ptx_enumerator cubins, bound to their adjacent ptx_sass_map rows."""
from __future__ import annotations

import collections
import json
import os
import re
import stat

import map_io
from rsi_core.sass_text import squash_ws
from corpus_disasm import ARCH_TOKEN_RE


# Synthetic PTX fallback: `ptx_enumerator --keep-cubins` keeps cubins (without embedded PTX) next to
# its ptx_sass_map JSON, with functions named <sanitized-generator>_k<row>. Join only through that
# identity and only after the row's exact SASS sequence aligns uniquely by text and encoding.
_SYNTH_CUBIN_RE = re.compile(
    r'^(?P<prefix>[A-Za-z0-9_]+)\.(?P<batch>\d{5})\.'
    r'(?P<subfile>\d{2})\.cubin$')
_SYNTH_FUNCTION_RE = r'^{prefix}_k(?P<row>\d+)$'
_SYNTH_MAP_CACHE_SIZE = 2
_SYNTH_MAP_CACHE: collections.OrderedDict = collections.OrderedDict()
_PTX_STMT_SPLIT_RE = re.compile(r';+\s*')


def _sanitize_enumerator_family(family: str) -> str:
    return re.sub(r'[^A-Za-z0-9_]', '_', family) or 'probe'


def _synthetic_cubin_identity(cubin_path: str) -> dict[str, str] | None:
    match = _SYNTH_CUBIN_RE.fullmatch(os.path.basename(cubin_path))
    return match.groupdict() if match else None


def _map_filename_identity(name: str) -> tuple[str, str] | None:
    if not name.startswith('ptx_sass_map.'):
        return None
    stem = name
    if stem.endswith('.json.zst'):
        stem = stem[:-9]
    elif stem.endswith('.json'):
        stem = stem[:-5]
    else:
        return None
    family, separator, arch = stem[len('ptx_sass_map.'):].rpartition('.')
    if not separator or not family or not ARCH_TOKEN_RE.fullmatch(arch):
        return None
    return family, arch


def _load_synthetic_map(path: str) -> tuple[dict | None, str | None]:
    try:
        value = os.lstat(path)
        if not stat.S_ISREG(value.st_mode):
            return None, 'sidecar_unsafe_file_type'
        key = (path, value.st_dev, value.st_ino, value.st_size,
               value.st_mtime_ns, value.st_ctime_ns)
    except OSError:
        return None, 'sidecar_unreadable'
    cached = _SYNTH_MAP_CACHE.get(key)
    if cached is not None:
        _SYNTH_MAP_CACHE.move_to_end(key)
        return cached
    try:
        data = map_io.load_map(path)
        if not isinstance(data, dict) or not isinstance(data.get('rows'), list):
            raise ValueError('map must be an object with a rows array')
        result = (data, None)
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError):
        result = (None, 'sidecar_malformed')
    _SYNTH_MAP_CACHE[key] = result
    _SYNTH_MAP_CACHE.move_to_end(key)
    while len(_SYNTH_MAP_CACHE) > _SYNTH_MAP_CACHE_SIZE:
        _SYNTH_MAP_CACHE.popitem(last=False)
    return result


def _candidate_synthetic_maps(cubin_path: str, prefix: str,
                              arch: str) -> list[str]:
    directory = os.path.dirname(cubin_path)
    candidates = []
    pattern = os.path.join(directory, f'ptx_sass_map.*.{arch}.json')
    for path in map_io.map_paths(pattern):
        identity = _map_filename_identity(os.path.basename(path))
        if identity is None:
            continue
        family, file_arch = identity
        if file_arch == arch and _sanitize_enumerator_family(family) == prefix:
            candidates.append(path)
    return sorted(candidates)


def _resolve_synthetic_map(cubin_path: str, prefix: str, arch: str
                           ) -> tuple[dict | None, str | None, list[str]]:
    candidates = _candidate_synthetic_maps(cubin_path, prefix, arch)
    if not candidates:
        return None, 'sidecar_missing', []
    if len(candidates) != 1:
        return None, 'sidecar_collision', candidates
    path = candidates[0]
    data, error = _load_synthetic_map(path)
    if error:
        return None, error, candidates
    assert data is not None
    generator = data.get('generator')
    file_identity = _map_filename_identity(os.path.basename(path))
    file_family = file_identity[0] if file_identity else ''
    if data.get('arch') != arch:
        return None, 'sidecar_stale_arch', candidates
    if not isinstance(generator, str) or not generator:
        return None, 'sidecar_missing_generator', candidates
    if _sanitize_enumerator_family(generator) != prefix:
        return None, 'sidecar_stale_generator', candidates
    # The JSON filename and the entry prefix use different sanitizers; pin both so a copied map
    # cannot collide.
    if generator.replace('/', '_') != file_family:
        return None, 'sidecar_stale_filename', candidates
    return data, None, candidates


def _canonical_enumerator_ptx(text: object) -> tuple[str | None, int]:
    if not isinstance(text, str):
        return None, 0
    statements = [piece.strip() for piece in _PTX_STMT_SPLIT_RE.split(text)
                  if piece.strip()]
    if not statements:
        return None, 0

    def render(statement: str) -> str:
        return (statement if statement.endswith((':', '{', '}'))
                else statement + ';')

    return '\n'.join(render(statement) for statement in statements), len(statements)


def _normalized_sass(text: object) -> str | None:
    if not isinstance(text, str) or not text.strip():
        return None
    return squash_ws(text, commas=False)


_SYNTH_PREDICATE_RE = re.compile(r'^@!?U?P\w+\s+')
_SYNTH_ST_RZ_RE = re.compile(r'\bST\.E\b[^;]*,\s*RZ\s*$')


def _synthetic_mnemonic(asm: str) -> str:
    unpredicated = _SYNTH_PREDICATE_RE.sub('', asm).strip()
    return unpredicated.split(' ', 1)[0].split('.', 1)[0]


def _synthetic_param_boilerplate(asm: str) -> bool:
    return bool(_SYNTH_ST_RZ_RE.search(
        _SYNTH_PREDICATE_RE.sub('', asm).strip()))


def _sidecar_row_ptx_linemap(row: object,
                             actual_rows: list[tuple[int, str]],
                             actual_encodings: dict[int, str]
                             ) -> tuple[dict | None, str | None]:
    """Bind one map row by reproducing enumerator full_sequence exactly. Any accepted row
    contributes its PTX snippet; only lineinfo_exact rows with valid ptx_line values contribute a
    line map."""
    if not isinstance(row, dict):
        return None, 'row_malformed'
    if row.get('accepted') is not True:
        return None, 'row_not_accepted'
    ptx, ptx_lines = _canonical_enumerator_ptx(row.get('ptx'))
    if ptx is None:
        return None, 'row_missing_ptx'

    # Newer rows carry the uncapped ptx_sass_map: validate it, still reproduce full_sequence as the
    # binding gate, then prefer it over sass_seq for attribution.
    has_uncapped_map = 'ptx_sass_map' in row
    uncapped_linemap: dict[int, int] = {}
    if has_uncapped_map:
        if row.get('lineinfo_exact') is not True:
            return None, 'exact_map_without_exact_lineinfo'
        exact_map = row.get('ptx_sass_map')
        if not isinstance(exact_map, list):
            return None, 'exact_map_malformed'
        previous_index = -1
        for entry in exact_map:
            if not isinstance(entry, dict):
                return None, 'exact_map_malformed'
            sass_index = entry.get('sass_index')
            encoding = entry.get('bytes_hex')
            ptx_line = entry.get('ptx_line')
            if (isinstance(sass_index, bool)
                    or not isinstance(sass_index, int)
                    or sass_index <= previous_index
                    or not 0 <= sass_index < len(actual_rows)
                    or not isinstance(encoding, str)
                    or re.fullmatch(r'[0-9a-fA-F]{32}', encoding) is None
                    or isinstance(ptx_line, bool)
                    or not isinstance(ptx_line, int)
                    or not 1 <= ptx_line <= ptx_lines):
                return None, 'exact_map_malformed'
            addr, asm = actual_rows[sass_index]
            actual_encoding = actual_encodings.get(addr)
            if (_normalized_sass(asm) is None or addr < 0 or addr % 16
                    or actual_encoding is None):
                return None, 'exact_map_actual_instruction_missing'
            if actual_encoding.lower() != encoding.lower():
                return None, 'exact_map_bytes_mismatch'
            uncapped_linemap[addr] = ptx_line
            previous_index = sass_index

    sequence = row.get('sass_seq', [])
    if sequence is None:
        sequence = []
    if not isinstance(sequence, list):
        return None, 'row_malformed_sass_seq'

    expected: list[tuple[str, str, int | None]] = []
    invalid_ptx_line = False
    for entry in sequence:
        if not isinstance(entry, dict):
            return None, 'row_malformed_sass_seq'
        asm = _normalized_sass(entry.get('asm'))
        encoding = entry.get('bytes_hex')
        if (asm is None or not isinstance(encoding, str)
                or re.fullmatch(r'[0-9a-fA-F]{32}', encoding) is None):
            return None, 'row_malformed_sass_seq'
        ptx_line = entry.get('ptx_line')
        if ptx_line is not None:
            if (isinstance(ptx_line, bool) or not isinstance(ptx_line, int)
                    or not 1 <= ptx_line <= ptx_lines):
                invalid_ptx_line = True
                ptx_line = None
        expected.append((asm, encoding.lower(), ptx_line))

    representative = _normalized_sass(row.get('sass_full'))
    representative_bytes = row.get('sass_bytes_hex')
    if (representative is not None and isinstance(representative_bytes, str)
            and expected):
        if not any(asm == representative and encoding == representative_bytes.lower()
                   for asm, encoding, _line in expected):
            return None, 'row_representative_not_in_sequence'

    actual = []
    for addr, asm_text in actual_rows:
        asm = _normalized_sass(asm_text)
        encoding = actual_encodings.get(addr)
        if (asm is None or encoding is None or addr < 0 or addr % 16
                or re.fullmatch(r'[0-9a-f]{32}', encoding) is None):
            return None, 'actual_encoding_missing'
        actual.append((addr, asm, encoding))

    # keep_asm came from cuobjdump, which renders PC-relative branches differently from nvdisasm
    # (`BRA 0x50` vs `BRA `(.L_x_0)`), so match that representative by encoding and mnemonic.
    representative_encoding = (
        representative_bytes.lower()
        if isinstance(representative_bytes, str)
        and re.fullmatch(r'[0-9a-fA-F]{32}', representative_bytes)
        else None
    )

    def is_representative(value: tuple[int, str, str]) -> bool:
        _addr, asm, encoding = value
        if representative is None:
            return False
        if asm == representative:
            return True
        return bool(
            representative_encoding is not None
            and encoding == representative_encoding
            and _synthetic_mnemonic(asm)
            == _synthetic_mnemonic(representative)
        )

    # A probe's ptx_meta.sass_keep names the constant loads its sequence keeps, as ptx95's
    # locality-table loads (`LDC.U8 R3, c[0x0][R3+0x40]`) and c[0x3] bank reads.
    meta = row.get('ptx_meta')
    keep_re = meta.get('sass_keep') if isinstance(meta, dict) else None
    keep = None
    if keep_re:
        try:
            keep = re.compile(keep_re)
        except (TypeError, ValueError, OverflowError, RecursionError, re.error):
            # a pattern re cannot compile, however it fails ('(', 'a{4294967296}', deep nesting)
            return None, 'row_malformed_sass_keep'

    # Exact copy of ptx_enumerator.full_sequence's selection, which the corpus generator keeps behind no surface
    # this unit may import (root rule 1); addresses stay attached for the line map. One difference:
    # the enumerator matches sass_keep against cuobjdump's raw text and this copy against nvdisasm's
    # text with whitespace squashed and no trailing ';'. ptx95's pattern gives the same result on both
    # (every ptx95 cubin of the 13.5 compact corpus); a pattern anchored on spacing or ';' would not.
    kept = []
    for value in actual:
        _addr, asm, _encoding = value
        mnemonic = _synthetic_mnemonic(asm)
        if (not is_representative(value)
                and not (keep is not None and keep.search(asm))
                and (mnemonic in ('LDC', 'LDCU')
                     or _synthetic_param_boilerplate(asm))):
            continue
        kept.append(value)
    while (kept and _synthetic_mnemonic(kept[-1][1]) in ('EXIT', 'BRA', 'NOP')
           and not is_representative(kept[-1])):
        kept.pop()
    projected = kept[:32]
    if (representative and len(kept) > 32
            and not any(is_representative(value) for value in projected)):
        hit = next((value for value in kept[32:]
                    if is_representative(value)), None)
        if hit is not None:
            projected = kept[:31] + [hit]
    truncated = len(kept) - len(projected)
    expected_truncated = row.get('sass_seq_truncated', 0)
    if (isinstance(expected_truncated, bool)
            or not isinstance(expected_truncated, int)
            or expected_truncated < 0):
        return None, 'row_invalid_truncation'
    if truncated != expected_truncated:
        return None, 'sass_truncation_mismatch'
    if len(projected) != len(expected):
        return None, 'sass_sequence_length_mismatch'
    sass_text_variants = 0
    for (_addr, actual_asm, actual_encoding), (asm, encoding, _line) in zip(
            projected, expected):
        if actual_asm != asm:
            # cuobjdump prints absolute targets where nvdisasm prints labels; bytes and position
            # decide, the mnemonic must still agree.
            if _synthetic_mnemonic(actual_asm) != _synthetic_mnemonic(asm):
                return None, 'sass_mnemonic_mismatch'
            sass_text_variants += 1
        if actual_encoding != encoding:
            return None, 'sass_bytes_mismatch'

    linemap = {
        actual_value[0]: ptx_line
        for actual_value, (_asm, _encoding, ptx_line)
        in zip(projected, expected)
        if ptx_line is not None
    }
    linemap_rejection = None
    linemap_source = 'legacy_sass_seq_reconstruction'
    if has_uncapped_map:
        linemap = uncapped_linemap
        linemap_source = 'uncapped_ptx_sass_map'
        if not linemap:
            linemap_rejection = 'exact_map_has_no_mapped_sass'
    elif row.get('lineinfo_exact') is not True:
        linemap = {}
        linemap_rejection = 'row_lineinfo_not_exact'
    elif invalid_ptx_line:
        linemap = {}
        linemap_rejection = 'row_invalid_ptx_line'
    elif not linemap:
        linemap_rejection = 'row_has_no_mapped_sass'
    return {
        'ptx': ptx,
        'linemap': linemap or None,
        'linemap_rejection': linemap_rejection,
        'linemap_source': linemap_source,
        'sass_text_variants': sass_text_variants,
    }, None


def _synthetic_ptx_for_cubin(cubin_path: str, arch: str,
                             sass_by_fn: dict[str, list[tuple[int, str]]],
                             encodings_by_fn: dict[str, dict[int, str]],
                             embedded_ptx: bool,
                             ) -> tuple[dict[str, dict], dict | None]:
    identity = _synthetic_cubin_identity(cubin_path)
    if identity is None:
        return {}, None
    prefix = identity['prefix']
    diagnostics = {
        'candidate_cubins': 1,
        'candidate_kernels': len(sass_by_fn),
        'attached_ptx_kernels': 0,
        'attached_linemap_kernels': 0,
        'embedded_precedence_kernels': 0,
        'sidecar_overrode_embedded_kernels': 0,
        'rejected_kernels': 0,
        'rejections': collections.Counter(),
        'linemap_rejections': collections.Counter(),
        'linemap_sources': collections.Counter(),
        'sass_text_variants': 0,
        'sidecars': [],
    }
    data, error, candidates = _resolve_synthetic_map(cubin_path, prefix, arch)
    diagnostics['sidecars'] = candidates
    if error:
        diagnostics['rejections'][error] += len(sass_by_fn)
        diagnostics['rejected_kernels'] = len(sass_by_fn)
        diagnostics['embedded_precedence_kernels'] = (
            len(sass_by_fn) if embedded_ptx else 0)
        diagnostics['rejections'] = dict(diagnostics['rejections'])
        diagnostics['linemap_rejections'] = {}
        diagnostics['linemap_sources'] = {}
        return {}, diagnostics
    assert data is not None
    rows = data['rows']
    fn_pattern = re.compile(_SYNTH_FUNCTION_RE.format(prefix=re.escape(prefix)))
    attached: dict[str, dict] = {}
    for function, actual_rows in sass_by_fn.items():
        match = fn_pattern.fullmatch(function)
        if match is None:
            diagnostics['rejections']['function_name_mismatch'] += 1
            continue
        row_index = int(match.group('row'))
        if row_index >= len(rows):
            diagnostics['rejections']['row_index_out_of_range'] += 1
            continue
        value, row_error = _sidecar_row_ptx_linemap(
            rows[row_index], actual_rows, encodings_by_fn.get(function, {}))
        if row_error:
            diagnostics['rejections'][row_error] += 1
            continue
        assert value is not None
        attached[function] = value
        diagnostics['sass_text_variants'] += int(
            value.get('sass_text_variants') or 0)
    diagnostics['attached_ptx_kernels'] = len(attached)
    diagnostics['attached_linemap_kernels'] = sum(
        1 for value in attached.values() if value.get('linemap'))
    diagnostics['sidecar_overrode_embedded_kernels'] = (
        len(attached) if embedded_ptx else 0)
    diagnostics['embedded_precedence_kernels'] = (
        len(sass_by_fn) - len(attached) if embedded_ptx else 0)
    for value in attached.values():
        if value.get('linemap_source'):
            diagnostics['linemap_sources'][value['linemap_source']] += 1
        if value.get('linemap_rejection'):
            diagnostics['linemap_rejections'][
                value['linemap_rejection']] += 1
    diagnostics['rejected_kernels'] = sum(diagnostics['rejections'].values())
    diagnostics['rejections'] = dict(diagnostics['rejections'])
    diagnostics['linemap_rejections'] = dict(
        diagnostics['linemap_rejections'])
    diagnostics['linemap_sources'] = dict(diagnostics['linemap_sources'])
    return attached, diagnostics
