#!/usr/bin/env python3
"""Build a corpus-wide SASS (+PTX where present) search index for the viewer.

Walks every cubin under a corpus root, disassembles it with `nvdisasm -c`, splits it per kernel
(`.text.<mangled>` sections) and writes index.tsv (<kid>\t<sass> per instruction, what ripgrep
scans), kernels.jsonl (one record per kernel with blob offsets), sass/ ptx/ linemap/ shards, with
--src the src/ and srcmap/ shards, meta.json, and with --pack the search.v3 and aux.v1 cores.

`--dedup kernel` (default) skips byte-identical cubins per arch, then keeps one exact SASS-text
sequence per arch; `cubin` applies only the cubin filter; `none` keeps every occurrence. PTX needs
pyelftools or a byte-verified ptx_enumerator sidecar; without either the PTX columns are absent.
Extraction parks while MemAvailable is below --mem-floor-gb.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import re
import stat
import struct
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cubin_storage as CS  # noqa: E402
from rsi_core import nvdisasm as nvd  # noqa: E402
from rsi_core.corpus_licences import catalog_files, load_source_licences  # noqa: E402
from corpus_disasm import (  # noqa: E402,F401  (re-exported for build_full_verify_stream and tests)
    _ISLAND_FILL_CAP, _SASS_RE, _TARGET_RE, HAVE_ELFTOOLS,
    _apply_island_policy, _fill_elided_islands, _fill_rows_from_data, _nvdisasm,
    collect_src_text, disasm_encodings_by_func, disasm_sass_and_src_by_func, disasm_sass_by_func,
    elf_encodings_by_func, extract_ptx_and_linemap, inspect_nvdisasm, remap_src_path)
from corpus_disasm import ARCH_TOKEN_RE as _ARCH_TOKEN_RE  # noqa: E402
from corpus_spool import ShardedJsonObjects, ordered_spooled_map, wait_for_memory  # noqa: E402,F401
from corpus_synth_ptx import (  # noqa: E402,F401
    _sidecar_row_ptx_linemap, _synthetic_cubin_identity, _synthetic_ptx_for_cubin)
from rowcache_io import mem_available_gb  # noqa: E402



# One cubin -> picklable per-kernel payload; the parent writes files so output order is
# deterministic.
def _worker_raw(cubin_path, relpath, path_arch, want_ptx, want_src, nvdisasm,
                nvdisasm_timeout=40, keep_functions=None, src_root_map=(), *,
                sidecar_cubin_path=None):
    # With --select the worker drops unselected kernels before source collection and pickling, so a
    # giant library cubin never travels whole; the parent re-applies the same test.
    stdout = _nvdisasm(
        cubin_path, nvdisasm, timeout=nvdisasm_timeout, src=want_src)
    if stdout is None:
        return relpath, None
    if want_src:
        arch, sass_by_fn, src_by_fn = disasm_sass_and_src_by_func(stdout)
    else:
        arch, sass_by_fn = disasm_sass_by_func(stdout)
        src_by_fn = {}
    if not sass_by_fn:
        return relpath, []
    # nvdisasm reports sm_100 for sm_100a; keep that alias but reject a real path/content mismatch.
    if (path_arch and arch and arch != path_arch
            and not (path_arch.endswith('a') and arch == path_arch[:-1])):
        return relpath, None
    arch = path_arch or arch
    sass_by_fn = _fill_elided_islands(cubin_path, sass_by_fn)
    ptx_text = None
    linemap = None
    if want_ptx and HAVE_ELFTOOLS:
        try:
            ptx_text, linemap = extract_ptx_and_linemap(cubin_path)
        except Exception:
            ptx_text, linemap = None, None
    synthetic_by_fn: dict[str, dict] = {}
    synthetic_diagnostics = None
    if want_ptx:
        try:
            elf_encodings = elf_encodings_by_func(cubin_path, sass_by_fn)
            nvdisasm_encodings = disasm_encodings_by_func(stdout)
            exact_encodings = {
                function: (elf_encodings.get(function)
                           or nvdisasm_encodings.get(function, {}))
                for function in sass_by_fn
            }
            synthetic_by_fn, synthetic_diagnostics = _synthetic_ptx_for_cubin(
                sidecar_cubin_path or cubin_path,
                arch,
                sass_by_fn,
                exact_encodings,
                embedded_ptx=bool(ptx_text),
            )
            if synthetic_diagnostics:
                synthetic_diagnostics['encoding_source_kernels'] = {
                    'elf_text_section': sum(
                        1 for function in sass_by_fn
                        if elf_encodings.get(function)),
                    'nvdisasm_hex_fallback': sum(
                        1 for function in sass_by_fn
                        if not elf_encodings.get(function)
                        and nvdisasm_encodings.get(function)),
                }
        except Exception:
            # A sidecar is optional evidence: a parser issue drops the PTX, never the SASS.
            if _synthetic_cubin_identity(sidecar_cubin_path or cubin_path):
                synthetic_diagnostics = {
                    'candidate_cubins': 1,
                    'candidate_kernels': len(sass_by_fn),
                    'attached_ptx_kernels': 0,
                    'attached_linemap_kernels': 0,
                    'embedded_precedence_kernels': 0,
                    'sidecar_overrode_embedded_kernels': 0,
                    'rejected_kernels': len(sass_by_fn),
                    'rejections': {'internal_validation_error': len(sass_by_fn)},
                    'linemap_rejections': {},
                    'linemap_sources': {},
                    'encoding_source_kernels': {},
                    'sass_text_variants': 0,
                    'sidecars': [],
                }
    kernels = []
    select_dropped = 0
    for fn, rows in sass_by_fn.items():
        if keep_functions is not None and fn not in keep_functions:
            select_dropped += 1
            continue
        fn_linemap = None
        if linemap:
            fn_linemap = linemap.get(fn) or linemap.get('__nofunc__')
        synthetic = synthetic_by_fn.get(fn)
        if synthetic:
            fn_linemap = synthetic.get('linemap')
        fn_srcmap = src_by_fn.get(fn) if want_src else None
        fn_srctext = None
        if fn_srcmap:
            try:
                fn_srctext = collect_src_text(fn_srcmap, src_root_map)
            except Exception:
                fn_srctext = None
        kernels.append({
            'function': fn,
            'arch': arch,
            'sass': rows,
            'ptx': (synthetic['ptx'] if synthetic else None),
            'linemap': fn_linemap,
            'srcmap': fn_srcmap,
            'srctext': fn_srctext,
        })
    return relpath, {
        'ptx': ptx_text,
        'kernels': kernels,
        'synthetic_ptx': synthetic_diagnostics,
        'select_dropped': select_dropped,
    }


def worker(args):
    cubin_path, *rest = args
    with CS.materialized_cubin(cubin_path) as raw_path:
        # Lets consumers prove a relocated cubin root serves this corpus's bytes.
        digest = hashlib.sha256()
        with open(raw_path, 'rb') as stream:
            for block in iter(lambda: stream.read(4 << 20), b''):
                digest.update(block)
        relpath, payload = _worker_raw(
            raw_path,
            *rest,
            sidecar_cubin_path=os.fspath(CS.logical_cubin_path(cubin_path)),
        )
    return relpath, digest.hexdigest(), payload


_ARCH_COMPONENT_RE = re.compile(r'sm_?([1-9]\d*[a-z]?)\Z', re.IGNORECASE)
_ARCH_FILENAME_RE = re.compile(
    r'(?:^|[^A-Za-z0-9])sm_?([1-9]\d*[a-z]?)(?=$|[^A-Za-z0-9])',
    re.IGNORECASE,
)
_SOURCE_NAME_RE = re.compile(r'[a-z][a-z0-9_]*\Z')


def _parse_csv_set(values: list[str], pattern: re.Pattern[str],
                   option: str) -> frozenset[str]:
    selected: set[str] = set()
    for group in values:
        for value in group.split(','):
            value = value.strip()
            if not pattern.fullmatch(value):
                raise ValueError(f'invalid {option} value: {value!r}')
            selected.add(value)
    return frozenset(selected)


def parse_arches(values: list[str]) -> frozenset[str]:
    return _parse_csv_set(values, _ARCH_TOKEN_RE, '--arch')


def parse_source_names(values: list[str]) -> frozenset[str]:
    return _parse_csv_set(values, _SOURCE_NAME_RE, '--source-name')


CATALOG_ENV = 'CORPUS_CATALOG'


def is_catalog(d: str) -> bool:
    """Whether d holds a source catalog: sources/*.toml."""
    src = os.path.join(d, 'sources')
    return os.path.isdir(src) and any(n.endswith('.toml') for n in os.listdir(src))


def resolve_catalog_root(corpus: str, given: str | None = None) -> str:
    """The folder of the source catalog whose verdicts decide: --catalog, then $CORPUS_CATALOG, then the
    nearest folder above the corpus root that holds one. A folder found by the walk can only drop
    sources, because a source its catalog does not name is unknown and fails closed."""
    for where, d in (('--catalog', given), (CATALOG_ENV, os.environ.get(CATALOG_ENV))):
        if d:
            if is_catalog(d):
                return d
            raise ValueError(f'{where} names no source catalog (sources/*.toml): {d!r}')
    d = os.path.abspath(corpus)
    while True:
        if is_catalog(d):
            return d
        parent = os.path.dirname(d)
        if parent == d:
            break
        d = parent
    raise ValueError(
        'could not locate a source catalog (needed for --redistributable verdicts); '
        f'give --catalog DIR or set {CATALOG_ENV}')


def catalog_sha256(root: str, files: list[tuple[str, bytes]] | None = None) -> str:
    """sha256 over the files the verdicts are read from (corpus_licences.catalog_files), each as its path under
    sources/ and its bytes: which catalog decided, without naming where it sits."""
    h = hashlib.sha256()
    for rel, data in catalog_files(root) if files is None else files:
        h.update(rel.encode() + b'\0' + data)
    return h.hexdigest()


def redistributable_sources(licences: dict, keep_arr: bool = False) -> frozenset[str]:
    """The sources whose SASS may be published: verdict redistributable.sass = true, and with
    `keep_arr` also the all-rights-reserved (ARR) ones, whose verdict is false. EULA, copyleft and
    unknown sources never are."""
    allowed = frozenset(name for name, (licence, sass, _) in licences.items()
                        if sass or (keep_arr and licence == 'ARR'))
    if not allowed:
        raise ValueError('no redistributable sources found in the catalog')
    return allowed


def parse_src_root_map(values: list[str]) -> tuple[tuple[str, str], ...]:
    """--src-root-map OLD=NEW values -> ((OLD, NEW), ...), longest OLD first, so the deepest folder
    that names a file decides where it is read (corpus_disasm.remap_src_path). Both sides must be
    absolute, NEW an existing folder, and no OLD may repeat or be /."""
    pairs: dict[str, str] = {}
    for value in values:
        old, sep, new = value.partition('=')
        if not sep or not os.path.isabs(old) or not os.path.isabs(new):
            raise ValueError(f'--src-root-map {value!r}: expected OLD=NEW with two absolute paths')
        old, new = os.path.normpath(old), os.path.normpath(new)
        if old == '/':
            raise ValueError(f'--src-root-map {value!r}: OLD may not be /')
        if not os.path.isdir(new):
            raise ValueError(f'--src-root-map {value!r}: {new} is not a folder')
        if old in pairs:
            raise ValueError(f'--src-root-map names {old} twice')
        pairs[old] = new
    return tuple(sorted(pairs.items(), key=lambda pair: (-len(pair[0]), pair[0])))


def load_select_manifest(paths: list[str]) -> set[tuple[str, str, str, str]]:
    """Kernel-subset manifests -> (arch, source, cubin, function) keys. Takes
    search_select.jsonl.zst or selection.jsonl.zst (search-role records only); cubin matches by
    basename."""
    keys: set[tuple[str, str, str, str]] = set()
    for path in paths:
        if path.endswith('.zst'):
            import io

            import zstandard
            fh = io.TextIOWrapper(
                zstandard.ZstdDecompressor().stream_reader(open(path, 'rb')),
                encoding='utf-8')
        else:
            fh = open(path, encoding='utf-8')
        with fh:
            header_arch = ''
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if rec.get('t') == 'h':
                    header_arch = str(rec.get('arch') or '')
                    continue
                if 'roles' in rec and 'search' not in str(rec['roles']):
                    continue
                function = rec.get('function') or rec.get('kernel')
                if not function:
                    raise ValueError(f'{path}: select record without '
                                     f'function/kernel: {rec}')
                keys.add((str(rec.get('arch') or header_arch),
                          str(rec.get('source') or ''),
                          os.path.basename(str(rec.get('cubin') or '')),
                          str(function)))
    return keys


def arch_from_path(path: str) -> str:
    # The nearest exact component wins, so a source name like fp4_sm120 is not the arch.
    for component in reversed(os.path.normpath(path).split(os.sep)):
        match = _ARCH_COMPONENT_RE.fullmatch(component)
        if match:
            return 'sm_' + match.group(1).lower()
    matches = list(_ARCH_FILENAME_RE.finditer(os.path.basename(path)))
    return 'sm_' + matches[-1].group(1).lower() if matches else ''


def discover_cubins(corpus: str, arches: frozenset[str] = frozenset(),
                    source_names: frozenset[str] = frozenset()) -> list[str]:
    roots = ([os.path.join(corpus, name) for name in sorted(source_names)]
             if source_names else [corpus])
    cubins: list[str] = []
    for root in roots:
        # a hidden source folder (a generator's half-written output) is skipped as a root, as below one
        if (os.path.basename(root).startswith('.') and source_names) or os.path.islink(root) \
                or not os.path.isdir(root):
            continue
        for path in CS.discover_cubins(
                root, exclude_dir_prefixes=('.',)):
            logical = os.fspath(CS.logical_cubin_path(path))
            if not arches or arch_from_path(logical) in arches:
                cubins.append(os.fspath(path))
    return cubins


# An empty scan satisfies every downstream contract and, aimed at a live index, would replace it
# with nothing. Diagnose an empty root apart from a filter that selected nothing.
def diagnose_empty_discovery(corpus: str, arches: frozenset[str],
                             source_names: frozenset[str],
                             filtered_by_select: bool,
                             max_cap: int) -> dict[str, object]:
    """Rescanned without filters, so the root's health is measured."""
    root_exists = os.path.isdir(corpus) and not os.path.islink(corpus)
    unfiltered = discover_cubins(corpus) if root_exists else []
    logical = [os.fspath(CS.logical_cubin_path(path)) for path in unfiltered]
    arches_present = sorted({a for a in map(arch_from_path, logical) if a})
    sources_present = sorted(
        {os.path.normpath(os.path.relpath(path, corpus)).split(os.sep)[0]
         for path in logical}) if root_exists else []
    missing_source_dirs = sorted(
        name for name in source_names
        if not os.path.isdir(os.path.join(corpus, name)))
    if not root_exists:
        reason = 'corpus_root_missing'
    elif not unfiltered:
        reason = 'corpus_root_holds_no_cubins'
    elif filtered_by_select:
        reason = 'select_manifest_matched_no_cubin'
    elif arches or source_names:
        reason = 'filters_selected_no_cubins'
    elif max_cap:
        reason = 'max_cap_selected_no_cubins'
    else:
        # The unfiltered rescan disagrees under no filter: a racing corpus.
        reason = 'discovery_disagrees_with_rescan'
    return {
        'reason': reason,
        'corpus_root': os.path.abspath(corpus),
        'corpus_root_is_directory': root_exists,
        'cubins_under_root_unfiltered': len(unfiltered),
        'arches_requested': sorted(arches),
        'arches_present_under_root': arches_present,
        'sources_requested': sorted(source_names),
        'sources_present_under_root': sources_present,
        'requested_source_dirs_missing': missing_source_dirs,
        'select_manifest_applied': filtered_by_select,
        'max_cap': max_cap,
    }


def existing_index_population(out: str) -> dict[str, object]:
    """Byte sizes of what --out already publishes, measured from the files a rebuild truncates, not
    from meta.json."""
    def size(*parts: str) -> int:
        try:
            return os.path.getsize(os.path.join(out, *parts))
        except OSError:
            return 0

    blob_bytes = 0
    for name in ('sass', 'ptx', 'src'):
        directory = os.path.join(out, name)
        try:
            entries = os.listdir(directory)
        except OSError:
            continue
        blob_bytes += sum(size(name, entry) for entry in entries)
    index_bytes = size('index.tsv')
    kernels_bytes = size('kernels.jsonl')
    packed_bytes = size('search.v3') + size('aux.v1')
    return {
        'out': os.path.abspath(out),
        'index_tsv_bytes': index_bytes,
        'kernels_jsonl_bytes': kernels_bytes,
        'blob_bytes': blob_bytes,
        'packed_bytes': packed_bytes,
        'nonempty': bool(index_bytes or kernels_bytes or blob_bytes
                         or packed_bytes),
    }


def _refuse(reason: str, lines: list[str]) -> int:
    print(f'\nREFUSED ({reason}):', file=sys.stderr)
    for line in lines:
        print(f'  {line}', file=sys.stderr)
    return 2


def _logical_cubin_digest(path: str) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with CS.materialized_cubin(path) as raw_path:
        with open(raw_path, 'rb') as stream:
            while block := stream.read(4 << 20):
                digest.update(block)
                size += len(block)
    return digest.hexdigest(), size


def deduplicate_cubins(cubins: list[str], scope=None) -> tuple[list[str], dict[str, object]]:
    kept: list[str] = []
    seen: dict[tuple[object, ...], str] = {}
    duplicate_groups: set[tuple[object, ...]] = set()
    by_arch: collections.Counter[str] = collections.Counter()
    duplicate_bytes = 0
    for path in cubins:
        digest, size = _logical_cubin_digest(path)
        arch = arch_from_path(os.fspath(CS.logical_cubin_path(path)))
        identity = (arch, digest, size, scope(path) if scope is not None else None)
        if identity in seen:
            duplicate_groups.add(identity)
            by_arch[arch] += 1
            duplicate_bytes += size
            continue
        seen[identity] = path
        kept.append(path)
    return kept, {
        'candidates': len(cubins),
        'retained': len(kept),
        'duplicates': len(cubins) - len(kept),
        'duplicate_groups': len(duplicate_groups),
        'duplicate_logical_bytes': duplicate_bytes,
        'duplicates_by_arch': dict(sorted(by_arch.items())),
    }


def _kernel_sequence_digest(arch: str, rows: list[tuple[int, str]]) -> bytes:
    """Content address of an arch-local SASS-text sequence; addresses are excluded because linked
    functions move when unrelated functions are added.
    """
    digest = hashlib.sha256()
    encoded_arch = arch.encode('utf-8')
    digest.update(struct.pack('<I', len(encoded_arch)))
    digest.update(encoded_arch)
    digest.update(struct.pack('<Q', len(rows)))
    for _addr, sass in rows:
        encoded = sass.encode('utf-8')
        digest.update(struct.pack('<I', len(encoded)))
        digest.update(encoded)
    return digest.digest()


def pack_outputs(args):
    """Run the Rust packer; each subprocess verifies before its atomic rename, so the timers include
    that."""
    common = [args.out, '--window-log', str(args.pack_window_log)]
    t0 = time.time()
    subprocess.run([args.corpus_index_bin, 'pack', *common, '--level',
                    str(args.pack_level), '--workers',
                    str(args.pack_workers), '--zstd-workers',
                    str(args.pack_zstd_workers)], check=True)
    t_pack = time.time()
    subprocess.run([args.corpus_index_bin, 'pack-aux', *common, '--level',
                    str(args.pack_aux_level), '--workers',
                    str(args.pack_workers)], check=True)
    return {'pack_seconds': round(t_pack - t0, 1),
            'pack_aux_seconds': round(time.time() - t_pack, 1)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--corpus', required=True,
                    help='folder to walk for cubins (the index names each by its path under it)')
    ap.add_argument('--out', default='/var/tmp/corpus_index')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--result-spool-gb', type=float, default=64.0,
                    help='disk high-water for completed out-of-order cubin '
                         'results (default: 64 GiB)')
    ap.add_argument('--result-spool-files', type=int, default=0,
                    help='maximum active + completed result files; 0 chooses '
                         'max(4096, 128 * workers)')
    ap.add_argument('--shards', type=int, default=64,
                    help='number of sass/ptx blob shards (spreads big files)')
    ap.add_argument('--max', type=int, default=0, help='0 = no cap')
    ap.add_argument('--dedup', choices=('none', 'cubin', 'kernel'),
                    default='kernel',
                    help='duplicate filtering: none preserves every occurrence; '
                         'cubin skips byte-identical cubins; kernel (default) '
                         'also keeps one exact per-architecture SASS sequence')
    ap.add_argument('--mem-floor-gb', type=float, default=22.0)
    ap.add_argument('--nvdisasm', default=None,
                    help='nvdisasm executable (default: rsi_core.nvdisasm\'s '
                         'resolution -- $NVDISASM, then PATH, then '
                         '$CUDA_HOME/bin, then /usr/local/cuda/bin)')
    ap.add_argument('--nvdisasm-timeout', type=int, default=40,
                    help='minimum per-cubin nvdisasm timeout in seconds; '
                         'large cubins still receive up to the built-in '
                         'size-scaled allowance (default: 40)')
    ap.add_argument('--allow-failed-cubins', action='store_true',
                    help='publish an incomplete index when nvdisasm fails for '
                         'one or more cubins (default: fail closed)')
    ap.add_argument('--allow-empty-index', action='store_true',
                    help='publish an index built from zero cubins / zero '
                         'kernels (default: REFUSE with exit 2 — an empty '
                         'index is indistinguishable from a complete one to '
                         'every consumer). Never licenses replacing a '
                         'NON-EMPTY index at --out; that refusal has no '
                         'escape. Recorded in meta.json.vacuity.')
    ap.add_argument('--arch', action='append', default=[],
                    metavar='ARCH[,ARCH...]',
                    help='restrict to exact canonical arch token(s), e.g. '
                         'sm_100a; repeat or comma-separate; omitted = all')
    ap.add_argument('--source-name', action='append', default=[],
                    metavar='NAME[,NAME...]',
                    help='restrict to exact top-level corpus source names; '
                         'repeat or comma-separate; omitted = all')
    ap.add_argument('--redistributable', action='store_true',
                    help='restrict to sources whose catalog verdict is '
                         'redistributable.sass = true (read from the '
                         'source catalog: --catalog, $CORPUS_CATALOG, or the '
                         'first one found above the corpus folder). OFF by default - local indexes should '
                         'include everything; use this when building an '
                         'index for publication so flagged sources (EULA '
                         'library disassembly etc.) cannot slip in. '
                         'Unknown sources fail closed. Composes with '
                         '--source-name (intersection) and --select. Old '
                         'source names take their successor\'s verdict, and '
                         'removed sources their own cited one '
                         '(the catalog\'s sources/retired/).')
    ap.add_argument('--catalog', metavar='DIR',
                    help='the source catalog folder (sources/*.toml) whose '
                         'verdicts --redistributable reads')
    ap.add_argument('--keep-arr', action='store_true',
                    help='with --redistributable, also keep the all-rights-'
                         'reserved (license = "ARR") sources, whose catalog '
                         'verdicts for SASS and source are both false: their '
                         'SASS, and with --src their source text. Whether they '
                         'are published is a separate decision, so it is one '
                         'switch; EULA, copyleft and unknown sources still go.')
    ap.add_argument('--select', action='append', default=[], metavar='PATH',
                    help='kernel-subset manifest(s) from the corpus generator\'s distill step '
                         '(search_select.jsonl[.zst] or selection.jsonl.zst; '
                         'search-role records). Only listed (arch, source, '
                         'cubin, function) kernels are indexed; repeatable.')
    ap.add_argument('--no-ptx', action='store_true',
                    help='skip embedded and synthetic PTX/line-map extraction '
                         '(explicit SASS-only index, faster)')
    ap.add_argument('--allow-missing-synthetic-ptx', action='store_true',
                    help='publish even when a retained ptx_enumerator kernel '
                         'cannot be bound to its adjacent ptx_sass_map row '
                         '(default: fail closed; emergency/audit escape only)')
    ap.add_argument('--src', action='store_true',
                    help='ALSO extract CUDA-source attribution via '
                    '`nvdisasm -gi` (//## File markers): per-kernel '
                    'addr->{src_file,line} map + the referenced source text. '
                    'Only meaningful on line-info cubins; needs the source '
                    'tree present on disk. Slightly slower (uses -gi).')
    ap.add_argument('--src-root-map', action='append', default=[], metavar='OLD=NEW',
                    help='with --src, read a source file the line info names under '
                    'the folder OLD from the same place under NEW, for sources '
                    'fetched again elsewhere. The index keeps the name the '
                    'line info gives. Repeatable; the longest OLD that names a file '
                    'wins.')
    ap.add_argument('--pack', '--pack-v3', '--pack-v2', dest='pack',
                    action='store_true',
                    help='atomically pack + verify search.v3 and aux.v1 after '
                         'the v1 build (--pack-v2 is a compatibility alias)')
    ap.add_argument('--corpus-index-bin', default=os.environ.get(
        'CORPUS_INDEX_BIN', os.path.join(os.path.dirname(__file__), '..',
                                        'native', 'corpus_index', 'target',
                                        'release', 'corpus-index')),
                    help='corpus-index helper used by --pack (`make corpus-index`)')
    ap.add_argument('--pack-level', '--v2-level', dest='pack_level',
                    type=int, default=19,
                    help='search.v3 zstd level, 1..22 (default: 19)')
    ap.add_argument('--pack-window-log', '--v2-window-log',
                    dest='pack_window_log', type=int, default=27,
                    help='packed zstd long-distance window log, 10..27 '
                         '(default: 27 = 128 MiB)')
    ap.add_argument('--pack-aux-level', dest='pack_aux_level', type=int,
                    default=0,
                    help='aux.v1 zstd level, 1..22 (default: --pack-level; '
                         'changes physical aux bytes only — logical content '
                         'is manifest-verified either way)')
    ap.add_argument('--pack-zstd-workers', type=int, default=1,
                    help='threads for packed search.v3 zstd frames; changes '
                         'physical bytes (default: 1)')
    ap.add_argument('--pack-workers', type=int, default=0,
                    help='Rust pack/remap/verify workers; 0 chooses '
                         'min(--workers, 256)')
    args = ap.parse_args()
    if not 1 <= args.pack_level <= 22:
        ap.error('--pack-level must be in 1..22')
    if not 10 <= args.pack_window_log <= 27:
        ap.error('--pack-window-log must be in 10..27')
    if args.pack_aux_level and not 1 <= args.pack_aux_level <= 22:
        ap.error('--pack-aux-level must be in 1..22')
    if not 1 <= args.pack_zstd_workers <= 256:
        ap.error('--pack-zstd-workers must be in 1..256')
    if not 0 <= args.pack_workers <= 256:
        ap.error('--pack-workers must be in 0..256')
    if args.workers < 1:
        ap.error('--workers must be positive')
    args.pack_workers = args.pack_workers or min(args.workers, 256)
    args.pack_aux_level = args.pack_aux_level or args.pack_level
    if args.result_spool_gb <= 0:
        ap.error('--result-spool-gb must be positive')
    if args.result_spool_files < 0:
        ap.error('--result-spool-files must be non-negative')
    if args.nvdisasm_timeout <= 0:
        ap.error('--nvdisasm-timeout must be positive')
    try:
        arches = parse_arches(args.arch)
        source_names = parse_source_names(args.source_name)
        src_root_map = parse_src_root_map(args.src_root_map)
    except ValueError as exc:
        ap.error(str(exc))
    if src_root_map and not args.src:
        ap.error('--src-root-map only means something with --src')

    if args.keep_arr and not args.redistributable:
        ap.error('--keep-arr only means something with --redistributable')
    redistributable_allowed: frozenset[str] | None = None
    redistributable_excluded: list[str] = []
    redistributable_renamed: dict[str, str] = {}
    catalog_digest: str | None = None   # which catalog decided, kept in meta.json
    if args.redistributable:
        try:
            catalog_root = resolve_catalog_root(args.corpus, args.catalog)
            files = catalog_files(catalog_root)
            catalog_digest = catalog_sha256(catalog_root, files)
            licences = load_source_licences(catalog_root, files=files)
            redistributable_allowed = redistributable_sources(licences, keep_arr=args.keep_arr)
        except (OSError, ValueError) as exc:
            ap.error(f'--redistributable: {exc}')
        present = sorted(
            d for d in os.listdir(args.corpus)
            if not d.startswith('.') and os.path.isdir(os.path.join(args.corpus, d))
            and not os.path.islink(os.path.join(args.corpus, d)))
        redistributable_renamed = {d: licences[d][2] for d in present
                                   if d in licences and licences[d][2]}
        redistributable_excluded = [
            d for d in present if d not in redistributable_allowed]
        # every dropped source by name, with its licence and verdict, or as not in the catalog
        for d in redistributable_excluded:
            if d not in licences:
                why = 'not in the catalog'
            else:
                licence, _, successor = licences[d]
                why = (f'licence {licence}, redistributable.sass false'
                       + (f', as {successor}' if successor else ''))
            print(f'--redistributable: dropping {d} ({why})', file=sys.stderr)
        if source_names:
            dropped = sorted(source_names - redistributable_allowed)
            if dropped:
                print(f'--redistributable: dropping --source-name entries '
                      f'without a redistributable.sass=true verdict: '
                      f'{", ".join(dropped)}', file=sys.stderr)
            source_names = frozenset(source_names) & redistributable_allowed
        else:
            source_names = frozenset(
                d for d in present if d in redistributable_allowed)
        if not source_names:
            ap.error('--redistributable left no sources to index')
        print(f'--redistributable: {len(source_names)} sources kept, '
              f'{len(redistributable_excluded)} present-but-flagged excluded',
              file=sys.stderr)

    select: set[tuple[str, str, str, str]] | None = None
    if args.select:
        try:
            select = load_select_manifest(args.select)
        except (OSError, ValueError) as exc:
            ap.error(f'--select: {exc}')
        if not select:
            ap.error('--select manifest(s) contain no kernels')
        print(f'--select: {len(select)} kernels listed', file=sys.stderr)

    print(f'discovering cubins under {args.corpus}…', file=sys.stderr)
    cubins = discover_cubins(args.corpus, arches, source_names)
    if select is not None:
        # Prefilter cubins that can hold a selected kernel; final filtering is per kernel.
        wanted_cubins = {(source, cubin) for _a, source, cubin, _f in select}
        def _cubin_wanted(path: str) -> bool:
            logical = os.path.relpath(
                os.fspath(CS.logical_cubin_path(path)), args.corpus)
            parts = os.path.normpath(logical).split(os.sep)
            return (parts[0], os.path.basename(logical)) in wanted_cubins
        cubins = [c for c in cubins if _cubin_wanted(c)]
    if args.max:
        cubins = cubins[:args.max]
    cubin_dedup = {
        'candidates': len(cubins),
        'retained': len(cubins),
        'duplicates': 0,
        'duplicate_groups': 0,
        'duplicate_logical_bytes': 0,
        'duplicates_by_arch': {},
    }
    if args.dedup in ('cubin', 'kernel'):
        dedup_scope = None
        if select is not None:
            # Byte-identical cubins are interchangeable only when the selection asks the same
            # function set of both, or the cubin filter would erase selected kernels.
            selected_functions: dict[
                tuple[str, str, str], set[str]
            ] = collections.defaultdict(set)
            for selected_arch, selected_source, selected_cubin, selected_function in select:
                selected_functions[
                    selected_arch, selected_source, selected_cubin
                ].add(selected_function)

            def dedup_scope(path: str) -> tuple[str, ...]:
                logical = os.path.relpath(
                    os.fspath(CS.logical_cubin_path(path)), args.corpus)
                parts = os.path.normpath(logical).split(os.sep)
                key = (arch_from_path(logical), parts[0], os.path.basename(logical))
                return tuple(sorted(selected_functions.get(key, ())))

        cubins, cubin_dedup = deduplicate_cubins(cubins, dedup_scope)

    required_arches = arches or frozenset(
        filter(None, (arch_from_path(os.fspath(CS.logical_cubin_path(c)))
                      for c in cubins)))
    try:
        # "No nvdisasm anywhere" stays the same refusal an unusable --nvdisasm gets.
        try:
            requested = args.nvdisasm or nvd.path()
        except nvd.Unavailable as exc:
            raise ValueError(str(exc)) from exc
        nvdisasm = inspect_nvdisasm(requested, required_arches)
    except ValueError as exc:
        ap.error(str(exc))

    # Decide emptiness before `open(index.tsv, 'w')` below, which is the destructive act.
    existing = existing_index_population(args.out)
    vacuity: dict[str, object] = {
        'cubins_discovered': len(cubins),
        'empty_index_escape': bool(args.allow_empty_index),
        'existing_index_at_out': existing,
        'discovery_diagnosis': None,
    }
    if not cubins:
        diagnosis = diagnose_empty_discovery(
            args.corpus, arches, source_names, select is not None, args.max)
        vacuity['discovery_diagnosis'] = diagnosis
        detail = [
            f'looked for cubins under {diagnosis["corpus_root"]}'
            f' (is a directory: {diagnosis["corpus_root_is_directory"]})',
            f'unfiltered rescan of that root found '
            f'{diagnosis["cubins_under_root_unfiltered"]} cubin(s)',
            f'--arch requested {diagnosis["arches_requested"] or "(all)"}; '
            f'arches present under the root: '
            f'{diagnosis["arches_present_under_root"] or "(none)"}',
            f'--source-name requested {diagnosis["sources_requested"] or "(all)"}'
            f'; sources present under the root: '
            f'{diagnosis["sources_present_under_root"] or "(none)"}',
        ]
        if diagnosis['requested_source_dirs_missing']:
            detail.append('requested --source-name directories that do not '
                          'exist under the root: '
                          + ', '.join(diagnosis['requested_source_dirs_missing']))
        if diagnosis['select_manifest_applied']:
            detail.append(f'--select manifests {list(args.select)} matched no '
                          'discovered cubin')
        if existing['nonempty']:
            return _refuse(
                'would replace a non-empty index with an empty one',
                detail + [
                    f'{existing["out"]} already holds index.tsv '
                    f'{existing["index_tsv_bytes"]} B, kernels.jsonl '
                    f'{existing["kernels_jsonl_bytes"]} B, blobs '
                    f'{existing["blob_bytes"]} B, packed '
                    f'{existing["packed_bytes"]} B',
                    'nothing was written; --allow-empty-index does NOT cover '
                    'this — point --out somewhere else or remove it yourself',
                ])
        if not args.allow_empty_index:
            return _refuse(diagnosis['reason'], detail + [
                'nothing was written; pass --allow-empty-index if an empty '
                'index really is the intended artifact',
            ])
        print(f'--allow-empty-index: publishing an EMPTY index '
              f'({diagnosis["reason"]})', file=sys.stderr)


    want_ptx = not args.no_ptx
    want_src = args.src
    os.makedirs(args.out, exist_ok=True)
    sass_dir = os.path.join(args.out, 'sass')
    ptx_dir = os.path.join(args.out, 'ptx')
    lm_dir = os.path.join(args.out, 'linemap')
    src_dir = os.path.join(args.out, 'src')
    sm_dir = os.path.join(args.out, 'srcmap')
    dirs = [sass_dir, ptx_dir, lm_dir]
    if want_src:
        dirs += [src_dir, sm_dir]
    for d in dirs:
        os.makedirs(d, exist_ok=True)

    print(f'{len(cubins)} cubins · workers={args.workers} · '
          f'ptx={"on" if want_ptx else "off"}'
          f' (embedded={"on" if HAVE_ELFTOOLS else "off"}) · '
          f'src={"on" if want_src else "off"} · shards={args.shards}',
          file=sys.stderr)

    # Blob offsets are UTF-8 byte counts, so write UTF-8 regardless of locale.
    idx_fh = open(os.path.join(args.out, 'index.tsv'), 'w',
                  encoding='utf-8', buffering=1 << 20)
    kern_fh = open(os.path.join(args.out, 'kernels.jsonl'), 'w',
                   encoding='utf-8', buffering=1 << 20)
    sass_fhs = [open(os.path.join(sass_dir, f'{i:02d}.txt'), 'w',
                     encoding='utf-8', buffering=1 << 20)
                for i in range(args.shards)]
    ptx_fhs = [open(os.path.join(ptx_dir, f'{i:02d}.txt'), 'w',
                    encoding='utf-8', buffering=1 << 20)
               for i in range(args.shards)]
    src_fhs = ([open(os.path.join(src_dir, f'{i:02d}.txt'), 'w',
                     encoding='utf-8', buffering=1 << 20)
                for i in range(args.shards)] if want_src else [])
    sass_pos = [0] * args.shards
    ptx_pos = [0] * args.shards
    src_pos = [0] * args.shards
    # Stream per-kernel maps; holding the nested dicts multiplies memory.
    lm_json = ShardedJsonObjects(lm_dir, args.shards)
    sm_json = ShardedJsonObjects(sm_dir, args.shards)

    kid = 0
    arch_counts: collections.Counter = collections.Counter()
    arch_kernels: collections.Counter = collections.Counter()
    total_insts = 0
    ptx_kernels = 0
    srcmap_kernels = 0
    synthetic_ptx_counts: collections.Counter = collections.Counter()
    synthetic_ptx_rejections: collections.Counter = collections.Counter()
    synthetic_linemap_rejections: collections.Counter = collections.Counter()
    synthetic_linemap_sources: collections.Counter = collections.Counter()
    synthetic_encoding_sources: collections.Counter = collections.Counter()
    synthetic_ptx_sidecars: set[str] = set()
    ok = 0
    fail = 0
    failed_cubins: list[str] = []
    empty = 0
    select_dropped = 0
    candidate_kernels = 0
    candidate_instructions = 0
    duplicate_kernels = 0
    duplicate_kernel_instructions = 0
    duplicate_kernel_groups: set[bytes] = set()
    duplicate_kernels_by_arch: collections.Counter[str] = collections.Counter()
    seen_kernel_sequences: set[bytes] = set()
    t0 = time.time()
    last_mem_check = 0.0

    select_by_cubin: dict[tuple[str, str, str], set[str]] = collections.defaultdict(set)
    for selected_arch, selected_source, selected_cubin, selected_function in (select or ()):
        select_by_cubin[selected_arch, selected_source, selected_cubin].add(
            selected_function)

    def keep_functions_for(path: str):
        if select is None:
            return None
        logical = os.path.relpath(os.fspath(CS.logical_cubin_path(path)),
                                  args.corpus)
        parts = os.path.normpath(logical).split(os.sep)
        key = (arch_from_path(logical), parts[0], os.path.basename(logical))
        return frozenset(select_by_cubin.get(key, ()))

    work = [(c, os.path.relpath(CS.logical_cubin_path(c), args.corpus),
             arch_from_path(os.fspath(CS.logical_cubin_path(c))),
             want_ptx, want_src, nvdisasm['path'], args.nvdisasm_timeout,
             keep_functions_for(c), src_root_map)
            for c in cubins]

    cubin_digests: dict[str, str] = {}
    max_pending = 2 * args.workers
    max_spool_files = args.result_spool_files or max(4096, 128 * args.workers)
    if max_spool_files < max_pending:
        ap.error('--result-spool-files must be at least 2 * --workers')
    max_spool_bytes = int(args.result_spool_gb * (1 << 30))
    # Scratch on the output filesystem: /tmp is often a small tmpfs and the spool can reach tens of
    # GiB.
    with tempfile.TemporaryDirectory(
        dir=args.out, prefix='.corpus-index-results.'
    ) as spool_dir, ProcessPoolExecutor(max_workers=args.workers,
                        mp_context=get_context("fork")) as ex:
        for i, (relpath, cubin_digest, payload) in enumerate(
                ordered_spooled_map(
                    ex,
                    worker,
                    work,
                    max_pending,
                    spool_dir=spool_dir,
                    max_spool_files=max_spool_files,
                    max_spool_bytes=max_spool_bytes,
                )):
            # At most one /proc/meminfo read every ~3 s.
            now = time.time()
            if now - last_mem_check > 3.0:
                last_mem_check = now
                if mem_available_gb() < args.mem_floor_gb:
                    wait_for_memory(args.mem_floor_gb)
            if i % 500 == 0:
                el = now - t0
                rate = (i + 1) / max(el, 1e-6)
                eta = (len(cubins) - i) / max(rate, 1e-6)
                print(f'  [{i}/{len(cubins)}] {rate:.0f} cubin/s · '
                      f'{kid} kernels · {total_insts} insts · '
                      f'eta {eta:.0f}s · mem {mem_available_gb():.0f}G',
                      file=sys.stderr)
            cubin_digests[relpath] = cubin_digest
            if payload is None:
                fail += 1
                failed_cubins.append(relpath)
                continue
            if not payload:
                empty += 1
                continue
            ok += 1
            select_dropped += int(payload.get('select_dropped') or 0)
            cubin_arch = arch_from_path(relpath)
            ptx_text = payload.get('ptx')
            synthetic_diagnostics = payload.get('synthetic_ptx')
            if synthetic_diagnostics:
                for key in (
                    'candidate_cubins', 'candidate_kernels',
                    'attached_ptx_kernels', 'attached_linemap_kernels',
                    'embedded_precedence_kernels',
                    'sidecar_overrode_embedded_kernels', 'rejected_kernels',
                    'sass_text_variants',
                ):
                    synthetic_ptx_counts[key] += int(
                        synthetic_diagnostics.get(key) or 0)
                synthetic_ptx_rejections.update(
                    synthetic_diagnostics.get('rejections') or {})
                synthetic_linemap_rejections.update(
                    synthetic_diagnostics.get('linemap_rejections') or {})
                synthetic_linemap_sources.update(
                    synthetic_diagnostics.get('linemap_sources') or {})
                synthetic_encoding_sources.update(
                    synthetic_diagnostics.get('encoding_source_kernels') or {})
                synthetic_ptx_sidecars.update(
                    synthetic_diagnostics.get('sidecars') or [])
            retained_kernels = []
            source_name = os.path.normpath(relpath).split(os.sep)[0]
            for k in payload['kernels']:
                arch = k['arch'] or ''
                if select is not None and (
                        arch, source_name, os.path.basename(relpath),
                        k['function']) not in select:
                    select_dropped += 1
                    continue
                rows = k['sass']
                candidate_kernels += 1
                candidate_instructions += len(rows)
                if args.dedup == 'kernel':
                    sequence = _kernel_sequence_digest(arch, rows)
                    if sequence in seen_kernel_sequences:
                        duplicate_kernels += 1
                        duplicate_kernel_instructions += len(rows)
                        duplicate_kernel_groups.add(sequence)
                        duplicate_kernels_by_arch[arch] += 1
                        continue
                    seen_kernel_sequences.add(sequence)
                retained_kernels.append(k)

            # PTX is per cubin: write it once and let every kernel reference it; write nothing when
            # dedup drops them all.
            ptx_shard = -1
            ptx_off = -1
            ptx_len = 0
            if ptx_text and retained_kernels:
                ptx_shard = ok % args.shards
                pb = (ptx_text + '\n\x00\x00\n').encode('utf-8')
                ptx_off = ptx_pos[ptx_shard]
                ptx_fhs[ptx_shard].write(ptx_text + '\n\x00\x00\n')
                ptx_pos[ptx_shard] += len(pb)
                ptx_len = len(pb)
            for k in retained_kernels:
                arch = k['arch'] or ''
                shard = kid % args.shards
                rows = k['sass']
                n = len(rows)
                total_insts += n
                arch_kernels[arch] += 1
                buf = []
                for _addr, sass in rows:
                    buf.append(f'{kid}\t{sass}\n')
                idx_fh.write(''.join(buf))
                block = ''.join(f'{addr:04x}\t{sass}\n' for addr, sass in rows)
                bb = block.encode('utf-8')
                s_off = sass_pos[shard]
                sass_fhs[shard].write(block)
                sass_pos[shard] += len(bb)
                lm = k.get('linemap')
                if lm:
                    lm_json.add(shard, kid, lm)
                rec = {
                    'id': kid,
                    'cubin': relpath,
                    'arch': arch,
                    'function': k['function'],
                    'n_sass': n,
                    'shard': shard,
                    's_off': s_off,
                    's_len': len(bb),
                }
                # Embedded PTX is one per-cubin blob; an enumerator snippet is per kernel.
                kernel_ptx_shard = ptx_shard
                kernel_ptx_off = ptx_off
                kernel_ptx_len = ptx_len
                synthetic_ptx = k.get('ptx')
                if synthetic_ptx:
                    kernel_ptx_shard = shard
                    pb = (synthetic_ptx + '\n\x00\x00\n').encode('utf-8')
                    kernel_ptx_off = ptx_pos[shard]
                    ptx_fhs[shard].write(synthetic_ptx + '\n\x00\x00\n')
                    ptx_pos[shard] += len(pb)
                    kernel_ptx_len = len(pb)
                if kernel_ptx_off >= 0:
                    rec['p_shard'] = kernel_ptx_shard
                    rec['p_off'] = kernel_ptx_off
                    rec['p_len'] = kernel_ptx_len
                    ptx_kernels += 1
                if lm:
                    rec['has_linemap'] = True
                # --src: per-kernel srcmap plus the source-text blob.
                if want_src:
                    sm = k.get('srcmap')
                    if sm:
                        sm_json.add(shard, kid, {str(a): v
                                                for a, v in sm.items()})
                        rec['has_srcmap'] = True
                        srcmap_kernels += 1
                    stext = k.get('srctext')
                    if stext:
                        sj = json.dumps(stext) + '\n\x00\x00\n'
                        sjb = sj.encode('utf-8')
                        rec['src_shard'] = shard
                        rec['src_off'] = src_pos[shard]
                        rec['src_len'] = len(sjb)
                        src_fhs[shard].write(sj)
                        src_pos[shard] += len(sjb)
                kern_fh.write(json.dumps(rec) + '\n')
                kid += 1
            arch_counts[cubin_arch] += 1

    idx_fh.close()
    kern_fh.close()
    for fh in sass_fhs:
        fh.close()
    for fh in ptx_fhs:
        fh.close()
    for fh in src_fhs:
        fh.close()
    lm_kernels = lm_json.close()
    sm_kernels = sm_json.close()

    def _sz(path):
        try:
            return os.path.getsize(path)
        except OSError:
            return 0

    def _sidecar_provenance(path: str) -> dict:
        absolute = os.path.abspath(path)
        corpus_absolute = os.path.abspath(args.corpus)
        try:
            contained = os.path.commonpath((corpus_absolute, absolute)) \
                == corpus_absolute
        except ValueError:
            contained = False
        record = {
            'path': (os.path.relpath(absolute, corpus_absolute)
                     if contained else absolute),
        }
        try:
            value = os.lstat(absolute)
            if not contained or not stat.S_ISREG(value.st_mode):
                raise ValueError('not a regular sidecar inside corpus')
            digest = hashlib.sha256()
            flags = os.O_RDONLY | os.O_CLOEXEC | getattr(os, 'O_NOFOLLOW', 0)
            with os.fdopen(os.open(absolute, flags), 'rb') as stream:
                before = os.fstat(stream.fileno())
                for block in iter(lambda: stream.read(1 << 20), b''):
                    digest.update(block)
                after = os.fstat(stream.fileno())
            key = lambda item: (
                item.st_dev, item.st_ino, item.st_size,
                item.st_mtime_ns, item.st_ctime_ns,
            )
            if key(before) != key(after):
                raise ValueError('sidecar changed while hashing')
            record.update({
                'bytes': value.st_size,
                'sha256': digest.hexdigest(),
            })
        except (OSError, ValueError) as exc:
            record['provenance_error'] = str(exc)
        return record

    index_bytes = _sz(os.path.join(args.out, 'index.tsv'))
    sass_bytes = sum(_sz(os.path.join(sass_dir, f'{i:02d}.txt'))
                     for i in range(args.shards))
    ptx_bytes = sum(_sz(os.path.join(ptx_dir, f'{i:02d}.txt'))
                    for i in range(args.shards))
    src_bytes = sum(_sz(os.path.join(src_dir, f'{i:02d}.txt'))
                    for i in range(args.shards)) if want_src else 0
    synthetic_admission_passed = (
        synthetic_ptx_counts.get('candidate_kernels', 0)
        == synthetic_ptx_counts.get('attached_ptx_kernels', 0)
        and synthetic_ptx_counts.get('rejected_kernels', 0) == 0
    )
    meta = {
        'corpus': args.corpus,
        # Relocatable twin of the absolute stamp, for the viewer's member-relative resolution;
        # witnesses bind the absolute string, which is unchanged.
        'corpus_relative': os.path.relpath(
            os.path.abspath(args.corpus), os.path.abspath(args.out)),
        'cubins_total': len(cubins),
        'cubins_ok': ok,
        'cubins_failed': fail,
        'failed_cubins': failed_cubins,
        'cubins_empty': empty,
        'kernels': kid,
        'instructions': total_insts,
        'ptx_enabled': want_ptx,
        'embedded_ptx_available': HAVE_ELFTOOLS,
        'ptx_kernels': ptx_kernels,
        'linemap_kernels': lm_kernels,
        'synthetic_ptx': {
            'source': 'adjacent ptx_enumerator ptx_sass_map sidecars',
            'join': '<sanitized-generator>_k<map-row-index>',
            'admission': ('PTX: accepted=true, canonical snippet, exact '
                          'function/row identity and SASS+encoding binding; '
                          'linemap separately requires lineinfo_exact=true'),
            **{key: synthetic_ptx_counts.get(key, 0) for key in (
                'candidate_cubins', 'candidate_kernels',
                'attached_ptx_kernels', 'attached_linemap_kernels',
                'embedded_precedence_kernels',
                'sidecar_overrode_embedded_kernels', 'rejected_kernels',
                'sass_text_variants',
            )},
            'rejections': dict(sorted(synthetic_ptx_rejections.items())),
            'linemap_rejections': dict(
                sorted(synthetic_linemap_rejections.items())),
            'linemap_sources': dict(sorted(synthetic_linemap_sources.items())),
            'encoding_source_kernels': dict(
                sorted(synthetic_encoding_sources.items())),
            'admission_passed': synthetic_admission_passed,
            'allow_missing_escape': bool(args.allow_missing_synthetic_ptx),
            'sidecars': [
                _sidecar_provenance(path)
                for path in sorted(synthetic_ptx_sidecars)
            ],
        },
        'src_enabled': want_src,
        'src_root_map': [list(pair) for pair in src_root_map],
        'srcmap_kernels': sm_kernels,
        'shards': args.shards,
        'selected_arches': sorted(arches),
        'selected_sources': sorted(source_names),
        'select_manifests': list(args.select),
        'select_kernels_listed': len(select) if select is not None else None,
        'select_kernels_dropped': select_dropped if select is not None else None,
        'dedup': {
            'policy': args.dedup,
            'loss_contract': ('occurrence-preserving' if args.dedup == 'none'
                              else 'exact-content-set'),
            'cubins': cubin_dedup,
            'kernels': {
                'candidates': candidate_kernels,
                'retained': kid,
                'duplicates': duplicate_kernels,
                'duplicate_groups': len(duplicate_kernel_groups),
                'candidate_instructions': candidate_instructions,
                'retained_instructions': total_insts,
                'duplicate_instructions': duplicate_kernel_instructions,
                'duplicates_by_arch': dict(sorted(
                    duplicate_kernels_by_arch.items())),
            },
        },
        'vacuity': {**vacuity, 'kernels_indexed': kid},
        'redistributable_filter': bool(args.redistributable),
        'redistributable_keep_arr': bool(args.keep_arr),
        'redistributable_catalog_sha256': catalog_digest,
        'redistributable_excluded_sources': redistributable_excluded or None,
        'redistributable_renamed': redistributable_renamed or None,
        'nvdisasm': nvdisasm,
        'arch_cubins': dict(arch_counts.most_common()),
        'arch_kernels': dict(arch_kernels.most_common()),
        'index_bytes': index_bytes,
        'sass_blob_bytes': sass_bytes,
        'ptx_blob_bytes': ptx_bytes,
        'src_blob_bytes': src_bytes,
        'result_spool_bytes': max_spool_bytes,
        'result_spool_files': max_spool_files,
        'extract_workers': args.workers,
        'pack_workers': args.pack_workers,
        'pack_zstd_workers': args.pack_zstd_workers,
        'pack_level': args.pack_level,
        'pack_aux_level': args.pack_aux_level,
        'build_seconds': round(time.time() - t0, 1),
        'built_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    }
    with open(os.path.join(args.out, 'cubin_digests.json'), 'w') as fh:
        json.dump({
            '_meta': {
                'algo': 'sha256',
                'bytes': 'logical (decompressed) cubin bytes',
                'count': len(cubin_digests),
            },
            'digests': cubin_digests,
        }, fh, indent=1)
    with open(os.path.join(args.out, 'meta.json'), 'w') as fh:
        json.dump(meta, fh, indent=2)
    if (not synthetic_admission_passed
            and not args.allow_missing_synthetic_ptx):
        print(
            '\nERROR: synthetic PTX admission failed: '
            f'{synthetic_ptx_counts.get("attached_ptx_kernels", 0)}/'
            f'{synthetic_ptx_counts.get("candidate_kernels", 0)} candidate '
            'ptx_enumerator kernels attached; refusing to publish a '
            'silently SASS-only synthetic corpus index. See '
            'meta.json.synthetic_ptx.rejections (or use the narrowly scoped '
            '--allow-missing-synthetic-ptx audit escape).',
            file=sys.stderr,
        )
        return 1
    if fail and not args.allow_failed_cubins:
        print(
            f'\nERROR: nvdisasm failed for {fail} cubin(s); refusing to '
            'publish an incomplete index:',
            file=sys.stderr,
        )
        for path in failed_cubins:
            print(f'  {path}', file=sys.stderr)
        return 1
    if kid == 0 and not args.allow_empty_index:
        # Reachable with cubins > 0 (no kernels, or --select dropped all) after the blobs were
        # truncated: remove meta.json so consumers see no index rather than an empty one.
        refusal = {
            'refused': 'zero_kernels_indexed',
            'cubins_discovered': len(cubins),
            'cubins_ok': ok,
            'cubins_empty': empty,
            'select_kernels_dropped': select_dropped,
            'corpus_root': os.path.abspath(args.corpus),
            'out': os.path.abspath(args.out),
            'existing_index_at_out_before_this_run': existing,
            'meta': meta,
        }
        with open(os.path.join(args.out, 'REFUSED.json'), 'w') as fh:
            json.dump(refusal, fh, indent=1)
        try:
            os.unlink(os.path.join(args.out, 'meta.json'))
        except OSError:
            pass
        detail = [
            f'{len(cubins)} cubin(s) discovered under '
            f'{os.path.abspath(args.corpus)}; {ok} disassembled, {empty} held '
            f'no kernel, {select_dropped} kernel(s) dropped by --select',
            f'no meta.json written at {os.path.abspath(args.out)}; see '
            'REFUSED.json there',
        ]
        if existing['nonempty']:
            detail.append(
                'WARNING: that directory held a non-empty index before this '
                f'run (index.tsv {existing["index_tsv_bytes"]} B, '
                f'kernels.jsonl {existing["kernels_jsonl_bytes"]} B, blobs '
                f'{existing["blob_bytes"]} B) and the extraction pass has '
                'already truncated it')
        detail.append('pass --allow-empty-index if an empty index really is '
                      'the intended artifact')
        return _refuse('zero kernels indexed', detail)
    if args.pack:
        pack_times = pack_outputs(args)
        # meta.json is rewritten after packing; it is provenance-only and unhashed.
        meta['timings'] = {
            'extract_seconds': meta['build_seconds'],
            **pack_times,
            'total_seconds': round(time.time() - t0, 1),
        }
        with open(os.path.join(args.out, 'meta.json'), 'w') as fh:
            json.dump(meta, fh, indent=2)
    print(f'\nDONE in {meta["build_seconds"]}s: {kid} kernels, '
          f'{total_insts} instructions from {ok} cubins '
          f'(fail={fail}, empty={empty}).', file=sys.stderr)
    print(f'  index.tsv {index_bytes/1e6:.1f} MB · sass blobs '
          f'{sass_bytes/1e6:.1f} MB · ptx blobs {ptx_bytes/1e6:.1f} MB · '
          f'src blobs {src_bytes/1e6:.1f} MB · '
          f'linemap kernels {lm_kernels} · srcmap kernels {sm_kernels}',
          file=sys.stderr)
    print(f'  arch (cubins): {dict(arch_counts.most_common(8))}', file=sys.stderr)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
