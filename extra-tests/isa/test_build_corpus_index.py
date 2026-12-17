import importlib.util
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import threading
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor


class _ForklessExecutor(ThreadPoolExecutor):
    """ThreadPoolExecutor with ProcessPoolExecutor's signature."""
    # The production site names its start method (mp_context), which threads ignore.

    def __init__(self, max_workers=None, mp_context=None, **kw):
        super().__init__(max_workers=max_workers, **kw)

import pytest


ROOT = Path(__file__).resolve().parents[2] / "sass-isa"
ZSTD = shutil.which("zstd")
SPEC = importlib.util.spec_from_file_location(
    "build_corpus_index", ROOT / "tools" / "build_corpus_index.py"
)
indexer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(indexer)


def _stub_nvdisasm(path: Path, arches: tuple[str, ...]) -> Path:
    allowed = ",".join(f"'{arch}'" for arch in arches)
    path.write_text(
        "#!/bin/sh\n"
        'case "$1" in\n'
        "  --version) echo 'fake nvdisasm V99.1' ;;\n"
        f'  --help) echo "Allowed values: {allowed}" ;;\n'
        "  *) exit 9 ;;\n"
        "esac\n"
    )
    path.chmod(0o755)
    return path


def test_repeatable_csv_selectors_are_exact_and_canonical():
    assert indexer.parse_arches(
        ["sm_100a,sm_103a", "sm_120a", "sm_100a"]
    ) == frozenset({"sm_100a", "sm_103a", "sm_120a"})
    assert indexer.parse_source_names(
        ["cuda_samples,curated_selfcontained", "cuda_samples"]
    ) == frozenset({"cuda_samples", "curated_selfcontained"})

    for value in ("100a", "SM100A", "sm_*", "../sm_100a", "sm_100a/"):
        with pytest.raises(ValueError, match="--arch"):
            indexer.parse_arches([value])
    for value in ("", "CUDA_samples", "cuda-*", "../private", "cuda/samples"):
        with pytest.raises(ValueError, match="--source-name"):
            indexer.parse_source_names([value])


@pytest.mark.parametrize(
    ("size", "expected"), ((100 << 20, 100), (2 << 30, 300))
)
def test_nvdisasm_timeout_scales_with_cubin_size(monkeypatch, tmp_path, size,
                                                 expected):
    """The size-scaled deadline must reach the layer that spawns the child."""
    # Pinned below the wrapper's front door: a decode that dropped the timeout lets
    # one degenerate cubin pin an index worker forever.
    cubin = tmp_path / "large.cubin"
    cubin.write_bytes(b"\x00" * 16)
    observed = {}

    def run(_path, *_flags, timeout=None, **_kwargs):
        observed["timeout"] = timeout
        return indexer.nvd.Outcome("")

    monkeypatch.setattr(indexer.os.path, "getsize", lambda _path: size)
    monkeypatch.setattr(indexer.nvd, "disasm", run)

    assert indexer._nvdisasm(str(cubin), "nvdisasm") == ""
    assert observed["timeout"] == expected


def test_slot_admission_timeout_is_retried_then_refused(monkeypatch, tmp_path):
    """A busy host is no verdict about the cubin: never drop it silently."""
    cubin = tmp_path / "small.cubin"
    cubin.write_bytes(b"\x00" * 16)
    calls = []

    def run(_path, *_flags, timeout=None, **_kwargs):
        calls.append(timeout)
        if len(calls) == 1 or refuse:
            return indexer.nvd.Outcome(None, "admission-timeout")
        return indexer.nvd.Outcome("sass")

    monkeypatch.setattr(indexer.nvd, "disasm", run)
    refuse = False
    assert indexer._nvdisasm(str(cubin), "nvdisasm") == "sass"
    assert len(calls) == 2
    calls.clear()
    refuse = True
    with pytest.raises(RuntimeError, match="slot admission timed out twice"):
        indexer._nvdisasm(str(cubin), "nvdisasm", src=True)
    assert len(calls) == 2          # no -gi -> -c fallback on a busy host


def test_main_fails_closed_and_records_failed_cubin(tmp_path, monkeypatch):
    corpus = tmp_path / "cubins"
    cubin = corpus / "source" / "sm_75" / "broken.cubin"
    cubin.parent.mkdir(parents=True)
    cubin.write_bytes(b"not a cubin")
    tool = _stub_nvdisasm(tmp_path / "nvdisasm", ("SM75",))
    output = tmp_path / "index"
    monkeypatch.setattr(indexer, "ProcessPoolExecutor", _ForklessExecutor)
    monkeypatch.setattr(
        indexer.sys,
        "argv",
        [
            "build_corpus_index.py",
            "--corpus",
            str(corpus),
            "--out",
            str(output),
            "--arch",
            "sm_75",
            "--nvdisasm",
            str(tool),
            "--workers",
            "1",
            "--no-ptx",
        ],
    )

    assert indexer.main() == 1
    meta = json.loads((output / "meta.json").read_text())
    assert meta["cubins_failed"] == 1
    assert meta["failed_cubins"] == ["source/sm_75/broken.cubin"]
    digests = json.loads(
        (output / "cubin_digests.json").read_text())["digests"]
    assert "source/sm_75/broken.cubin" in digests
    assert all(len(value) == 64 for value in digests.values())


def test_main_strong_dedup_is_default_and_none_preserves_occurrences(
        tmp_path, monkeypatch):
    corpus = tmp_path / "cubins"
    arch_dir = corpus / "source" / "sm_75"
    arch_dir.mkdir(parents=True)
    (arch_dir / "first.cubin").write_bytes(b"first ELF")
    (arch_dir / "second.cubin").write_bytes(b"second ELF")
    tool = _stub_nvdisasm(tmp_path / "nvdisasm", ("SM75",))
    disassembly = "\n".join([
        ".target sm_75",
        '.section .text.same_kernel, "ax", @progbits',
        "/*0000*/ MOV R0, R1;",
        "/*0010*/ EXIT;",
    ])
    monkeypatch.setattr(indexer, "ProcessPoolExecutor", _ForklessExecutor)
    monkeypatch.setattr(
        indexer, "_nvdisasm", lambda *_args, **_kwargs: disassembly
    )

    def run(output: Path, *extra: str) -> dict:
        monkeypatch.setattr(indexer.sys, "argv", [
            "build_corpus_index.py", "--corpus", str(corpus),
            "--out", str(output), "--arch", "sm_75", "--nvdisasm",
            str(tool), "--workers", "1", "--shards", "1", "--no-ptx",
            *extra,
        ])
        assert indexer.main() == 0
        return json.loads((output / "meta.json").read_text())

    strong = run(tmp_path / "strong")
    assert strong["kernels"] == 1
    assert strong["instructions"] == 2
    assert strong["dedup"]["policy"] == "kernel"
    assert strong["dedup"]["loss_contract"] == "exact-content-set"
    assert strong["dedup"]["cubins"]["duplicates"] == 0
    assert strong["dedup"]["kernels"] == {
        "candidates": 2,
        "retained": 1,
        "duplicates": 1,
        "duplicate_groups": 1,
        "candidate_instructions": 4,
        "retained_instructions": 2,
        "duplicate_instructions": 2,
        "duplicates_by_arch": {"sm_75": 1},
    }

    occurrences = run(tmp_path / "occurrences", "--dedup", "none")
    assert occurrences["kernels"] == 2
    assert occurrences["instructions"] == 4
    assert occurrences["dedup"]["loss_contract"] == "occurrence-preserving"


def test_worker_keeps_selected_accelerated_arch(tmp_path, monkeypatch):
    disassembly = """.target sm_100
.section .text.kernel, \"ax\", @progbits
/*0000*/ EXIT;
"""
    monkeypatch.setattr(indexer, "_nvdisasm", lambda *_args, **_kwargs: disassembly)
    cubin = tmp_path / "kernel.cubin"
    cubin.write_bytes(b"cubin")

    _path, _digest, payload = indexer.worker(
        (
            str(cubin),
            "source/sm_100a/kernel.cubin",
            "sm_100a",
            False,
            False,
            "nvdisasm",
        )
    )
    assert [kernel["arch"] for kernel in payload["kernels"]] == ["sm_100a"]

    wrong_target = disassembly.replace("sm_100", "sm_120")
    monkeypatch.setattr(indexer, "_nvdisasm", lambda *_args, **_kwargs: wrong_target)
    _path, _digest, payload = indexer.worker(
        (
            str(cubin),
            "source/sm_100a/kernel.cubin",
            "sm_100a",
            False,
            False,
            "nvdisasm",
        )
    )
    assert payload is None


def test_src_root_map_reads_moved_sources_under_their_line_info_names(tmp_path, monkeypatch):
    # The line info names the work folder the corpus was built in, and the sources were
    # fetched again into another one.
    old = tmp_path / "gone" / "work"
    new = tmp_path / "fetched"
    (new / "sources" / "lib").mkdir(parents=True)
    (new / "sources" / "lib" / "k.cu").write_text("".join(f"line {n}\n" for n in range(1, 31)))
    named = f"{old}/sources/lib/k.cu"
    disassembly = "\n".join([
        ".target sm_100",
        '.section .text.kernel, "ax", @progbits',
        f'//## File "{named}", line 15',
        "/*0000*/ EXIT ; /* 0x000000000000794d */",
        "/* 0x000fea0003800000 */",
    ])
    monkeypatch.setattr(indexer, "_nvdisasm", lambda *_args, **_kwargs: disassembly)
    cubin = tmp_path / "kernel.cubin"
    cubin.write_bytes(b"cubin")

    def srctext(root_map):
        _path, _digest, payload = indexer.worker((
            str(cubin), "lib/sm_100a/kernel.cubin", "sm_100a", False, True, "nvdisasm", 40, None,
            root_map,
        ))
        return payload["kernels"][0]["srctext"]

    assert srctext(()) == {}
    text = srctext(indexer.parse_src_root_map([f"{old}={new}"]))
    assert list(text) == [named]
    assert text[named]["5"] == "line 5" and text[named]["25"] == "line 25"
    assert "4" not in text[named] and "26" not in text[named]


def test_parse_src_root_map_puts_the_longest_folder_first_and_refuses_bad_values(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    pairs = indexer.parse_src_root_map([f"/x={a}", f"/x/y/={b}"])
    assert pairs == (("/x/y", str(b)), ("/x", str(a)))
    assert indexer.remap_src_path("/x/y/z.cu", pairs) == f"{b}/z.cu"
    assert indexer.remap_src_path("/x/yz.cu", pairs) == f"{a}/yz.cu"
    assert indexer.remap_src_path("/xy/z.cu", pairs) == "/xy/z.cu"
    # Line info may write // , /./ or .. (nvcc copies its include paths): the match uses the normal form.
    assert indexer.remap_src_path("/x/./y//z.cu", pairs) == f"{b}/z.cu"
    assert indexer.remap_src_path("/x/y/../w.cu", pairs) == f"{a}/w.cu"
    assert indexer.remap_src_path("/x/../etc/k.h", pairs) == "/x/../etc/k.h"
    for bad in (["/x"], [f"x={a}"], ["/x=b"], [f"/={a}"], [f"/x={tmp_path / 'missing'}"],
                [f"/x={a}", f"/x/={b}"]):
        with pytest.raises(ValueError):
            indexer.parse_src_root_map(bad)


@pytest.mark.skipif(ZSTD is None, reason="zstd CLI unavailable")
def test_compressed_discovery_worker_and_logical_provenance(tmp_path, monkeypatch):
    corpus = tmp_path / "cubins"
    raw = corpus / "source" / "sm_100a" / "kernel.cubin"
    compressed = Path(f"{raw}.zst")
    raw.parent.mkdir(parents=True)
    raw.write_bytes(b"logical cubin")
    subprocess.run(
        [ZSTD, "-q", "-3", "--check", "-f", raw, "-o", compressed],
        check=True,
    )
    raw.unlink()

    assert indexer.discover_cubins(str(corpus)) == [str(compressed)]
    observed = {}

    def disassemble(path, *_args, **_kwargs):
        observed["path"] = Path(path)
        assert observed["path"].read_bytes() == b"logical cubin"
        return '.target sm_100\n.section .text.kernel, "ax", @progbits\n/*0000*/ EXIT;\n'

    monkeypatch.setattr(indexer, "_nvdisasm", disassemble)
    relpath, digest, payload = indexer.worker(
        (str(compressed), "source/sm_100a/kernel.cubin", "sm_100a", False,
         False, "nvdisasm")
    )
    assert relpath == "source/sm_100a/kernel.cubin"
    assert digest == hashlib.sha256(b"logical cubin").hexdigest()
    assert payload["kernels"][0]["arch"] == "sm_100a"
    assert not observed["path"].exists()


def test_compressed_discovery_rejects_dual_and_symlink_storage(tmp_path):
    raw = tmp_path / "kernel.cubin"
    compressed = Path(f"{raw}.zst")
    raw.write_bytes(b"raw")
    compressed.write_bytes(b"zstd")
    with pytest.raises(RuntimeError, match="dual raw/zstd"):
        indexer.discover_cubins(str(tmp_path))

    raw.unlink()
    compressed.unlink()
    compressed.symlink_to(tmp_path / "missing")
    with pytest.raises(RuntimeError, match="non-symlink"):
        indexer.discover_cubins(str(tmp_path))


def test_discovery_selects_exact_sources_and_arches(tmp_path):
    corpus = tmp_path / "cubins"
    wanted = {
        corpus / "cuda_samples" / "sm_100a" / "a.cubin",
        corpus / "cuda_samples" / "sm_120a" / "nested" / "b.cubin",
    }
    excluded = {
        corpus / "cuda_samples" / "sm_103a" / "wrong_arch.cubin",
        corpus / "cuda_samples" / "sm_100a" /
        ".generator-materialized-stale" / "temporary.cubin",
        corpus / "cuda_samples_extra" / "sm_100a" / "wrong_source.cubin",
        corpus / "fp4_sm120" / "sm_103a" / "source_name_is_not_arch.cubin",
    }
    for path in wanted | excluded:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"cubin")
    (corpus / "cuda_samples" / "sm_100a" / "not-a-cubin.txt").write_text("x")
    (corpus / "cuda_samples" / "sm_100a" / "directory.cubin").mkdir()

    found = indexer.discover_cubins(
        str(corpus),
        frozenset({"sm_100a", "sm_120a"}),
        frozenset({"cuda_samples"}),
    )
    assert found == sorted(map(str, wanted))


@pytest.mark.skipif(ZSTD is None, reason="zstd CLI unavailable")
def test_cubin_dedup_uses_logical_bytes_and_arch_scope(tmp_path):
    corpus = tmp_path / "cubins"
    same_100 = corpus / "one" / "sm_100a" / "same.cubin"
    compressed_100 = corpus / "two" / "sm_100a" / "same-copy.cubin.zst"
    same_90 = corpus / "one" / "sm_90a" / "same.cubin"
    different_100 = corpus / "one" / "sm_100a" / "different.cubin"
    for path in (same_100, compressed_100, same_90, different_100):
        path.parent.mkdir(parents=True, exist_ok=True)
    same_100.write_bytes(b"same logical ELF")
    same_90.write_bytes(b"same logical ELF")
    different_100.write_bytes(b"different ELF")
    raw_copy = tmp_path / "copy.cubin"
    raw_copy.write_bytes(b"same logical ELF")
    subprocess.run(
        [ZSTD, "-q", "-3", "--check", "-f", raw_copy, "-o", compressed_100],
        check=True,
    )

    kept, stats = indexer.deduplicate_cubins([
        str(same_100), str(compressed_100), str(same_90), str(different_100)
    ])

    assert kept == [str(same_100), str(same_90), str(different_100)]
    assert stats["candidates"] == 4
    assert stats["retained"] == 3
    assert stats["duplicates"] == stats["duplicate_groups"] == 1
    assert stats["duplicates_by_arch"] == {"sm_100a": 1}

    scoped, scoped_stats = indexer.deduplicate_cubins(
        [str(same_100), str(compressed_100)],
        lambda path: indexer.CS.logical_cubin_path(path).name,
    )
    assert scoped == [str(same_100), str(compressed_100)]
    assert scoped_stats["duplicates"] == 0


def test_kernel_sequence_identity_ignores_relocation_but_not_arch_or_text():
    base = [(0, "MOV R0, R1"), (16, "EXIT")]
    relocated = [(0x120, "MOV R0, R1"), (0x130, "EXIT")]

    assert indexer._kernel_sequence_digest("sm_100a", base) == \
        indexer._kernel_sequence_digest("sm_100a", relocated)
    assert indexer._kernel_sequence_digest("sm_100a", base) != \
        indexer._kernel_sequence_digest("sm_90a", base)
    assert indexer._kernel_sequence_digest("sm_100a", base) != \
        indexer._kernel_sequence_digest(
            "sm_100a", [(0, "MOV R0, R2"), (16, "EXIT")]
        )


def test_single_arch_keeps_legacy_all_source_selection(tmp_path):
    corpus = tmp_path / "cubins"
    expected = []
    for source in ("first", "second"):
        path = corpus / source / "sm_100a" / f"{source}.sm100a.cubin"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"cubin")
        expected.append(str(path))
    other = corpus / "first" / "sm_103a" / "other.cubin"
    other.parent.mkdir(parents=True)
    other.write_bytes(b"cubin")

    arches = indexer.parse_arches(["sm_100a"])
    assert indexer.discover_cubins(str(corpus), arches) == sorted(expected)
    assert indexer.arch_from_path(
        "/cubins/fp4_sm120/sm_100a/kernel.cubin"
    ) == "sm_100a"

    alias = tmp_path / "cubins-alias"
    alias.symlink_to(corpus, target_is_directory=True)
    assert indexer.discover_cubins(str(alias), arches) == []


def test_nvdisasm_is_resolved_validated_and_identified(tmp_path):
    tool = _stub_nvdisasm(tmp_path / "nvdisasm", ("SM75", "SM100a"))

    identity = indexer.inspect_nvdisasm(str(tool), frozenset({"sm_100a"}))

    assert identity["path"] == str(tool.resolve())
    assert identity["version"] == "fake nvdisasm V99.1"
    assert identity["supported_arches"] == ["sm100a", "sm75"]
    assert len(identity["sha256"]) == 64


def test_ordered_spooled_map_preserves_order_and_cleans_spool(tmp_path):
    spool = tmp_path / "spool"
    spool.mkdir()
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(indexer.ordered_spooled_map(
            executor,
            lambda x: x * 2,
            range(20),
            4,
            spool_dir=str(spool),
            max_spool_files=16,
            max_spool_bytes=1 << 20,
        ))
    assert results == list(range(0, 40, 2))
    assert list(spool.iterdir()) == []


def test_ordered_spooled_map_raises_at_input_position(tmp_path):
    def fail_on_two(value):
        if value == 2:
            raise RuntimeError("two")
        return value

    spool = tmp_path / "spool"
    spool.mkdir()
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = indexer.ordered_spooled_map(
            executor,
            fail_on_two,
            range(8),
            4,
            spool_dir=str(spool),
            max_spool_files=16,
            max_spool_bytes=1 << 20,
        )
        assert next(results) == 0
        assert next(results) == 1
        with pytest.raises(RuntimeError, match="two"):
            next(results)
    assert list(spool.iterdir()) == []


def test_ordered_spooled_map_refills_behind_slow_head(tmp_path):
    """Work keeps being submitted while a slow ordered head is still running."""

    advanced = threading.Event()
    later_started = []
    lock = threading.Lock()

    def slow_head(value):
        if value == 0:
            if not advanced.wait(2):
                raise RuntimeError("worker pool starved behind ordered head")
        else:
            with lock:
                later_started.append(value)
                if len(later_started) >= 4:
                    advanced.set()
        return value

    spool = tmp_path / "spool"
    spool.mkdir()
    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(indexer.ordered_spooled_map(
            executor,
            slow_head,
            range(8),
            2,
            spool_dir=str(spool),
            max_spool_files=8,
            max_spool_bytes=1 << 20,
        ))

    assert results == list(range(8))
    assert later_started[:4] == [1, 2, 3, 4]
    assert list(spool.iterdir()) == []


def test_ordered_spooled_map_enforces_per_result_limit(tmp_path):
    spool = tmp_path / "spool"
    spool.mkdir()
    with ThreadPoolExecutor(max_workers=1) as executor:
        results = indexer.ordered_spooled_map(
            executor,
            lambda _value: b"x" * 4096,
            [0],
            1,
            spool_dir=str(spool),
            max_spool_files=1,
            max_spool_bytes=128,
        )
        with pytest.raises(ValueError, match="spool item limit"):
            next(results)
    assert list(spool.iterdir()) == []


def test_sharded_json_objects_streams_legacy_bytes(tmp_path):
    writer = indexer.ShardedJsonObjects(str(tmp_path), 3)
    values = {
        "0": {0: 12, 16: 13},
        "3": {4: ["source.cu", 7]},
    }

    for key, value in values.items():
        writer.add(1, key, value)

    assert writer.close() == len(values)
    assert (tmp_path / "01.json").read_text() == json.dumps(values)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["01.json"]


def test_nvdisasm_preflight_rejects_missing_or_incompatible_tool(tmp_path):
    with pytest.raises(ValueError, match="executable not found"):
        indexer.inspect_nvdisasm(str(tmp_path / "missing"), frozenset({"sm_75"}))

    tool = _stub_nvdisasm(tmp_path / "old-nvdisasm", ("SM75", "SM90a"))
    with pytest.raises(ValueError, match="does not support: sm100a"):
        indexer.inspect_nvdisasm(str(tool), frozenset({"sm_100a"}))


def test_nvdisasm_exact_path_reaches_decode(tmp_path):
    """The operator's --nvdisasm choice is the binary that runs, with the exact flags."""
    # Pinned against a real child: a wrapper that resolved its own binary from
    # $NVDISASM or $PATH would silently answer with a different disassembler.
    recorder = tmp_path / "nvdisasm"
    recorder.write_text('#!/bin/sh\necho "ran $0 $1 $2"\n')
    recorder.chmod(0o755)
    cubin = tmp_path / "sample.cubin"
    cubin.write_bytes(b"\x00" * 16)

    assert indexer._nvdisasm(str(cubin), str(recorder)) == \
        f"ran {recorder} -c -hex\n"


def test_disasm_preserves_an_unnamed_instruction_and_its_source():
    text = "\n".join([
        ".target sm_100a",
        '.section .text.kern, "ax", @progbits',
        '//## File "kern.ptx", line 7',
        "/*0000*/ ULEA UR4, UR5, UR4, 0x18 ; /* 0x0000000405047291 */",
        "/* 0x001fd2000f8ec0ff */",
        '//## File "kern.ptx", line 9',
        "/* 0x00000004ff05783b */",
        "/* 0x000e640008009000 */",
        '//## File "kern.ptx", line 10',
        "/*0020*/ EXIT ; /* 0x000000000000794d */",
        "/* 0x000fea0003800000 */",
    ])
    arch, sass, src = indexer.disasm_sass_and_src_by_func(text)
    assert arch == "sm_100a"
    assert sass == {"kern": [
        (0, "ULEA UR4, UR5, UR4, 0x18"),
        (0x10, "__UNKNOWN_INSTRUCTION "
               "0x000e64000800900000000004ff05783b"),
        (0x20, "EXIT"),
    ]}
    assert src == {"kern": {
        0: ["kern.ptx", 7],
        0x10: ["kern.ptx", 9],
        0x20: ["kern.ptx", 10],
    }}


def _enc(value: int) -> str:
    return f"{value:032x}"


def test_legacy_enumerator_row_reconstructs_exact_filtered_sequence():
    actual = [
        (0x00, "LDC R1, c[0x0][0x37c]"),
        (0x10, "IADD3 R2, R3, R4, RZ"),
        (0x20, "ST.E desc[UR4][R2.64], RZ"),
        (0x30, "EXIT"),
    ]
    encodings = {addr: _enc(i + 1) for i, (addr, _asm) in enumerate(actual)}
    row = {
        "accepted": True,
        "lineinfo_exact": True,
        "ptx": ".reg .b32 out;; add.u32 out, 1, 2;",
        "sass_full": actual[1][1],
        "sass_bytes_hex": encodings[0x10],
        "sass_seq": [{
            "asm": actual[1][1],
            "bytes_hex": encodings[0x10],
            "ptx_line": 2,
        }],
    }

    value, error = indexer._sidecar_row_ptx_linemap(row, actual, encodings)

    assert error is None
    assert value == {
        "ptx": ".reg .b32 out;\nadd.u32 out, 1, 2;",
        "linemap": {0x10: 2},
        "linemap_rejection": None,
        "linemap_source": "legacy_sass_seq_reconstruction",
        "sass_text_variants": 0,
    }

    stale = dict(row)
    stale["sass_seq"] = [dict(row["sass_seq"][0], bytes_hex=_enc(99))]
    assert indexer._sidecar_row_ptx_linemap(
        stale, actual, encodings
    )[1] == "row_representative_not_in_sequence"

    inexact = dict(row, lineinfo_exact=False)
    value, error = indexer._sidecar_row_ptx_linemap(
        inexact, actual, encodings
    )
    assert error is None and value["ptx"]
    assert value["linemap"] is None
    assert value["linemap_rejection"] == "row_lineinfo_not_exact"


# ptx_gen_ptx95.py's _SASS_KEEP: a ptx95 probe keeps every constant load but the c[0x0][0x...] ones.
_PTX95_SASS_KEEP = r"^LDCU?(?:\.\S+)?\s+\S+,\s*c\[(?!0x0\]\[0x)"


def test_legacy_enumerator_keeps_the_constant_loads_a_probe_names():
    """A ptx95 locality probe (CUDA 13.5): the enumerator's full_sequence keeps the constant loads
    the row's ptx_meta.sass_keep matches, the locality-table load and a c[0x3] bank read here, and
    drops the other LDC/LDCU, so the projection keeps them too."""
    actual = [
        (0x00, "LDC R1, c[0x0][0x37c]"),
        (0x10, "S2R R5, SR_VIRTID"),
        (0x20, "LOP3.LUT R3, R5, 0x7f, RZ, 0xc0, !PT"),
        (0x30, "LDC.U8 R3, c[0x0][R3+0x40]"),
        (0x40, "LDCU UR6, c[0x3][0x0]"),
        (0x50, "LDCU.64 UR4, c[0x0][0x358]"),
        (0x60, "LDC.64 R2, c[0x0][0x380]"),
        (0x70, "ST.E desc[UR4][R2.64], R3"),
        (0x80, "EXIT"),
    ]
    encodings = {addr: _enc(i + 1) for i, (addr, _asm) in enumerate(actual)}
    kept = (0x10, 0x20, 0x30, 0x40, 0x70)
    asm = dict(actual)
    row = {
        "accepted": True,
        "lineinfo_exact": True,
        "ptx": "mov.u32 out, %locality_domain_id;",
        "ptx_meta": {"family": "ptx95", "sass_keep": _PTX95_SASS_KEEP},
        "sass_full": asm[0x10],
        "sass_bytes_hex": encodings[0x10],
        "sass_seq": [{"asm": asm[a], "bytes_hex": encodings[a],
                      **({"ptx_line": 1} if a != 0x70 else {})} for a in kept],
    }

    value, error = indexer._sidecar_row_ptx_linemap(row, actual, encodings)

    assert error is None
    assert value["linemap"] == {0x10: 1, 0x20: 1, 0x30: 1, 0x40: 1}

    # Without the probe's rule the projection drops both loads and no longer matches the row.
    plain = dict(row, ptx_meta={"family": "ptx95"})
    assert indexer._sidecar_row_ptx_linemap(
        plain, actual, encodings)[1] == "sass_sequence_length_mismatch"
    # every way re can fail to compile, including OverflowError and RecursionError
    for bad in ("(", 7, "a{4294967296}", "(" * 2000 + ")" * 2000):
        broken = dict(row, ptx_meta={"sass_keep": bad})
        assert indexer._sidecar_row_ptx_linemap(
            broken, actual, encodings)[1] == "row_malformed_sass_keep"


def test_legacy_enumerator_reproduces_cap_swap_and_truncation():
    actual = [(i * 16, f"IADD3 R{i}, R{i}, 0x1, RZ") for i in range(40)]
    encodings = {addr: _enc(i + 1) for i, (addr, _asm) in enumerate(actual)}
    representative_index = 35
    selected = list(range(31)) + [representative_index]
    row = {
        "accepted": True,
        "lineinfo_exact": True,
        "ptx": "add.u32 out, a, b;",
        "sass_full": actual[representative_index][1],
        "sass_bytes_hex": encodings[actual[representative_index][0]],
        "sass_seq": [
            {
                "asm": actual[i][1],
                "bytes_hex": encodings[actual[i][0]],
                **({"ptx_line": 1} if i == representative_index else {}),
            }
            for i in selected
        ],
        "sass_seq_truncated": 8,
    }

    value, error = indexer._sidecar_row_ptx_linemap(row, actual, encodings)

    assert error is None
    assert value["linemap"] == {representative_index * 16: 1}


def test_legacy_enumerator_keeps_byte_identical_branch_decoder_variant():
    actual = [
        (0x00, "MOV R0, 0x1"),
        (0x10, "EXIT"),
        (0x20, "BRA `(.L_x_0)"),
        (0x30, "NOP"),
        (0x40, "NOP"),
    ]
    encodings = {addr: _enc(i + 1) for i, (addr, _asm) in enumerate(actual)}
    row = {
        "accepted": True,
        "lineinfo_exact": False,
        "ptx": "bra LFWD;; LFWD:",
        # cuobjdump renders the byte-identical branch as an absolute target.
        "sass_full": "BRA 0x20",
        "sass_bytes_hex": encodings[0x20],
        "sass_seq": [
            {"asm": "MOV R0, 0x1", "bytes_hex": encodings[0x00]},
            {"asm": "EXIT", "bytes_hex": encodings[0x10]},
            {"asm": "BRA 0x20", "bytes_hex": encodings[0x20]},
        ],
    }

    value, error = indexer._sidecar_row_ptx_linemap(row, actual, encodings)

    assert error is None
    assert value["ptx"] == "bra LFWD;\nLFWD:"
    assert value["linemap"] is None
    assert value["sass_text_variants"] == 1


def test_uncapped_exact_map_precedes_legacy_sequence_and_checks_bytes():
    actual = [
        (0x00, "LDC R1, c[0x0][0x37c]"),
        (0x10, "IADD3 R2, R3, R4, RZ"),
        (0x20, "EXIT"),
    ]
    encodings = {addr: _enc(i + 10) for i, (addr, _asm) in enumerate(actual)}
    row = {
        "accepted": True,
        "lineinfo_exact": True,
        "ptx": ".reg .b32 out;; add.u32 out, 1, 2;",
        "sass_full": actual[1][1],
        "sass_bytes_hex": encodings[0x10],
        # The compatibility sequence filters LDC. The exact map keeps its raw index
        # and so provides attribution sass_seq cannot represent.
        "sass_seq": [{
            "asm": actual[1][1], "bytes_hex": encodings[0x10],
        }],
        "ptx_sass_map": [
            {"sass_index": 0, "bytes_hex": encodings[0x00], "ptx_line": 1},
            {"sass_index": 1, "bytes_hex": encodings[0x10], "ptx_line": 2},
        ],
    }

    value, error = indexer._sidecar_row_ptx_linemap(row, actual, encodings)

    assert error is None
    assert value["linemap"] == {0x00: 1, 0x10: 2}
    assert value["linemap_source"] == "uncapped_ptx_sass_map"

    stale = dict(row)
    stale["ptx_sass_map"] = [
        dict(row["ptx_sass_map"][0], bytes_hex=_enc(99)),
        row["ptx_sass_map"][1],
    ]
    assert indexer._sidecar_row_ptx_linemap(
        stale, actual, encodings
    )[1] == "exact_map_bytes_mismatch"


def test_synthetic_sidecar_family_sanitization_subfiles_and_collision(tmp_path):
    cubin = tmp_path / "cvt_matrix.00012.03.cubin"
    cubin.write_bytes(b"cubin")
    function = "cvt_matrix_k0"
    actual = [(0, "IADD3 R2, R3, R4, RZ")]
    encodings = {0: _enc(1)}
    row = {
        "accepted": True,
        "lineinfo_exact": True,
        "ptx": "add.u32 out, a, b;",
        "sass_full": actual[0][1],
        "sass_bytes_hex": encodings[0],
        "sass_seq": [{
            "asm": actual[0][1], "bytes_hex": encodings[0], "ptx_line": 1,
        }],
    }
    (tmp_path / "ptx_sass_map.cvt.matrix.sm_107a.json").write_text(
        json.dumps({"arch": "sm_107a", "generator": "cvt.matrix", "rows": [row]})
    )

    attached, diagnostics = indexer._synthetic_ptx_for_cubin(
        str(cubin), "sm_107a", {function: actual}, {function: encodings}, False
    )
    assert attached[function]["ptx"] == "add.u32 out, a, b;"
    assert diagnostics["attached_ptx_kernels"] == 1

    # Both generator spellings sanitize to cvt_matrix: ambiguity must reject,
    # never pick whichever directory entry happens to appear first.
    (tmp_path / "ptx_sass_map.cvt_matrix.sm_107a.json").write_text(
        json.dumps({"arch": "sm_107a", "generator": "cvt_matrix", "rows": [row]})
    )
    attached, diagnostics = indexer._synthetic_ptx_for_cubin(
        str(cubin), "sm_107a", {function: actual}, {function: encodings}, False
    )
    assert attached == {}
    assert diagnostics["rejections"] == {"sidecar_collision": 1}


def _run_synthetic_main(tmp_path, monkeypatch, *, with_map, allow_missing=False, extra=(),
                        more_sources=()):
    corpus = tmp_path / "cubins"
    source = corpus / "ptx_enumerator" / "sm_107a"
    source.mkdir(parents=True)
    for name in more_sources:           # source folders with nothing in them
        (corpus / name).mkdir()
    (source / "probe.00000.00.cubin").write_bytes(b"cubin")
    encoding = _enc(7)
    low, high = encoding[:16], encoding[16:]
    disassembly = "\n".join([
        ".target sm_107a",
        '.section .text.probe_k0, "ax", @progbits',
        f"/*0000*/ IADD3 R2, R3, R4, RZ ; /* 0x{low} */",
        f"/* 0x{high} */",
    ])
    if with_map:
        row = {
            "accepted": True,
            "lineinfo_exact": True,
            "ptx": "add.u32 out, a, b;",
            "sass_full": "IADD3 R2, R3, R4, RZ",
            "sass_bytes_hex": encoding,
            "sass_seq": [{
                "asm": "IADD3 R2, R3, R4, RZ",
                "bytes_hex": encoding,
                "ptx_line": 1,
            }],
        }
        (source / "ptx_sass_map.probe.sm_107a.json").write_text(json.dumps({
            "arch": "sm_107a", "generator": "probe", "rows": [row],
        }))
    tool = _stub_nvdisasm(tmp_path / "nvdisasm", ("SM107a",))
    output = tmp_path / "index"
    monkeypatch.setattr(indexer, "ProcessPoolExecutor", _ForklessExecutor)
    monkeypatch.setattr(indexer, "HAVE_ELFTOOLS", False)
    monkeypatch.setattr(indexer.sys.modules["corpus_disasm"], "HAVE_ELFTOOLS", False)
    monkeypatch.setattr(
        indexer, "_nvdisasm", lambda *_args, **_kwargs: disassembly
    )
    argv = [
        "build_corpus_index.py", "--corpus", str(corpus), "--out", str(output),
        "--arch", "sm_107a", "--nvdisasm", str(tool), "--workers", "1",
        "--shards", "1",
    ]
    if allow_missing:
        argv.append("--allow-missing-synthetic-ptx")
    argv += list(extra)
    monkeypatch.setattr(indexer.sys, "argv", argv)
    return indexer.main(), output


def test_main_publishes_per_kernel_synthetic_ptx_and_census(tmp_path, monkeypatch):
    result, output = _run_synthetic_main(
        tmp_path, monkeypatch, with_map=True
    )

    assert result == 0
    record = json.loads((output / "kernels.jsonl").read_text())
    assert record["p_len"] > 0 and record["has_linemap"] is True
    assert "add.u32 out, a, b;" in (output / "ptx/00.txt").read_text()
    assert json.loads((output / "linemap/00.json").read_text()) == {
        "0": {"0": 1}
    }
    meta = json.loads((output / "meta.json").read_text())
    assert meta["synthetic_ptx"]["admission_passed"] is True
    assert meta["synthetic_ptx"]["attached_ptx_kernels"] == 1
    assert meta["synthetic_ptx"]["sidecars"][0]["sha256"]


def test_main_fails_closed_when_synthetic_ptx_sidecar_is_missing(
        tmp_path, monkeypatch):
    result, output = _run_synthetic_main(
        tmp_path, monkeypatch, with_map=False
    )

    assert result == 1
    meta = json.loads((output / "meta.json").read_text())
    assert meta["synthetic_ptx"]["admission_passed"] is False
    assert meta["synthetic_ptx"]["rejections"] == {"sidecar_missing": 1}


def test_missing_synthetic_ptx_escape_is_explicit_and_censused(
        tmp_path, monkeypatch):
    result, output = _run_synthetic_main(
        tmp_path, monkeypatch, with_map=False, allow_missing=True
    )

    assert result == 0
    meta = json.loads((output / "meta.json").read_text())["synthetic_ptx"]
    assert meta["admission_passed"] is False
    assert meta["allow_missing_escape"] is True


def test_main_redistributable_names_every_dropped_source_and_the_catalog_that_decided(
        tmp_path, monkeypatch, capsys):
    """Only the source whose verdict is true is indexed. The log names an old EULA name and a name
    the catalog does not know, each with why, and meta.json records them, the old name it applied,
    the switch and the catalog that decided."""
    root = _fake_catalog(tmp_path)
    (root / "sources" / "probes.toml").write_text(
        '[[source]]\nname = "ptx_enumerator"\nlicense = "MIT"\n'
        'redistributable = { source = true, sass = true }\n')
    monkeypatch.setenv("CORPUS_CATALOG", str(root))
    result, output = _run_synthetic_main(
        tmp_path, monkeypatch, with_map=True, extra=("--redistributable",),
        more_sources=("eula_lib_cu12", "mystery"))

    assert result == 0
    log = capsys.readouterr().err
    assert "dropping eula_lib_cu12 (licence EULA, redistributable.sass false, as eula_lib)" in log
    assert "dropping mystery (not in the catalog)" in log
    meta = json.loads((output / "meta.json").read_text())
    assert meta["redistributable_filter"] is True and meta["redistributable_keep_arr"] is False
    assert meta["redistributable_excluded_sources"] == ["eula_lib_cu12", "mystery"]
    assert meta["redistributable_renamed"] == {"eula_lib_cu12": "eula_lib"}
    assert meta["redistributable_catalog_sha256"] == indexer.catalog_sha256(str(root))
    assert str(root) not in json.dumps(meta)


def test_main_refuses_keep_arr_without_redistributable(tmp_path, monkeypatch):
    with pytest.raises(SystemExit):
        _run_synthetic_main(tmp_path, monkeypatch, with_map=True, extra=("--keep-arr",))


def test_pack_outputs_forwards_bounded_workers(monkeypatch):
    calls = []
    monkeypatch.setattr(
        indexer.subprocess, "run", lambda command, **kwargs: calls.append((command, kwargs))
    )
    indexer.pack_outputs(
        SimpleNamespace(
            corpus_index_bin="corpus-index",
            out="index",
            pack_level=19,
            pack_aux_level=17,
            pack_window_log=27,
            pack_zstd_workers=4,
            pack_workers=5,
            workers=6,
        )
    )
    assert calls == [
        (["corpus-index", "pack", "index", "--window-log", "27", "--level", "19",
          "--workers", "5", "--zstd-workers", "4"], {"check": True}),
        (["corpus-index", "pack-aux", "index", "--window-log", "27", "--level",
          "17", "--workers", "5"], {"check": True}),
    ]


def test_main_uses_env_tool_and_records_identity(tmp_path, monkeypatch):
    tool = _stub_nvdisasm(tmp_path / "nvdisasm", ("SM75",))
    output = tmp_path / "index"
    monkeypatch.setenv("NVDISASM", str(tool))
    monkeypatch.setattr(
        indexer.sys,
        "argv",
        [
            "build_corpus_index.py",
            "--corpus",
            str(tmp_path / "empty-corpus"),
            "--out",
            str(output),
            "--arch",
            "sm_75",
            "--workers",
            "1",
            "--no-ptx",
            # The subject here is the recorded tool identity, not the empty corpus.
            # Publishing an index of nothing is a refusal, so state the escape.
            "--allow-empty-index",
        ],
    )

    assert indexer.main() == 0
    meta = json.loads((output / "meta.json").read_text())
    assert meta["nvdisasm"]["path"] == str(tool.resolve())
    assert meta["nvdisasm"]["version"] == "fake nvdisasm V99.1"


def test_main_rejects_bad_tool_before_creating_output(tmp_path, monkeypatch):
    output = tmp_path / "must-not-exist"
    monkeypatch.setattr(
        indexer.sys,
        "argv",
        [
            "build_corpus_index.py",
            "--corpus",
            str(tmp_path),
            "--out",
            str(output),
            "--arch",
            "sm_100a",
            "--nvdisasm",
            str(tmp_path / "missing"),
        ],
    )

    with pytest.raises(SystemExit, match="2"):
        indexer.main()
    assert not output.exists()


def test_fill_rows_from_data_restores_elided_islands():
    data = bytes(range(16)) * 4  # four 16-byte slots
    word = data[16:32].hex()
    rows = [(0, "IADD3 R0, R0, 1, RZ ;"), (32, "EXIT ;")]

    filled = indexer._fill_rows_from_data(rows, data)

    assert filled == [
        (0, "IADD3 R0, R0, 1, RZ ;"),
        (16, f"NOP ; /* nvdisasm-elided data word 0x{word} */"),
        (32, "EXIT ;"),
    ]


def test_fill_rows_from_data_leaves_contiguous_rows_unchanged():
    rows = [(0, "NOP ;"), (16, "EXIT ;")]
    assert indexer._fill_rows_from_data(rows, bytes(32)) == rows


def test_fill_rows_from_data_never_fills_past_section_end():
    # Slots the section bytes cannot fully cover stay gaps: the packer must
    # keep rejecting genuinely inconsistent kernels loudly.
    rows = [(0, "NOP ;"), (48, "EXIT ;")]
    filled = indexer._fill_rows_from_data(rows, bytes(36))
    assert [addr for addr, _ in filled] == [0, 16, 48]


def test_island_policy_excludes_kernels_beyond_fill_cap():
    small = [(0, "NOP ;"), (32, "EXIT ;")]
    huge = [(0, "NOP ;"), (indexer._ISLAND_FILL_CAP + 32, "EXIT ;")]
    sass_by_fn = {"small": list(small), "huge": list(huge)}
    data = {"small": bytes(48), "huge": bytes(indexer._ISLAND_FILL_CAP + 48)}

    result, dropped = indexer._apply_island_policy(sass_by_fn, data)

    assert "huge" not in result
    assert dropped == [("huge", indexer._ISLAND_FILL_CAP + 16)]
    assert [addr for addr, _ in result["small"]] == [0, 16, 32]


def _fake_catalog(tmp_path: Path) -> Path:
    root = tmp_path / "catalog"
    (root / "sources").mkdir(parents=True)
    (root / "sources" / "core.toml").write_text(
        '[[source]]\n'
        'name = "open_repo"\n'
        'license = "MIT"\n'
        'redistributable = { source = true, sass = true }\n'
        '[[source]]\n'
        'name = "eula_lib"\n'
        'license = "EULA"\n'
        'redistributable = { source = false, sass = false }\n'
        '[[source]]\n'
        'name = "tutorial"\n'
        'license = "ARR"\n'
        'redistributable = { source = false, sass = false }\n'
        '[[source]]\n'
        'name = "no_verdict"\n'
    )
    (root / "sources" / "retired").mkdir()
    (root / "sources" / "retired" / "retired.toml").write_text(_RETIRED)
    (root / "sources" / "held").mkdir()
    (root / "sources" / "held" / "hold.toml").write_text(
        '[[source]]\nname = "held_one"\nlicense = "LicenseRef-Reciprocity"\n'
        'redistributable = { source = false, sass = false }\n')
    return root


_RETIRED = (
    '[[renamed]]\nname = "open_repo_cu12"\nsuccessor = "open_repo"\n'
    '[[renamed]]\nname = "eula_lib_cu12"\nsuccessor = "eula_lib"\n'
    '[[removed]]\nname = "gone_mit"\nlicense = "MIT"\n'
    'redistributable = { source = true, sass = true }\ncited = "LICENSE: MIT License"\n'
)


@pytest.mark.parametrize("stale", [
    '[[renamed]]\nname = "gone_cu12"\nsuccessor = "gone"\n',            # no such successor
    '[[renamed]]\nname = "open_repo"\nsuccessor = "eula_lib"\n',        # the old name is still known
    '[[removed]]\nname = "gone_mit"\nlicense = "MIT"\n'                # no licence cited
    'redistributable = { source = true, sass = true }\n',
    '[[removed]]\nname = "gone_eula"\nlicense = "EULA"\n'              # a verdict its licence forbids
    'redistributable = { source = false, sass = true }\ncited = "EULA.txt"\n',
    '[[removed]]\nname = "gone_mpl"\nlicense = "MPL-2.0"\n'            # not a permissive licence
    'redistributable = { source = true, sass = true }\ncited = "LICENSE: MPL-2.0"\n',
    '[[removed]]\nname = "held_one"\nlicense = "MIT"\n'                # a held source, under cover
    'redistributable = { source = true, sass = true }\ncited = "LICENSE: MIT License"\n',
    '[[renamed]]\nname = "held_one"\nsuccessor = "open_repo"\n',       # the same, as an old name
])
def test_a_retired_entry_that_does_not_fit_is_refused(tmp_path, stale):
    """A stale retired file is refused rather than guessed at, because a guess either way could
    publish a source."""
    root = _fake_catalog(tmp_path)
    (root / "sources" / "retired" / "retired.toml").write_text(stale)
    with pytest.raises(ValueError):
        indexer.load_source_licences(str(root))


def test_redistributable_catalog_verdicts(tmp_path, monkeypatch):
    root = _fake_catalog(tmp_path)
    licences = indexer.load_source_licences(str(root))
    # sass=true only; false and missing verdicts fail closed, an old name takes its successor's
    # verdict, and a removed source its own cited one, so an older corpus is filtered by today's
    assert indexer.redistributable_sources(licences) == frozenset(
        {"open_repo", "open_repo_cu12", "gone_mit"})
    assert licences["eula_lib_cu12"] == ("EULA", False, "eula_lib")
    # the one switch for the all-rights-reserved sources; EULA and unknown ones still go
    assert indexer.redistributable_sources(licences, keep_arr=True) == frozenset(
        {"open_repo", "open_repo_cu12", "gone_mit", "tutorial"})

    monkeypatch.setenv("CORPUS_CATALOG", str(root))
    assert indexer.resolve_catalog_root(str(tmp_path)) == str(root)
    assert indexer.resolve_catalog_root(str(tmp_path), str(root)) == str(root)
    monkeypatch.setenv("CORPUS_CATALOG", str(tmp_path / "nope"))
    with pytest.raises(ValueError):
        indexer.resolve_catalog_root(str(tmp_path))
    with pytest.raises(ValueError):
        indexer.resolve_catalog_root(str(tmp_path), str(tmp_path / "nope"))


def test_resolve_catalog_root_walks_up_from_corpus(tmp_path, monkeypatch):
    monkeypatch.delenv("CORPUS_CATALOG", raising=False)
    root = _fake_catalog(tmp_path)
    corpus = root / "work_distilled" / "cubins"
    corpus.mkdir(parents=True)
    assert indexer.resolve_catalog_root(str(corpus)) == str(root)


def test_worker_drops_unselected_kernels_early(tmp_path, monkeypatch):
    """With a keep set, the worker never ships unselected kernels back."""
    disassembly = """.target sm_100
.section .text.keep_me, \"ax\", @progbits
/*0000*/ EXIT;
.section .text.drop_me, \"ax\", @progbits
/*0000*/ EXIT;
"""
    monkeypatch.setattr(indexer, "_nvdisasm", lambda *_args, **_kwargs: disassembly)
    cubin = tmp_path / "kernel.cubin"
    cubin.write_bytes(b"cubin")

    args = (
        str(cubin),
        "source/sm_100a/kernel.cubin",
        "sm_100a",
        False,
        False,
        "nvdisasm",
        40,
        frozenset({"keep_me"}),
    )
    _path, _digest, payload = indexer.worker(args)
    assert [k["function"] for k in payload["kernels"]] == ["keep_me"]
    assert payload["select_dropped"] == 1

    # keep_functions=None keeps everything and reports zero drops.
    args_all = args[:7] + (None,)
    _path, _digest, payload = indexer.worker(args_all)
    assert sorted(k["function"] for k in payload["kernels"]) == [
        "drop_me", "keep_me"]
    assert payload["select_dropped"] == 0


def test_corpus_spool_read_refuses_planted_rce(tmp_path):
    import os
    import pickle
    import pytest
    import corpus_spool

    class _Evil:
        def __reduce__(self):
            return (os.system, ("echo SHOULD_NEVER_RUN",))

    bad = tmp_path / "spool.pickle"
    bad.write_bytes(pickle.dumps(_Evil(), protocol=5))
    with pytest.raises(pickle.UnpicklingError, match="does not admit"):
        corpus_spool._read_spooled_result(str(bad))

    trailing = tmp_path / "trailing.pickle"
    trailing.write_bytes(pickle.dumps({"ok": 1}, protocol=5) + b"tail")
    with pytest.raises(ValueError, match="trailing data"):
        corpus_spool._read_spooled_result(str(trailing))



def test_the_catalog_digest_covers_exactly_the_files_the_verdicts_come_from(tmp_path):
    """A linked sources/retired folder decides verdicts, so a change there changes the digest; a .toml in a folder
    the loader never reads changes neither the digest nor a verdict."""
    root = _fake_catalog(tmp_path)
    retired = root / "sources" / "retired"
    elsewhere = tmp_path / "retired_elsewhere"
    retired.rename(elsewhere)
    retired.symlink_to(elsewhere, target_is_directory=True)
    before = indexer.catalog_sha256(str(root))
    assert indexer.load_source_licences(str(root))["gone_mit"][1] is True
    (elsewhere / "retired.toml").write_text(_RETIRED.replace(
        'redistributable = { source = true, sass = true }', 'redistributable = { source = true, sass = false }'))
    assert indexer.load_source_licences(str(root))["gone_mit"][1] is False
    after = indexer.catalog_sha256(str(root))
    assert after != before
    (root / "sources" / "notes").mkdir()
    (root / "sources" / "notes" / "draft.toml").write_text('[[source]]\nname = "draft"\nlicense = "MIT"\n')
    assert indexer.catalog_sha256(str(root)) == after and "draft" not in indexer.load_source_licences(str(root))


def test_a_hidden_source_folder_is_never_indexed(tmp_path):
    """A hidden folder is a generator's half-written output, at the top as below a source: naming it as a source
    finds nothing in it."""
    corpus = tmp_path / "cubins"
    for path in (corpus / ".old" / "sm_100a" / "k.cubin", corpus / "open_repo" / "sm_100a" / "k.cubin"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"cubin")
    found = indexer.discover_cubins(str(corpus), frozenset(), frozenset({".old", "open_repo"}))
    assert found == [str(corpus / "open_repo" / "sm_100a" / "k.cubin")]
