"""build_corpus_index must refuse to publish an index of nothing."""
# The two zero-cubin worlds stay apart: a root that holds no cubins, and a
# healthy root whose filter selected none. Each test asserts on the reason.
from __future__ import annotations

import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2] / "sass-isa"
SPEC = importlib.util.spec_from_file_location(
    "build_corpus_index_vacuity", ROOT / "tools" / "build_corpus_index.py")
indexer = importlib.util.module_from_spec(SPEC)
_HELPERS_SPEC = importlib.util.spec_from_file_location(
    "test_build_corpus_index", Path(__file__).with_name("test_build_corpus_index.py"))
_helpers = importlib.util.module_from_spec(_HELPERS_SPEC)
_HELPERS_SPEC.loader.exec_module(_helpers)
_ForklessExecutor, _stub_nvdisasm = _helpers._ForklessExecutor, _helpers._stub_nvdisasm
SPEC.loader.exec_module(indexer)


def _run(monkeypatch, tmp_path: Path, corpus: Path, out: Path, *extra: str):
    # The vacuity guard sits after the nvdisasm preflight, so an unsupported
    # --arch reads as a tool problem, not as the emptiness under test.
    tool = _stub_nvdisasm(tmp_path / "nvdisasm", ("SM75", "SM90a"))
    monkeypatch.setattr(indexer, "ProcessPoolExecutor", _ForklessExecutor)
    monkeypatch.setattr(indexer.sys, "argv", [
        "build_corpus_index.py", "--corpus", str(corpus), "--out", str(out),
        "--nvdisasm", str(tool), "--workers", "1", "--shards", "1",
        "--no-ptx", *extra])
    return indexer.main()


def _corpus_with_one_cubin(tmp_path: Path) -> Path:
    corpus = tmp_path / "cubins"
    (corpus / "cuda_samples" / "sm_75").mkdir(parents=True)
    (corpus / "cuda_samples" / "sm_75" / "a.cubin").write_bytes(b"ELF")
    return corpus


def _one_kernel_disassembly() -> str:
    return "\n".join([
        ".target sm_75",
        '.section .text.only_kernel, "ax", @progbits',
        "/*0000*/ MOV R0, R1;",
        "/*0010*/ EXIT;",
    ])


def _plant_live_index(out: Path) -> dict[str, int]:
    (out / "sass").mkdir(parents=True)
    (out / "index.tsv").write_text("0\tMOV R0, R1\n")
    (out / "kernels.jsonl").write_text('{"id": 0}\n')
    (out / "sass" / "00.txt").write_text("0\tMOV R0, R1\n")
    (out / "meta.json").write_text(json.dumps({"kernels": 1}))
    return {name: (out / name).stat().st_size
            for name in ("index.tsv", "kernels.jsonl", "meta.json")}


def test_a_root_with_no_cubins_refuses_and_writes_nothing(
        tmp_path, monkeypatch, capsys):
    corpus = tmp_path / "empty_root"
    corpus.mkdir()
    out = tmp_path / "index"

    assert _run(monkeypatch, tmp_path, corpus, out) == 2
    err = capsys.readouterr().err
    assert "REFUSED (corpus_root_holds_no_cubins)" in err, err
    assert str(corpus) in err, err
    assert "DONE in" not in err, err
    assert not out.exists(), sorted(p.name for p in out.iterdir())


def test_a_missing_root_is_named_as_missing(tmp_path, monkeypatch, capsys):
    out = tmp_path / "index"
    assert _run(monkeypatch, tmp_path, tmp_path / "nope", out) == 2
    err = capsys.readouterr().err
    assert "REFUSED (corpus_root_missing)" in err, err
    assert "is a directory: False" in err, err
    assert not out.exists()


def test_an_empty_arch_filter_is_distinguishable_from_a_broken_root(
        tmp_path, monkeypatch, capsys):
    """Both refuse, with different diagnoses, and name the member sets."""
    healthy = _corpus_with_one_cubin(tmp_path)
    hollow = tmp_path / "hollow"
    hollow.mkdir()

    assert _run(monkeypatch, tmp_path, healthy, tmp_path / "a",
                "--arch", "sm_90a") == 2
    filtered = capsys.readouterr().err
    assert "REFUSED (filters_selected_no_cubins)" in filtered, filtered
    assert "unfiltered rescan of that root found 1 cubin(s)" in filtered
    assert "--arch requested ['sm_90a']" in filtered
    assert "arches present under the root: ['sm_75']" in filtered
    assert "sources present under the root: ['cuda_samples']" in filtered

    assert _run(monkeypatch, tmp_path, hollow, tmp_path / "b",
                "--arch", "sm_90a") == 2
    broken = capsys.readouterr().err
    assert "REFUSED (corpus_root_holds_no_cubins)" in broken, broken
    assert "unfiltered rescan of that root found 0 cubin(s)" in broken


def test_a_source_name_that_does_not_exist_is_named(
        tmp_path, monkeypatch, capsys):
    corpus = _corpus_with_one_cubin(tmp_path)
    assert _run(monkeypatch, tmp_path, corpus, tmp_path / "out",
                "--source-name", "not_a_source") == 2
    err = capsys.readouterr().err
    assert "REFUSED (filters_selected_no_cubins)" in err, err
    assert "requested --source-name directories that do not exist" in err, err
    assert "not_a_source" in err, err


def test_refuses_to_replace_a_non_empty_index_with_an_empty_one(
        tmp_path, monkeypatch, capsys):
    corpus = tmp_path / "empty_root"
    corpus.mkdir()
    out = tmp_path / "live"
    out.mkdir()
    before = _plant_live_index(out)

    assert _run(monkeypatch, tmp_path, corpus, out) == 2
    err = capsys.readouterr().err
    assert "REFUSED (would replace a non-empty index with an empty one)" in err
    assert "already holds index.tsv" in err, err
    after = {name: (out / name).stat().st_size for name in before}
    assert after == before, (before, after)

    # The escape covers publishing an empty index, never destroying a real one.
    assert _run(monkeypatch, tmp_path, corpus, out, "--allow-empty-index") == 2
    err = capsys.readouterr().err
    assert "--allow-empty-index does NOT cover this" in err, err
    after = {name: (out / name).stat().st_size for name in before}
    assert after == before, (before, after)


def test_zero_kernels_from_non_zero_cubins_refuses_and_takes_meta_away(
        tmp_path, monkeypatch, capsys):
    """The pre-flight cannot see this one: the cubins decode cleanly and hold no kernel."""
    # meta.json is removed, so a consumer that keys on it sees no index rather
    # than a complete-looking empty one.
    corpus = _corpus_with_one_cubin(tmp_path)
    out = tmp_path / "index"
    monkeypatch.setattr(indexer, "_nvdisasm",
                        lambda *_a, **_k: ".target sm_75\n")

    assert _run(monkeypatch, tmp_path, corpus, out) == 2
    err = capsys.readouterr().err
    assert "REFUSED (zero kernels indexed)" in err, err
    assert "1 cubin(s) discovered" in err, err
    assert not (out / "meta.json").exists()
    refusal = json.loads((out / "REFUSED.json").read_text())
    assert refusal["refused"] == "zero_kernels_indexed"
    assert refusal["cubins_discovered"] == 1
    assert refusal["meta"]["kernels"] == 0


def test_allow_empty_index_is_explicit_and_recorded(tmp_path, monkeypatch):
    corpus = tmp_path / "empty_root"
    corpus.mkdir()
    out = tmp_path / "index"

    assert _run(monkeypatch, tmp_path, corpus, out, "--allow-empty-index") == 0
    meta = json.loads((out / "meta.json").read_text())
    assert meta["vacuity"]["empty_index_escape"] is True
    assert meta["vacuity"]["cubins_discovered"] == 0
    assert meta["vacuity"]["kernels_indexed"] == 0
    assert (meta["vacuity"]["discovery_diagnosis"]["reason"]
            == "corpus_root_holds_no_cubins")


def test_a_real_build_still_publishes_and_records_its_denominators(
        tmp_path, monkeypatch):
    corpus = _corpus_with_one_cubin(tmp_path)
    out = tmp_path / "index"
    monkeypatch.setattr(indexer, "_nvdisasm",
                        lambda *_a, **_k: _one_kernel_disassembly())

    assert _run(monkeypatch, tmp_path, corpus, out) == 0
    meta = json.loads((out / "meta.json").read_text())
    assert meta["kernels"] == 1
    assert meta["vacuity"]["cubins_discovered"] == 1
    assert meta["vacuity"]["kernels_indexed"] == 1
    assert meta["vacuity"]["empty_index_escape"] is False
    assert meta["vacuity"]["discovery_diagnosis"] is None
    assert not (out / "REFUSED.json").exists()


def test_existing_index_population_reads_the_artefacts_not_meta(tmp_path):
    """meta.json can outlive its index, so the guard measures the files instead."""
    out = tmp_path / "idx"
    out.mkdir()
    assert indexer.existing_index_population(str(out))["nonempty"] is False
    assert indexer.existing_index_population(
        str(tmp_path / "absent"))["nonempty"] is False

    # meta.json alone claiming kernels does NOT make it non-empty...
    (out / "meta.json").write_text(json.dumps({"kernels": 999}))
    assert indexer.existing_index_population(str(out))["nonempty"] is False
    # ...bytes on disk do.
    (out / "index.tsv").write_text("0\tMOV R0, R1\n")
    population = indexer.existing_index_population(str(out))
    assert population["nonempty"] is True
    assert population["index_tsv_bytes"] == 13
