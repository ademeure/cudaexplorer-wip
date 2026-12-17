"""sass-isa/tools/stall/extract_dataset.py run as a script: a folder of cubins becomes a chunk pool that
the evaluation harness reads. cuobjdump is replaced by a stand-in, so this runs without a toolkit."""
import sys

import artifact_io
import extract_dataset
import pytest


class _Serial:
    """multiprocessing.Pool in this process, so the stand-in parse_cubin is the one that runs."""

    def __init__(self, *args):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def imap(self, fn, items, chunksize=1):
        return map(fn, items)


def _kernel(name, rows):
    return {"arch": "sm_120a", "name": name, "addrs": [16 * i for i in range(rows)],
            "texts": ["NOP"] * rows, "los": [0] * rows, "his": [0] * rows, "ptxas": "13.5.0"}


def _fake_parse(path):
    if path.endswith("bad.cubin"):
        return path, [], "cuobjdump failed"
    stem = path.rsplit("/", 1)[-1][:-len(".cubin")]
    return path, [_kernel(stem + "_a", 3), _kernel(stem + "_b", 2)], None


def _build(monkeypatch, cubins, out, *flags):
    monkeypatch.setattr(extract_dataset, "Pool", _Serial)
    monkeypatch.setattr(extract_dataset, "parse_cubin", _fake_parse)
    monkeypatch.setattr(sys, "argv", ["extract_dataset.py", "--root", str(cubins), "--out", str(out), *flags])
    extract_dataset.main()


def test_the_cubins_become_chunks_in_a_stable_order(tmp_path, monkeypatch):
    cubins = tmp_path / "cubins"
    (cubins / "sub").mkdir(parents=True)
    for name in ("b.cubin", "a.cubin", "sub/c.cubin", "bad.cubin", "notes.txt"):
        (cubins / name).write_bytes(b"")
    out = tmp_path / "pool"
    _build(monkeypatch, cubins, out, "--chunk-inst", "5")
    chunks = artifact_io.paths(out, ".pkl")
    got = [[k["name"] for k in artifact_io.load_pickle(c)] for c in chunks]
    # each chunk closes once it holds --chunk-inst rows; the failed cubin is left out
    assert got == [["a_a", "a_b"], ["b_a", "b_b"], ["c_a", "c_b"]]


def test_a_pool_is_never_written_over(tmp_path, monkeypatch):
    cubins = tmp_path / "cubins"
    cubins.mkdir()
    (cubins / "a.cubin").write_bytes(b"")
    out = tmp_path / "pool"
    _build(monkeypatch, cubins, out)
    with pytest.raises(SystemExit, match="already holds chunks"):
        _build(monkeypatch, cubins, out)
