from __future__ import annotations
import pytest
from kernelbox.mcp import sched as mcp_sched
from kernelbox.mcp import validate as mcp_validate
from kernelbox.mcp.tools import run as mcp_run


@pytest.mark.parametrize("bad, words", [
    ({"truth": "item 0"}, "n.truth must be {item"),
    ({"truth": "reference"}, "n.truth must be {item"),
    ({"truth": {}}, "n.truth must be {item"),
    ({"truth": {"item": 0, "atol": 1}}, "unknown keys"),
    ({"truth": {"item": -1}}, "n.truth.item must be"),
    ({"truth": {"item": True}}, "n.truth.item must be"),
    ({"truth": {"item": 0, "outputs": []}}, "n.truth.outputs"),
    ({"truth": {"item": 0, "outputs": [0, 0]}}, "n.truth.outputs"),
    ({"truth": {"item": 0, "outputs": [-1]}}, "n.truth.outputs"),
    ({"truth": {"item": 0, "outputs": "0"}}, "n.truth.outputs"),
])
def test_malformed_truth_is_refused(bad, words):
    with pytest.raises(ValueError, match=words.replace("{", r"\{")):
        mcp_validate._normalize_numscope_options(bad, label="n")


def _truth(k):
    return {"numscope": {"truth": {"item": k}}}


def test_chunks_never_cut_a_truth_edge():
    assert mcp_sched._batch_chunks([{}, _truth(0), _truth(0), _truth(0)], 1) \
        == [(0, 4)]
    assert mcp_sched._batch_chunks([{}, {}, _truth(1), {}], 1) \
        == [(0, 1), (1, 3), (3, 4)]

    assert mcp_sched._batch_chunks([{}, _truth(1)], 1) == [(0, 2)]


def test_a_rebased_truth_is_restored_in_the_echo():
    pl = [{}, {}, _truth(1), {}]
    part = mcp_sched._rebase_chunk(pl, 1, 3)
    assert part[1]["numscope"]["truth"] == {"item": 0}
    assert pl[2]["numscope"]["truth"] == {"item": 1}
    res = [{}, {"numscope": {"truth": {"item": 0, "outputs": [0]},
                             "cases": [{"case": "outputs[0]",
                                        "truth": "item 0 first run",
                                        "outputs": [{"truth": "item 0 first run"}]},
                                       {"case": "outputs[1]",
                                        "truth": "expected"}]}}]
    mcp_sched._restore_reference_echo(res, 1)
    ns = res[1]["numscope"]
    assert ns["truth"] == {"item": 1, "outputs": [0]}
    assert [c["truth"] for c in ns["cases"]] == ["item 1 first run", "expected"]
    assert ns["cases"][0]["outputs"][0]["truth"] == "item 1 first run"


def test_next_names_promote_blob_for_expected_file():
    out = mcp_run._batch_envelope(
        [{"ok": True, "outputs": [{"encoding": "volume",
                                   "file": "returns/blob-c.bin",
                                   "nbytes": 8, "returned_bytes": 8}]}],
        ok=True, submission_id="s", agent="a", duration=0.0, queue_wait=0.0)
    nxt = out["next"]
    assert nxt.startswith("fetch_blob('returns/blob-c.bin') pages a volume output")
    assert "promote_blob('returns/blob-c.bin')" in nxt
    assert "expected.file" in nxt
    assert "numscope.truth" in nxt


def test_numscope_help_documents_truth():
    from kernelbox.mcp import help as mcp_help
    doc = mcp_help.topics()["numscope"]
    assert len(doc.encode()) < 6 * 1024, len(doc.encode())
    flat = " ".join(doc.split())
    for key in ('truth: {"item": k', "first run", "one truth per case",
                "run_cubin_numscope_truth", "NumscopeTruthNotHonoured",
                "4 Mi"):
        assert key in flat, key
