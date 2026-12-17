from __future__ import annotations
from kernelbox.mcp import help as mcp_help
from kernelbox.mcp.tools import meta as mcp_meta


def _flat(text: str) -> str:
    return " ".join(line.lstrip("# ").strip() for line in text.splitlines())


def test_numscope_is_a_listed_topic():
    r = mcp_meta.kbox_help_tool("numscope")
    assert r.get("ok") is True, r
    assert "numscope" in mcp_meta.kbox_help_tool()["topics"]
    assert "numscope" in mcp_help.ORDER


def test_numscope_topic_is_short_and_says_what_matters():
    doc = mcp_help.topics()["numscope"]
    assert len(doc.encode()) < 6 * 1024, len(doc.encode())
    flat = " ".join(doc.split())
    for key in ("max_cases", "html", "bitwise", "expected", "staging/",
                "stage_blob", "artifact_read", "never changes ok",
                "run_cubin_numscope"):
        assert key in flat, key


def test_the_run_cubin_topic_names_each_randn_generator():
    flat = _flat(mcp_help.topics()["run_cubin.inputs"])
    assert "torch's generator on the GPU" in flat
    assert "numpy's default_rng" in flat
    assert "KernelScope's randn fill" in flat
    assert "For the same seed they give different bytes" in flat
    assert "share bytes by sha256 or data, not by seed" in flat
