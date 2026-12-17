"""kbox_help('sass') is the SASS-writing guide KernelScope's help {topic: "sass"} serves: one
file in kerneltools, so the two servers never disagree. A misspelled topic that only starts with
"sass" gets the topic it names or the unknown-topic reply, never the whole guide."""
from __future__ import annotations

from kerneltools import guides

from kernelbox.mcp import help as mcp_help
from kernelbox.mcp.tools import meta as mcp_meta


def test_sass_is_the_kerneltools_guide():
    r = mcp_meta.kbox_help_tool("sass")
    assert r.get("ok") is True, r
    assert r["doc"] == guides.text("sass")
    assert set(mcp_help.GUIDES) <= set(guides.GUIDES)


def test_a_missing_guide_refuses_by_name(monkeypatch):
    table = {k: v for k, v in mcp_help.topics().items() if k != "sass"}
    monkeypatch.setattr(mcp_meta.mcp_help, "topics", lambda: table)
    r = mcp_meta.kbox_help_tool("sass")
    assert r.get("ok") is False and "not installed" in r.get("error", ""), r


def test_a_misspelled_sass_topic_is_not_the_guide():
    for name in ("sassedit", "sass_rescheduler", "sas"):
        r = mcp_meta.kbox_help_tool(name)
        assert r.get("topic") != "sass" and r.get("doc") != guides.text("sass"), (name, r)


def test_every_kerneltools_guide_is_a_topic():
    """kbox_help serves every guide kerneltools.guides registers, the B200/B300 guide among them,
    with no list here to keep: a new guide is a topic on both servers the day it lands."""
    assert mcp_help.GUIDES == tuple(guides.GUIDES)
    for name in guides.GUIDES:
        r = mcp_meta.kbox_help_tool(name)
        assert r.get("ok") is True and r["doc"] == guides.text(name), (name, r)
