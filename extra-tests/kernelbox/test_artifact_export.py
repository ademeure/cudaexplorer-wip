"""Unit test for the human-side review export (`kbox_mcp_artifact._export_files`).

Network-free: drives the pure file-writing logic with synthetic bundle + source
artifact JSON and checks the decoded .ncu-rep / .sass / .analysis.md / manifest.
"""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import pytest

_SCRIPTS = Path(__file__).resolve().parents[2] / "studio" / "kernelbox" / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

try:
    import kbox_mcp_artifact as kma
except Exception:  # pragma: no cover - MCP client deps missing
    kma = None

pytestmark = pytest.mark.skipif(kma is None, reason="kbox_mcp_artifact unimportable")


def _bundle(src_id):
    return {
        "metadata": {"id": "b" * 24, "kind": "review_bundle", "owner": "llm"},
        "payload": {
            "kind": "review_bundle",
            "title": "MM review",
            "analysis_markdown": "# Finding\nBandwidth bound; DRAM 79%.",
            "source_artifact_ids": [src_id],
            "sass_excerpt": "MOV R0, R1;",
            "how_to_review": "...",
        },
    }


def _source(src_id, report_bytes=b"NCU-REPORT-BYTES", sass="FFMA R2, R0, R1, R3;"):
    return {
        "metadata": {"id": src_id, "kind": "ncu_profile", "owner": "llm"},
        "payload": {
            "ncu": {
                "report_b64": base64.b64encode(report_bytes).decode(),
                "disasm": {"sass_text": sass},
            },
        },
    }


def test_export_bundle_writes_all_files(tmp_path):
    src_id = "a" * 24
    written = kma._export_files(_bundle(src_id), {src_id: _source(src_id)}, tmp_path)
    names = {Path(w).name for w in written}
    assert f"{src_id}.ncu-rep" in names
    assert f"{src_id}.sass" in names
    assert "b" * 24 + ".analysis.md" in names
    assert "b" * 24 + ".manifest.json" in names
    # .ncu-rep decoded faithfully
    assert (tmp_path / f"{src_id}.ncu-rep").read_bytes() == b"NCU-REPORT-BYTES"
    assert "FFMA" in (tmp_path / f"{src_id}.sass").read_text()
    assert "Bandwidth bound" in (tmp_path / ("b" * 24 + ".analysis.md")).read_text()
    manifest = json.loads((tmp_path / ("b" * 24 + ".manifest.json")).read_text())
    assert manifest["metadata"]["kind"] == "review_bundle"


def test_export_embedded_report(tmp_path):
    bundle = _bundle("z" * 24)
    bundle["payload"].pop("source_artifact_ids")
    bundle["payload"]["embedded_report"] = {
        "source_artifact_id": "z" * 24,
        "report_b64": base64.b64encode(b"EMBEDDED").decode(),
    }
    written = kma._export_files(bundle, {}, tmp_path)
    assert (tmp_path / ("z" * 24 + ".ncu-rep")).read_bytes() == b"EMBEDDED"
    # SASS excerpt fallback used (no source sass available)
    assert (tmp_path / ("b" * 24 + ".sass")).read_text() == "MOV R0, R1;"


def test_export_plain_artifact_directly(tmp_path):
    # Exporting a raw ncu_profile artifact (not a bundle) still yields .ncu-rep.
    art = _source("c" * 24)
    written = kma._export_files(art, {}, tmp_path)
    assert (tmp_path / ("c" * 24 + ".ncu-rep")).read_bytes() == b"NCU-REPORT-BYTES"


def test_find_helpers(tmp_path):
    assert kma._find_report_b64({"ncu": {"report_b64": "AAA"}}) == "AAA"
    assert kma._find_report_b64({"embedded_report": {"report_b64": "BBB"}}) == "BBB"
    assert kma._find_report_b64({}) is None
    # the REAL producer shape: disasm is a top-level LIST of per-kernel dicts
    assert kma._find_sass(
        {"disasm": [{"source_sha16": "ab", "sass_text": "L;"}]}) == "L;"
    assert kma._find_sass({"ncu": {"disasm": [{"sass_text": "N;"}]}}) == "N;"
    # legacy dict shape still resolves
    assert kma._find_sass({"ncu": {"disasm": {"sass_text": "S;"}}}) == "S;"
    assert kma._find_sass({}) is None


def test_render_bundle_html_smoke():
    src_id = "a" * 24
    bundle = _bundle(src_id)
    bundle["payload"]["sources"] = [{
        "artifact_id": src_id, "kind": "ncu_profile", "label": "mm",
        "summary": {"timings": {"median_us": 104.0}},
        "blackwell_lens": {"bound": "dram_bandwidth_bound", "confidence": "high",
                           "headline": "DRAM-bandwidth bound (~79% DRAM)",
                           "evidence": ["dram=79%"],
                           "suggested_levers": ["apply L2_SWIZZLE"],
                           "caveats": []},
    }]
    h = kma.render_bundle_html(bundle, {src_id: _source(src_id)})
    assert "<!doctype html>" in h.lower()
    assert "DRAM-bandwidth bound" in h
    assert "L2_SWIZZLE" in h
    assert "Bandwidth bound" in h                 # analysis rendered
    assert src_id in h                            # references the source artifact
    assert "FFMA" in h                            # SASS rendered from the source
    # HTML-escaping: a <script> in analysis must not survive as raw markup
    evil = _bundle(src_id)
    evil["payload"]["analysis_markdown"] = "<script>alert(1)</script>"
    h2 = kma.render_bundle_html(evil, {})
    assert "<script>alert" not in h2
    assert "&lt;script&gt;" in h2


def test_export_writes_html(tmp_path):
    src_id = "a" * 24
    written = kma._export_files(_bundle(src_id), {src_id: _source(src_id)}, tmp_path)
    assert any(w.endswith(".review.html") for w in written)
    page = (tmp_path / ("b" * 24 + ".review.html")).read_text()
    assert "<html>" in page.lower()


def test_render_bundle_html_ab_comparison():
    bundle = _bundle("a" * 24)
    bundle["payload"]["comparison"] = {
        "transition": "dram_bandwidth_bound → tensor_core_bound",
        "bound_changed": True, "duration_speedup": 1.40,
        "narrative": "Bottleneck changed. DRAM 79%→18%. 1.40× duration.",
        "metric_deltas": {"dram_pct": {"a": 79.0, "b": 18.0, "delta": -61.0}},
    }
    h = kma.render_bundle_html(bundle, {})
    assert "abcard" in h and "A/B" in h
    assert "1.40× duration" in h
    assert "dram_bandwidth_bound" in h
    assert "(-61" in h                               # delta rendered


def test_md_to_html_lists_and_bold_and_escape():
    h = kma._md_to_html("# T\n\n- one **bold**\n- two `code`\n\nplain <x>")
    assert "<h2>T</h2>" in h
    assert "<ul>" in h and "<li>one <b>bold</b></li>" in h
    assert "<li>two <code>code</code></li>" in h
    assert "&lt;x&gt;" in h                       # raw html escaped
    # a bold marker around an escaped tag must not produce raw markup
    h2 = kma._md_to_html("**<script>**")
    assert "<script>" not in h2 and "&lt;script&gt;" in h2
