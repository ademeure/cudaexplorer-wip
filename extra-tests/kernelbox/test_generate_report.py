"""CPU regression tests for the legacy sweep-CSV HTML report generator."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "studio" / "kernelbox" / "scripts" / "generate_report.py"


def _report(tmp_path, name: str, csv: str) -> tuple[str, str]:
    """Run generate_report.py on one CSV file ``name`` holding ``csv``: (the HTML, its stdout)."""
    csv_dir = tmp_path / "csv"
    csv_dir.mkdir()
    (csv_dir / name).write_text(csv)
    output = tmp_path / "report.html"
    completed = subprocess.run(
        [sys.executable, str(SCRIPT), "--csv-dir", str(csv_dir), "--output", str(output)],
        text=True,
        capture_output=True,
        check=True,
    )
    return output.read_text(), completed.stdout


def test_generate_report_handles_template_css_braces(tmp_path):
    html, stdout = _report(tmp_path, "precision_rmsnorm_bf16.csv",
                           "op,dtype,input_std,hidden_dim,max_rel,rms_abs\n"
                           "rmsnorm,bf16,1.0,64,0.001,0.0001\n")
    assert "Report written" in stdout
    assert "Precision Analysis Report" in html and "rmsnorm" in html
    assert "{body}" not in html and "{chart_js}" not in html
    assert html.count('<div class="table-scroll"><table>') >= 2
    assert "overflow-x: auto" in html


def test_generate_report_emits_valid_javascript_for_nonfinite_sweep_values(tmp_path):
    html, _ = _report(tmp_path, "fusion_gelu_rmsnorm_bf16.csv",
                      "input_std,hidden_dim,fused_rms,mixed_rms,unfused_rms\n"
                      "1.0,64,nan,inf,-inf\n")
    assert "data: [null]" in html
    assert "data: [nan]" not in html
    assert "data: [inf]" not in html
    assert "data: [-inf]" not in html
    assert '<div class="chart-container"><canvas id="fusionChart0">' in html
    assert "position: relative" in html
    assert "maintainAspectRatio: false" in html


def test_generate_report_preserves_literal_chart_sentinel_in_csv_metadata(tmp_path):
    html, _ = _report(tmp_path, "precision_literal{chart_js}_bf16.csv",
                      "input_std,hidden_dim,max_rel,rms_abs\n"
                      "1.0,64,0.001,0.0001\n")
    assert "literal{chart_js}" in html


def test_generate_report_preserves_literal_body_sentinel_in_chart_metadata(tmp_path):
    html, _ = _report(tmp_path, "fusion_literal{body}_bf16.csv",
                      "input_std,hidden_dim,fused_rms,mixed_rms,unfused_rms\n"
                      "1.0,64,0.0002,0.0003,0.0004\n")
    assert "literal{body}" in html
    assert html.count("<h1>Precision Analysis Report</h1>") == 1
