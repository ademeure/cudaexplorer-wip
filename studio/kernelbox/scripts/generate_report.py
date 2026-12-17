#!/usr/bin/env python3
"""Generate an HTML precision analysis report from sweep CSVs.

Reads CSV files produced by sweep_precision.py, sweep_fusion.py,
sweep_backward.py, and error_budget.py, and generates a single HTML file
with Chart.js charts. The page loads Chart.js 4.4.1 from the jsDelivr CDN when it is
opened, so the charts need a network connection; the tables do not.

Usage:
    python scripts/generate_report.py --csv-dir results/
    python scripts/generate_report.py --csv-dir results/ --output report.html
"""
import argparse
import csv
import json
import math
import os
import sys
from collections import defaultdict


def _read_csv(path):
    """Read CSV file, return list of dicts with numeric conversion."""
    rows = []
    with open(path, newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            converted = {}
            for k, v in row.items():
                try:
                    converted[k] = float(v)
                except (ValueError, TypeError):
                    converted[k] = v
            rows.append(converted)
    return rows


_KNOWN_DTYPES = ['fp8_e4m3', 'fp8_e5m2', 'bf16', 'f16', 'f32', 'f64']  # longest first


def _parse_op_dtype(stem):
    """Parse 'gelu_rmsnorm_fp8_e4m3' into (op, dtype) by
    suffix-matching known dtypes; (None, None) on failure.
    """
    for dt in _KNOWN_DTYPES:
        suffix = '_' + dt
        if stem.endswith(suffix):
            return stem[:-len(suffix)], dt
    return None, None


def load_csvs(csv_dir):
    """All recognized CSVs: {precision: {(op, dtype): rows}, fusion: {(pair, dtype): rows},
    backward: {(op, dtype): rows}, budget: rows}.
    """
    data = {
        'precision': defaultdict(list),
        'fusion': defaultdict(list),
        'backward': defaultdict(list),
        'budget': [],
    }
    if not os.path.isdir(csv_dir):
        print(f"Warning: {csv_dir} is not a directory", file=sys.stderr)
        return data

    for fname in sorted(os.listdir(csv_dir)):
        if not fname.endswith('.csv'):
            continue
        path = os.path.join(csv_dir, fname)
        try:
            rows = _read_csv(path)
        except Exception as e:
            print(f"Warning: skipping {fname}: {e}", file=sys.stderr)
            continue

        if not rows:
            continue

        if fname.startswith('precision_'):
            stem = fname[len('precision_'):-4]
            op, dtype = _parse_op_dtype(stem)
            if op is not None:
                data['precision'][(op, dtype)] = rows
        elif fname.startswith('fusion_'):
            stem = fname[len('fusion_'):-4]
            pair, dtype = _parse_op_dtype(stem)
            if pair is not None:
                data['fusion'][(pair, dtype)] = rows
        elif fname.startswith('backward_'):
            stem = fname[len('backward_'):-4]
            op, dtype = _parse_op_dtype(stem)
            if op is not None:
                data['backward'][(op, dtype)] = rows
        elif fname == 'error_budget.csv':
            data['budget'] = rows

    return data


def _html_escape(s):
    return str(s).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')


def _log10_safe(v):
    """log10 with handling for zero/negative/nan/inf."""
    try:
        v = float(v)
        if v <= 0 or not math.isfinite(v):
            return None
        return math.log10(v)
    except (ValueError, TypeError):
        return None


def _finite_number(v):
    """Return a finite JSON-safe number, or ``None`` for missing/invalid data."""
    try:
        number = float(v)
    except (ValueError, TypeError):
        return None
    return number if math.isfinite(number) else None


def _heatmap_color(log_val, vmin=-8, vmax=0):
    """Map log10 value to RGB color: green (low error) -> yellow -> red (high error)."""
    if log_val is None:
        return '#cccccc'  # grey for missing/invalid
    t = max(0.0, min(1.0, (log_val - vmin) / (vmax - vmin)))
    if t < 0.5:
        r = int(255 * (t * 2))
        g = 200
        b = 50
    else:
        r = 255
        g = int(200 * (1 - (t - 0.5) * 2))
        b = 50
    return f'#{r:02x}{g:02x}{b:02x}'


def _generate_precision_heatmaps(data):
    sections = []
    for (op, dtype), rows in sorted(data['precision'].items()):
        stds = sorted(set(r.get('input_std', 0) for r in rows))
        dims = sorted(set(int(r.get('hidden_dim', 0)) for r in rows))
        if not stds or not dims:
            continue

        lookup = {}
        for r in rows:
            key = (r.get('input_std', 0), int(r.get('hidden_dim', 0)))
            lookup[key] = r.get('max_rel', None)

        html = f'<h3>{_html_escape(op)} ({_html_escape(dtype)}) &mdash; Precision Heatmap</h3>\n'
        html += '<p>Cell color = log10(max_rel_error). Green = low error, red = high error.</p>\n'
        html += '<div class="table-scroll"><table>\n<tr><th>std \\ dim</th>'
        for d in dims:
            html += f'<th>{d}</th>'
        html += '</tr>\n'

        for s in stds:
            html += f'<tr><th>{s:.2g}</th>'
            for d in dims:
                val = lookup.get((s, d))
                log_val = _log10_safe(val)
                color = _heatmap_color(log_val)
                display = f'{val:.2e}' if val is not None else 'N/A'
                html += (f'<td style="background:{color};color:#000;'
                         f'text-align:center">{display}</td>')
            html += '</tr>\n'
        html += '</table></div>\n'
        sections.append(html)

    return sections


def _generate_fusion_charts(data):
    """Generate fusion comparison bar chart configs (Chart.js)."""
    charts = []
    chart_idx = 0
    for (pair, dtype), rows in sorted(data['fusion'].items()):
        stds = sorted(set(r.get('input_std', 0) for r in rows))
        dims = sorted(set(int(r.get('hidden_dim', 0)) for r in rows))
        if not stds or not dims:
            continue

        lookup = {}
        for r in rows:
            key = (r.get('input_std', 0), int(r.get('hidden_dim', 0)))
            lookup[key] = {
                'fused': r.get('fused_rms', None),
                'mixed': r.get('mixed_rms', None),
                'unfused': r.get('unfused_rms', None),
            }

        for s in stds:
            cid = f'fusionChart{chart_idx}'
            chart_idx += 1

            labels = [str(d) for d in dims]
            fused_vals = []
            mixed_vals = []
            unfused_vals = []
            for d in dims:
                entry = lookup.get((s, d), {})
                fused_vals.append(_finite_number(entry.get('fused')))
                mixed_vals.append(_finite_number(entry.get('mixed')))
                unfused_vals.append(_finite_number(entry.get('unfused')))

            title = f'{pair} ({dtype}) std={s:.2g} -- RMS Error vs f64'

            chart_js = f"""
new Chart(document.getElementById('{cid}').getContext('2d'), {{
    type: 'bar',
    data: {{
        labels: {json.dumps(labels)},
        datasets: [
            {{ label: 'Fused RMS', data: {json.dumps(fused_vals)},
               backgroundColor: 'rgba(54, 162, 235, 0.7)' }},
            {{ label: 'Mixed RMS', data: {json.dumps(mixed_vals)},
               backgroundColor: 'rgba(255, 206, 86, 0.7)' }},
            {{ label: 'Unfused RMS', data: {json.dumps(unfused_vals)},
               backgroundColor: 'rgba(255, 99, 132, 0.7)' }}
        ]
    }},
    options: {{
        responsive: true,
        maintainAspectRatio: false,
        plugins: {{
            title: {{ display: true, text: {json.dumps(title)} }}
        }},
        scales: {{
            x: {{ title: {{ display: true, text: 'hidden_dim' }} }},
            y: {{ title: {{ display: true, text: 'RMS Error' }}, type: 'logarithmic' }}
        }}
    }}
}});
"""
            charts.append({
                'html': (f'<h3>{_html_escape(pair)} ({_html_escape(dtype)}) '
                         f'std={s:.2g}</h3>\n'
                         f'<div class="chart-container"><canvas id="{cid}"></canvas></div>\n'),
                'js': chart_js,
            })

    return charts


def _generate_scatter_charts(data):
    """Generate backward vs forward scatter plots for ops with both."""
    charts = []
    chart_idx = 0

    prec_keys = set(data['precision'].keys())
    bwd_keys = set(data['backward'].keys())
    common = prec_keys & bwd_keys

    for (op, dtype) in sorted(common):
        prec_rows = data['precision'][(op, dtype)]
        bwd_rows = data['backward'][(op, dtype)]

        prec_lookup = {}
        for r in prec_rows:
            key = (r.get('input_std', 0), int(r.get('hidden_dim', 0)))
            prec_lookup[key] = r.get('rms_abs', None)

        bwd_lookup = {}
        for r in bwd_rows:
            key = (r.get('input_std', 0), int(r.get('hidden_dim', 0)))
            bwd_lookup[key] = r.get('grad_rms', None)

        points = []
        for key in sorted(set(prec_lookup.keys()) & set(bwd_lookup.keys())):
            fwd_val = prec_lookup[key]
            bwd_val = bwd_lookup[key]
            if fwd_val is not None and bwd_val is not None:
                try:
                    fwd_f = float(fwd_val)
                    bwd_f = float(bwd_val)
                    if math.isfinite(fwd_f) and math.isfinite(bwd_f):
                        points.append({'x': fwd_f, 'y': bwd_f})
                except (ValueError, TypeError):
                    continue

        if not points:
            continue

        cid = f'scatterChart{chart_idx}'
        chart_idx += 1

        label = f'{op} ({dtype})'
        title = f'{label} -- Forward vs Backward RMS'
        chart_js = f"""
new Chart(document.getElementById('{cid}').getContext('2d'), {{
    type: 'scatter',
    data: {{
        datasets: [{{
            label: {json.dumps(label)},
            data: {json.dumps(points)},
            backgroundColor: 'rgba(75, 192, 192, 0.7)',
            pointRadius: 5
        }}]
    }},
    options: {{
        responsive: true,
        maintainAspectRatio: false,
        plugins: {{
            title: {{ display: true, text: {json.dumps(title)} }}
        }},
        scales: {{
            x: {{ title: {{ display: true, text: 'Forward RMS' }},
                  type: 'logarithmic' }},
            y: {{ title: {{ display: true, text: 'Backward RMS (grad)' }},
                  type: 'logarithmic' }}
        }}
    }}
}});
"""
        charts.append({
            'html': (f'<h3>{_html_escape(op)} ({_html_escape(dtype)}) '
                     f'&mdash; Forward vs Backward</h3>\n'
                         f'<div class="chart-container"><canvas id="{cid}"></canvas></div>\n'),
            'js': chart_js,
        })

    return charts


def _generate_summary_table(data):
    """Generate summary table of all ops x dtypes x directions with pass/fail."""
    if not data['budget']:
        return _generate_summary_from_sweeps(data)

    html = '<h2>Summary Table</h2>\n'
    html += '<div class="table-scroll"><table>\n'
    html += ('<tr><th>Op</th><th>Dtype</th><th>Direction</th>'
             '<th>Status</th><th>Worst RMS</th><th>Budget</th>'
             '<th>Headroom %</th></tr>\n')

    for r in data['budget']:
        op = r.get('op', '')
        dtype = r.get('dtype', '')
        direction = r.get('direction', '')
        passed = r.get('passed', '')
        worst = r.get('worst_rms', None)
        budget = r.get('budget', None)
        if isinstance(passed, str):
            is_pass = passed.lower() == 'true'
        else:
            is_pass = bool(passed)

        status_class = 'pass' if is_pass else 'fail'
        status_text = 'PASS' if is_pass else 'FAIL'

        if budget is not None and worst is not None:
            try:
                headroom = (1.0 - float(worst) / float(budget)) * 100
                headroom_str = f'{headroom:.1f}%'
            except (ValueError, ZeroDivisionError):
                headroom_str = 'N/A'
        else:
            headroom_str = 'N/A'

        worst_str = f'{float(worst):.2e}' if worst is not None else 'N/A'
        budget_str = f'{float(budget):.2e}' if budget is not None else 'N/A'

        html += (f'<tr><td>{_html_escape(op)}</td>'
                 f'<td>{_html_escape(dtype)}</td>'
                 f'<td>{_html_escape(direction)}</td>'
                 f'<td class="{status_class}">{status_text}</td>'
                 f'<td>{worst_str}</td>'
                 f'<td>{budget_str}</td>'
                 f'<td>{headroom_str}</td></tr>\n')

    html += '</table></div>\n'
    return html


def _generate_summary_from_sweeps(data):
    """Build summary when no error_budget.csv exists, using sweep data."""
    entries = []
    for (op, dtype), rows in sorted(data['precision'].items()):
        worst = max((r.get('rms_abs', 0) for r in rows), default=0)
        entries.append({
            'op': op, 'dtype': dtype, 'direction': 'fwd',
            'worst_rms': worst,
        })
    for (op, dtype), rows in sorted(data['backward'].items()):
        worst = max((r.get('grad_rms', 0) for r in rows), default=0)
        entries.append({
            'op': op, 'dtype': dtype, 'direction': 'bwd',
            'worst_rms': worst,
        })

    if not entries:
        return ''

    html = '<h2>Summary Table</h2>\n'
    html += '<p>No error_budget.csv found. Showing sweep results without pass/fail.</p>\n'
    html += '<div class="table-scroll"><table>\n'
    html += ('<tr><th>Op</th><th>Dtype</th><th>Direction</th>'
             '<th>Worst RMS</th></tr>\n')
    for e in entries:
        worst_str = f'{float(e["worst_rms"]):.2e}'
        html += (f'<tr><td>{_html_escape(e["op"])}</td>'
                 f'<td>{_html_escape(e["dtype"])}</td>'
                 f'<td>{_html_escape(e["direction"])}</td>'
                 f'<td>{worst_str}</td></tr>\n')
    html += '</table></div>\n'
    return html


HTML_TEMPLATE = """\
<!DOCTYPE html>
<html>
<head>
<title>Precision Analysis Report</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.js"></script>
<style>
  body { font-family: sans-serif; max-width: 1200px; margin: 0 auto; padding: 20px; }
  table { border-collapse: collapse; width: 100%; margin: 20px 0; }
  .table-scroll { max-width: 100%; overflow-x: auto; }
  th, td { border: 1px solid #ddd; padding: 8px; text-align: right; }
  th { background: #f5f5f5; }
  .pass { color: green; font-weight: bold; }
  .fail { color: red; font-weight: bold; }
  .chart-container { position: relative; width: 100%; max-width: 800px;
                     height: clamp(240px, 50vw, 400px); margin: 20px auto; }
  h1 { border-bottom: 2px solid #333; padding-bottom: 10px; }
  h2 { border-bottom: 1px solid #999; padding-bottom: 5px; margin-top: 40px; }
  .section { margin-bottom: 40px; }
  .empty-notice { color: #888; font-style: italic; }
</style>
</head>
<body>
<h1>Precision Analysis Report</h1>
{body}
<script>
{chart_js}
</script>
</body>
</html>
"""


def generate_report(csv_dir, output_path):
    data = load_csvs(csv_dir)

    body_parts = []
    chart_js_parts = []

    n_precision = len(data['precision'])
    n_fusion = len(data['fusion'])
    n_backward = len(data['backward'])
    n_budget = len(data['budget'])
    total = n_precision + n_fusion + n_backward + n_budget

    if total == 0:
        body_parts.append(
            '<p class="empty-notice">No CSV data found in '
            f'{_html_escape(csv_dir)}. Run sweep scripts with --csv-dir first.</p>')
    else:
        body_parts.append(
            f'<p>Data sources: {n_precision} precision, {n_fusion} fusion, '
            f'{n_backward} backward, {"yes" if n_budget else "no"} budget CSVs.</p>')

    summary = _generate_summary_table(data)
    if summary:
        body_parts.append('<div class="section">')
        body_parts.append(summary)
        body_parts.append('</div>')

    heatmaps = _generate_precision_heatmaps(data)
    if heatmaps:
        body_parts.append('<div class="section">')
        body_parts.append('<h2>Precision Heatmaps</h2>')
        body_parts.append(
            '<p>Each cell shows max relative error vs f64 ground truth.</p>')
        for h in heatmaps:
            body_parts.append(h)
        body_parts.append('</div>')

    fusion_charts = _generate_fusion_charts(data)
    if fusion_charts:
        body_parts.append('<div class="section">')
        body_parts.append('<h2>Fusion Comparison</h2>')
        body_parts.append(
            '<p>Grouped bars: fused (f32 intermediates) / mixed (reduction in f32) '
            '/ unfused (all in working dtype). All vs f64.</p>')
        for chart in fusion_charts:
            body_parts.append(chart['html'])
            chart_js_parts.append(chart['js'])
        body_parts.append('</div>')

    scatter_charts = _generate_scatter_charts(data)
    if scatter_charts:
        body_parts.append('<div class="section">')
        body_parts.append('<h2>Backward vs Forward</h2>')
        body_parts.append(
            '<p>Scatter plot: forward RMS error (x) vs backward gradient '
            'RMS error (y). Points above the diagonal indicate backward '
            'is noisier than forward.</p>')
        for chart in scatter_charts:
            body_parts.append(chart['html'])
            chart_js_parts.append(chart['js'])
        body_parts.append('</div>')

    # Sentinel replacement, not str.format: the template's CSS/JS braces are data. Fill the
    # script slot before inserting CSV text, which may contain {chart_js}.
    html = HTML_TEMPLATE.replace('{chart_js}', '\n'.join(chart_js_parts), 1)
    html = html.replace('{body}', '\n'.join(body_parts), 1)

    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    with open(output_path, 'w') as f:
        f.write(html)

    print(f"Report written to {output_path}")
    print(f"  {n_precision} precision heatmaps, {len(fusion_charts)} fusion charts, "
          f"{len(scatter_charts)} scatter plots")


def main():
    p = argparse.ArgumentParser(
        description='Generate HTML precision analysis report from sweep CSVs')
    p.add_argument('--csv-dir', required=True,
                   help='Directory containing CSV files from sweep scripts')
    p.add_argument('--output', '-o', default='precision_report.html',
                   help='Output HTML file path (default: precision_report.html)')
    args = p.parse_args()

    generate_report(args.csv_dir, args.output)


if __name__ == '__main__':
    main()
