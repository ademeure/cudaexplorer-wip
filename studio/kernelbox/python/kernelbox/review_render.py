"""Self-contained HTML renderers and payload lookups for MCP artifact bundles
(``scripts/kbox_mcp_artifact.py`` and the MCP server). Pure, and every user or LLM string is
escaped before use, so the output is injection-safe."""
from __future__ import annotations

import html
import json
import re


def find_report_b64(payload: dict) -> str | None:
    if not isinstance(payload, dict):
        return None
    ncu = payload.get("ncu") if isinstance(payload.get("ncu"), dict) else {}
    rb = ncu.get("report_b64") if isinstance(ncu, dict) else None
    if isinstance(rb, str) and rb:
        return rb
    emb = payload.get("embedded_report")
    if isinstance(emb, dict) and isinstance(emb.get("report_b64"), str):
        return emb["report_b64"]
    return None


def find_report_suffix(payload: dict) -> str:
    """``.ncu-rep`` or ``.ncu-repz``: Nsight 2025+ writes compressed reports and refuses them
    under the uncompressed name."""
    if not isinstance(payload, dict):
        return ".ncu-rep"
    for block in (payload.get("ncu"), payload.get("embedded_report")):
        # A review bundle keeps the report under ``embedded_report``; reading only ``ncu`` misnames
        # every bundled ``.ncu-repz``.
        name = block.get("filename") if isinstance(block, dict) else None
        if isinstance(name, str) and name.endswith(".ncu-repz"):
            return ".ncu-repz"
    return ".ncu-rep"


# A zlib stream from the evaluator can expand without limit: bound it at the transport ceiling
# (ncu_capture.MAX_REPORT_MAX_BYTES).
_MAX_REPORT_DECODED_BYTES = 50 * 1024 * 1024


def _bounded_inflate(packed_b64: str) -> bytes:
    """base64 -> zlib -> raw within the ceiling; strict base64."""
    import base64
    import zlib
    blob = base64.b64decode(packed_b64, validate=True)
    dec = zlib.decompressobj()
    out = dec.decompress(blob, _MAX_REPORT_DECODED_BYTES + 1)
    if len(out) > _MAX_REPORT_DECODED_BYTES or not dec.eof:
        raise ValueError(
            f"report decompresses past the {_MAX_REPORT_DECODED_BYTES}-byte "
            "ceiling")
    return out


def find_report_bytes(payload: dict) -> bytes | None:
    """The raw report bytes from ``report_b64`` or the opt-in ``report_zlib_b64``; separate keys
    so an exporter knowing only the first cannot write a zlib stream as a corrupt report."""
    import base64
    plain = find_report_b64(payload)
    if plain:
        return base64.b64decode(plain, validate=True)
    if not isinstance(payload, dict):
        return None
    for block in (payload.get("ncu"), payload.get("embedded_report")):
        packed = (block.get("report_zlib_b64") if isinstance(block, dict)
                  else None)
        if isinstance(packed, str) and packed:
            return _bounded_inflate(packed)
    return None


def _sass_from_disasm_list(disasm: object) -> str | None:
    """The first non-empty ``sass_text`` of the production ``disasm`` list."""
    if not isinstance(disasm, list):
        return None
    for entry in disasm:
        if isinstance(entry, dict):
            s = entry.get("sass_text")
            if isinstance(s, str) and s.strip():
                return s
    return None


_LEGACY_SASS_KEYPATHS = (("ncu", "disasm", "sass_text"), ("disasm", "sass_text"),
                         ("sass_text",), ("sass_excerpt",))


def find_sass(payload: dict, *,
              legacy_keypaths: tuple = _LEGACY_SASS_KEYPATHS) -> str | None:
    if not isinstance(payload, dict):
        return None
    # The real shape: a list, top-level or under ncu.
    ncu = payload.get("ncu") if isinstance(payload.get("ncu"), dict) else {}
    for disasm in (payload.get("disasm"), ncu.get("disasm")):
        s = _sass_from_disasm_list(disasm)
        if s is not None:
            return s
    # Legacy dict shapes.
    for keypath in legacy_keypaths:
        cur: object = payload
        ok = True
        for k in keypath:
            if isinstance(cur, dict) and k in cur:
                cur = cur[k]
            else:
                ok = False
                break
        if ok and isinstance(cur, str) and cur.strip():
            return cur
    return None


def md_inline(text: str) -> str:
    """Escape, then inline `code` and **bold**."""
    s = html.escape(text)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", s)
    return s


def md_to_html(text: str) -> str:
    """Headers, fenced code, bullet lists, inline code/bold, paragraphs."""
    out: list[str] = []
    in_code = False
    in_list = False
    buf: list[str] = []

    def _flush_para():
        if buf:
            out.append("<p>" + "<br>".join(buf) + "</p>")
            buf.clear()

    def _close_list():
        nonlocal in_list
        if in_list:
            out.append("</ul>")
            in_list = False

    for raw in (text or "").splitlines():
        line = raw.rstrip("\n")
        stripped = line.strip()
        if stripped.startswith("```"):
            _flush_para(); _close_list()
            out.append("</code></pre>" if in_code else '<pre class="code"><code>')
            in_code = not in_code
            continue
        if in_code:
            out.append(html.escape(line))
            continue
        if stripped[:2] in ("- ", "* "):
            _flush_para()
            if not in_list:
                out.append("<ul>"); in_list = True
            out.append(f"<li>{md_inline(stripped[2:])}</li>")
            continue
        _close_list()
        if line.startswith("### "):
            _flush_para(); out.append(f"<h4>{md_inline(line[4:])}</h4>")
        elif line.startswith("## "):
            _flush_para(); out.append(f"<h3>{md_inline(line[3:])}</h3>")
        elif line.startswith("# "):
            _flush_para(); out.append(f"<h2>{md_inline(line[2:])}</h2>")
        elif not stripped:
            _flush_para()
        else:
            buf.append(md_inline(line))
    if in_code:
        out.append("</code></pre>")
    _close_list()
    _flush_para()
    return "\n".join(out)


def lens_card_html(lens: dict) -> str:
    if not isinstance(lens, dict) or not lens.get("bound"):
        return ""
    bound = html.escape(str(lens.get("bound", "")))
    conf = html.escape(str(lens.get("confidence", "")))
    head = html.escape(str(lens.get("headline", "")))
    # ``or []``: a null field must not crash; agents author these lenses.
    ev = "".join(f"<li>{html.escape(str(e))}</li>" for e in (lens.get("evidence") or []))
    lv = "".join(f"<li>{html.escape(str(l))}</li>" for l in (lens.get("suggested_levers") or []))
    cv = "".join(f"<li>{html.escape(str(c))}</li>" for c in (lens.get("caveats") or []))
    parts = [f'<div class="card lens"><div class="badge">{bound} · {conf}</div>',
             f'<p class="headline">{head}</p>']
    if ev:
        parts.append(f"<b>Evidence</b><ul>{ev}</ul>")
    if lv:
        parts.append(f"<b>Suggested levers</b><ul>{lv}</ul>")
    if cv:
        parts.append(f'<b>Caveats</b><ul class="caveat">{cv}</ul>')
    parts.append("</div>")
    return "\n".join(parts)


def comparison_card_html(cmp: dict) -> str:
    if not isinstance(cmp, dict) or not cmp.get("narrative"):
        return ""
    sp = cmp.get("duration_speedup")
    sp_html = (f'<div class="big">{sp:.2f}× duration</div>'
               if isinstance(sp, (int, float)) else "")
    deltas = cmp.get("metric_deltas") or {}

    def _cell(x):
        # Numbers compactly; anything else escaped.
        if isinstance(x, (int, float)) and not isinstance(x, bool):
            return f"{x:g}"
        return html.escape(str(x))

    def _row(k, d):
        ab = f"{_cell(d.get('a'))} → {_cell(d.get('b'))}"
        dv = d.get("delta")
        if isinstance(dv, (int, float)) and not isinstance(dv, bool):
            ab += f" <b>({dv:+g})</b>"        # only format a real numeric delta
        return f"<tr><th>{html.escape(str(k))}</th><td>{ab}</td></tr>"

    drows = "".join(_row(k, d) for k, d in deltas.items() if isinstance(d, dict))
    return ('<div class="card abcard"><div class="badge">A/B</div>'
            f'<p class="headline">{html.escape(str(cmp.get("transition", "")))}</p>'
            f'{sp_html}<p>{html.escape(str(cmp["narrative"]))}</p>'
            + (f"<table>{drows}</table>" if drows else "") + "</div>")


_BUNDLE_CSS = (
    "body{font:14px/1.5 -apple-system,Segoe UI,Roboto,sans-serif;max-width:900px;"
    "margin:2rem auto;padding:0 1rem;color:#1a1a1a;background:#fafafa}"
    "h1{margin-bottom:.2rem}.meta{color:#666;font-size:13px;margin:.3rem 0 1rem}"
    ".card{background:#fff;border:1px solid #e3e3e3;border-radius:8px;"
    "padding:1rem 1.2rem;margin:1rem 0}"
    ".lens{border-left:4px solid #d9534f}.lens .badge,.abcard .badge{"
    "display:inline-block;color:#fff;border-radius:4px;padding:2px 8px;"
    "font-weight:600;font-size:12px}.lens .badge{background:#d9534f}"
    ".abcard{border-left:4px solid #16a34a}.abcard .badge{background:#16a34a}"
    ".abcard .big{font-size:24px;font-weight:700;color:#16a34a;margin:.3rem 0}"
    ".headline{font-size:16px;font-weight:600;margin:.4rem 0}"
    "ul.caveat{color:#a94442}code{background:#f0f0f0;padding:1px 4px;border-radius:3px}"
    "pre.code{background:#272822;color:#f8f8f2;padding:.8rem;border-radius:6px;"
    "overflow:auto}pre{white-space:pre-wrap;word-break:break-word;margin:.3rem 0}"
    "table{border-collapse:collapse;width:100%}th{text-align:left;vertical-align:top;"
    "padding:.3rem .6rem;width:140px;color:#555}td{padding:.3rem .6rem}")


def render_bundle_html(bundle: dict, sources: dict) -> str:
    """Render a self-contained review page for a bundle. `sources` maps
    source_artifact_id → its full artifact JSON (for SASS); may be empty."""
    meta = bundle.get("metadata") if isinstance(bundle, dict) else None
    if not isinstance(meta, dict):                 # tolerate metadata: null
        meta = {}
    payload = bundle.get("payload") if isinstance(bundle, dict) else None
    if not isinstance(payload, dict):              # tolerate payload: null
        payload = {}
    title = html.escape(str(payload.get("title") or meta.get("label") or "Review"))
    state = html.escape(str(meta.get("review_state") or "pending"))
    reviewer = html.escape(str(meta.get("reviewer") or "—"))
    created = html.escape(str(meta.get("created_iso") or ""))
    bid = html.escape(str(meta.get("id") or ""))

    blocks = [f"<h1>{title}</h1>",
              f'<div class="meta">bundle <code>{bid}</code> · created {created} '
              f'· state <b>{state}</b> · reviewer {reviewer}</div>']

    blocks.append(comparison_card_html(payload.get("comparison")))

    analysis = payload.get("analysis_markdown")
    if isinstance(analysis, str) and analysis.strip():
        blocks.append('<div class="card"><h3>Analysis</h3>'
                      + md_to_html(analysis) + "</div>")

    for s in (payload.get("sources") or []):
        if not isinstance(s, dict):
            continue
        sid = html.escape(str(s.get("artifact_id", "")))
        label = html.escape(str(s.get("label") or s.get("kind") or sid))
        blocks.append(f'<h2>Source: {label} <code>{sid}</code></h2>')
        blocks.append(lens_card_html(s.get("blackwell_lens") or {}))
        summary = s.get("summary") if isinstance(s.get("summary"), dict) else {}
        rows = []
        for k in ("timings", "correctness", "ncu_compact", "ncu_metrics_csv_preview"):
            v = summary.get(k)
            if v:
                rows.append(f"<tr><th>{html.escape(k)}</th><td><pre>"
                            f"{html.escape(json.dumps(v, indent=2)[:4000])}</pre></td></tr>")
        if rows:
            blocks.append('<div class="card"><h3>Metrics</h3><table>'
                          + "".join(rows) + "</table></div>")
        # Only each source's own SASS: falling back to the bundle's
        # would show it under every source.
        sass = find_sass(sources.get(sid, {}).get("payload", {})) \
            if isinstance(sources.get(sid), dict) else None
        if isinstance(sass, str) and sass.strip():
            blocks.append('<div class="card"><h3>SASS</h3><pre class="code"><code>'
                          + html.escape(sass) + "</code></pre></div>")

    return (f"<!doctype html><html><head><meta charset='utf-8'>"
            f"<title>{title}</title><style>{_BUNDLE_CSS}</style></head>"
            f"<body>{''.join(blocks)}"
            f"<div class='meta'>KernelBox review.</div></body></html>")

