#!/usr/bin/env python3
"""Bake the live SASS ISA viewer into ONE self-contained static HTML file.

The exported page REUSES the real viewer front end unmodified -- the same
``viewer/index.html``, ``viewer/app.js`` and ``viewer/style.css`` the live
server ships -- and replays a SNAPSHOT of every GET the viewer makes against a
running instance, through a ``fetch`` shim installed before app.js runs.

Offline at full fidelity, because the schema is baked and rendering is
client-side: per-opcode browse and per-variant detail; the 128-bit ENCODING
view (labelled fields, value tables, sub-operands, shared bits, and the
branch_target / offset_when conditional readout); the modifier catalog and
per-variant modifier/operand exploration; search by mnemonic, opcode hex and
variant key; the attestation headline and per-variant matrix; coverage; the
pipe catalog.

Needs a backend, so each is MARKED in the page and never faked: live decode of
an arbitrary word (/api/decode) and the nvdisasm oracle compare (/api/disasm) --
the encoding view still renders every field, only the decode-vs-oracle pill
reads "static export"; assemble (/api/assemble); corpus kernel search
(/api/search, /api/kernel); witness sampling.

    python3 sass-isa/tools/export_static_viewer.py \
        --url http://127.0.0.1:8765 \
        --primary sm_103a --arch sm_100a \
        --arch-status 'sm_103a=final:stamped and attested' \
        --arch-status 'sm_100a=info:reference' \
        --expect-sha sm_103a=<sha256 of schemas/sm_103a/schema.json> \
        --attest-file sm_103a=sass-isa/schemas/sm_103a/corpus_attest.json \
        --out /tmp/sm_100a_103a_viewer.html

Start the viewer first (``uv run local.py --viewer``, or ``sass-isa/viewer/serve.py``),
with every arch to bake listed by /api/archs. The page's ES modules are inlined
through an import map, which needs ``node`` on PATH to parse them.

``--latency-root`` names the measured census folder that holds
``<arch>/latency.jsonl.gz``. By default it is the folder the live viewer reads:
``$WIKI_ISA_DATA``, else the repo's ``measured/data/isa``. An arch with no
latency file there is baked with an empty panel that says so, and the export
refuses only when the folder is missing or holds latency for none of the arches.

``--arch-status ARCH=TONE:TEXT`` (tone: final | wip | info) states in the page
what each baked arch IS, beside its content sha256, variant count and
corpus-decode headline. ``--expect-sha`` turns that identity into a CHECKED
claim: the export fails when the viewer served different bytes than the
artefact of record. ``--attest-file`` cross-reads the attestation artefact, so
the "--check-gold clean" phrasing appears only when ``gold_violations`` is
genuinely empty AND the attestation's ``schema_sha256`` genuinely names the
bytes being baked.

The byte budget defaults to 16 MB rendered (--max-bytes), the page limit of a hosted artifact. Schemas are
embedded gzip+base64 and inflated client-side with DecompressionStream, no
library; everything else is inline JSON. The script prints the rendered size and
fails when it exceeds the budget.
"""
from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import served_assets  # noqa: E402

VIEWER_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "viewer")


def measured_root() -> "str | None":
    """The measured census folder the live viewer reads: $WIKI_ISA_DATA, else the first
    measured/data/isa above this file."""
    env = (os.environ.get("WIKI_ISA_DATA") or "").strip()
    if env:
        return os.path.expanduser(env)
    d = os.path.dirname(os.path.abspath(__file__))
    while True:
        cand = os.path.join(d, "measured", "data", "isa")
        if os.path.isdir(cand):
            return cand
        if os.path.dirname(d) == d:
            return None
        d = os.path.dirname(d)

# Live-only endpoints replay as an honest refusal the viewer's own error paths render; never faked.
LIVE_MSG = ("live server required — this is a static export (arbitrary-word "
            "decode, nvdisasm oracle, assemble and corpus search "
            "need the backend)")

# Forced false in the baked /api/archs so the viewer greys panes it cannot serve offline.
LIVE_CAPS = ("corpus_search", "kernel", "ptx", "source", "witnesses",
             "variant_sample", "legality")


def http_get(url: str, timeout: int = 120):
    """GET url; return (status, bytes). Never raises on HTTP error status."""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()
    except Exception as e:  # noqa: BLE001
        print(f"  ! GET {url} failed: {e}", file=sys.stderr)
        return 0, b""


def get_json(base: str, path: str):
    """The parsed JSON at base/path, or None when the viewer does not serve it."""
    status, body = http_get(base.rstrip("/") + "/" + path.lstrip("/"))
    if status != 200 or not body:
        return None
    try:
        return json.loads(body)
    except json.JSONDecodeError:
        return None


def gzip_b64(obj) -> str:
    """Compact JSON -> gzip -> base64 (inflated client-side)."""
    raw = json.dumps(obj, separators=(",", ":")).encode()
    # mtime=0: the gzip timestamp was the only difference between two exports of the same artefacts,
    # so the page is reproducible and "rebuild and compare shas" works.
    return base64.b64encode(gzip.compress(raw, 9, mtime=0)).decode("ascii")


def load_latency(latency_root: str, arch: str) -> list:
    """Compact the measured latency ladder to what the panel shows."""
    path = os.path.join(latency_root, arch, "latency.jsonl.gz")
    if not os.path.isfile(path):
        return []
    out = []
    with gzip.open(path, "rt") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            out.append({
                "unit": r.get("unit"),
                "producer": r.get("producer"),
                "consumer": r.get("consumer"),
                "producer_op": r.get("producer_op"),
                "consumer_class": r.get("consumer_class"),
                "latency_cy": r.get("latency_cy"),
                "gpu": r.get("gpu"),
                "method": r.get("method"),
                "clean_cy": r.get("clean_cy"),
            })
    return out


def harvest(base: str, arches: list, primary: str, latency_root: str) -> dict:
    """Snapshot every GET the viewer makes, for every arch, from a live viewer."""
    snap = {"schema": {}, "json": {}, "attestByMnem": {}, "latency": {},
            "meta": {}, "primary": primary, "arches": arches, "routes": {}}

    def put_json(key, value):
        # A file or route this viewer does not serve stays out, so the page gets the 404 the live
        # viewer gives, not an empty 200.
        if value is not None:
            snap["json"][key] = value

    archs_payload = get_json(base, "api/archs")
    if not archs_payload:
        raise SystemExit(f"could not read {base}/api/archs — is the viewer up?")

    # Live-only capabilities off and no warming flag: a settled, offline-honest manifest.
    entries = {e["arch"]: e for e in archs_payload.get("archs", [])}
    for a in arches:
        e = entries.get(a)
        if e is None:
            raise SystemExit(f"{a} not served by {base} (see /api/archs)")
        for cap in LIVE_CAPS:
            if isinstance(e.get("capabilities"), dict):
                e["capabilities"][cap] = False
            if isinstance(e.get("features"), dict):
                e["features"][cap] = False
    archs_payload["corpus_warming"] = False
    # Only the exported arches in the picker.
    archs_payload["archs"] = [entries[a] for a in arches]
    archs_payload["current"] = primary
    snap["json"]["*|api:archs"] = archs_payload

    # Cross-arch bulk feeds (loaded once at boot).
    for ep in ("attest_matrix", "legality_matrix", "measured_matrix",
               "sampleable", "witness_defaults", "ptx_presence"):
        put_json(f"*|api:{ep}", get_json(base, f"api/{ep}"))

    # Per-arch schema (gzip+base64), aux assets and api feeds.
    aux_files = served_assets.STATIC_EXPORT
    mnems = set()
    for a in arches:
        status, body = http_get(f"{base}/schemas/{a}/schema.json")
        if status != 200 or not body:
            raise SystemExit(f"could not fetch schema for {a}")
        schema = json.loads(body)
        snap["schema"][a] = gzip_b64(schema)
        meta = schema.get("_meta") or {}
        snap["meta"][a] = {
            "arch": schema.get("arch"),
            "sha256": hashlib.sha256(body).hexdigest(),
            "bytes": len(body),
            "variants": len(schema.get("variants") or {}),
            "producer": meta.get("producer"),
            "nvdisasm": meta.get("nvdisasm"),
            "seed": meta.get("seed"),
            "attestation": entries[a].get("attestation"),
            # Withheld evidence with the server's reason: the page must say so, or an empty pane
            # reads as a broken export.
            "suppressed": entries[a].get("suppressed") or {},
        }
        for v in (schema.get("variants") or {}).values():
            if v.get("base_name"):
                mnems.add(v["base_name"])
        for f in aux_files:
            put_json(f"{a}|{f}", get_json(base, f"schemas/{a}/{f}"))
        for ep in ("modifier_order", "isa_forms", "sample_lines"):
            put_json(f"{a}|api:{ep}", get_json(base, f"api/{ep}?arch={urllib.parse.quote(a)}"))
        snap["latency"][a] = load_latency(latency_root, a)

    # Parameter-sensitive documents keyed by canonical URL; a missing optional one keeps its real
    # HTTP status.
    def snapshot_route(endpoint, **params):
        query = urllib.parse.urlencode(sorted(params.items()))
        path = "/api/" + endpoint + ("?" + query if query else "")
        status, body = http_get(base.rstrip("/") + path)
        if status == 0:
            raise SystemExit("export_static_viewer: failed to snapshot " + path)
        snap["routes"][path] = {"status": status, "body": base64.b64encode(gzip.compress(body, 9, mtime=0)).decode()}
    snapshot_route("timing_law")
    for a in arches:
        snapshot_route("atlas_index", arch=a)
        snapshot_route("atlas_bridge", arch=a)
        snapshot_route("timing_law", arch=a)
        snapshot_route("pipe_classes", arch=a)
        status, raw = http_get(f"{base}/schemas/{a}/schema.json")
        bases = dict.fromkeys(v.get("base_name") for v in json.loads(raw).get("variants", {}).values() if v.get("base_name"))
        for op in bases:
            snapshot_route("atlas", arch=a, op=op)
            snapshot_route("timing_law_op", arch=a, op=op)

    # Per-mnemonic attestation: hundreds of light lookups, run concurrently.
    from concurrent.futures import ThreadPoolExecutor
    ordered = sorted(mnems)

    def _one(m):
        return m, get_json(base, f"api/attest?mnemonic={urllib.parse.quote(m)}")
    with ThreadPoolExecutor(max_workers=16) as ex:
        for m, val in ex.map(_one, ordered):
            snap["attestByMnem"][m] = val

    return snap


def split_kv(spec: str, flag: str) -> tuple:
    """`ARCH=VALUE` -> (arch, value), split on the first `=` (values may contain one)."""
    if "=" not in spec:
        raise SystemExit(f"{flag}: expected ARCH=VALUE, got {spec!r}")
    arch, value = spec.split("=", 1)
    arch, value = arch.strip(), value.strip()
    if not arch or not value:
        raise SystemExit(f"{flag}: empty arch or value in {spec!r}")
    return arch, value


TONES = ("final", "wip", "info")


def build_status(snap: dict, status_specs: list, expect_specs: list,
                 attest_specs: list) -> dict:
    """Per-arch provenance banner data, every claim checked: --expect-sha fails on bytes other than
    the artefact of record (a wrong schema renders perfectly), and gold-clean is claimed only
    when the attestation names these bytes and records no violations."""
    out = {}
    arches = snap["arches"]

    for spec in status_specs:
        arch, value = split_kv(spec, "--arch-status")
        if arch not in arches:
            raise SystemExit(f"--arch-status: {arch} is not being exported")
        tone, _, text = value.partition(":")
        tone = tone.strip().lower()
        if tone not in TONES or not text.strip():
            raise SystemExit(
                f"--arch-status {arch}: expected TONE:TEXT with TONE in "
                f"{TONES}, got {value!r}")
        out.setdefault(arch, {})["tone"] = tone
        out[arch]["text"] = text.strip()

    for spec in expect_specs:
        arch, want = split_kv(spec, "--expect-sha")
        if arch not in arches:
            raise SystemExit(f"--expect-sha: {arch} is not being exported")
        got = snap["meta"][arch]["sha256"]
        if got != want.lower():
            raise SystemExit(
                f"--expect-sha {arch}: the viewer served sha256 {got}, but the "
                f"artefact of record is {want}. REFUSING to publish a page "
                f"whose banner would name bytes it does not carry.")
        out.setdefault(arch, {})["sha_checked"] = True
        print(f"[export]   {arch}: content sha256 CONFIRMED {got}",
              file=sys.stderr)

    for spec in attest_specs:
        arch, path = split_kv(spec, "--attest-file")
        if arch not in arches:
            raise SystemExit(f"--attest-file: {arch} is not being exported")
        try:
            with open(path) as fh:
                meta = (json.load(fh).get("_meta") or {})
        except (OSError, json.JSONDecodeError) as e:
            raise SystemExit(f"--attest-file {arch}: unreadable ({e})")
        served = snap["meta"][arch]["sha256"]
        if meta.get("schema_sha256") != served:
            raise SystemExit(
                f"--attest-file {arch}: the attestation was built against "
                f"{meta.get('schema_sha256')}, not the served schema {served}. "
                "Rebuild it (tools/corpus_attest.py build) before exporting.")
        if str(meta.get("arch") or "").lower() != arch.lower():
            raise SystemExit(
                f"--attest-file {arch}: artefact is stamped "
                f"{meta.get('arch')!r}")
        ent = out.setdefault(arch, {})
        ent["attest_file"] = os.path.basename(path)
        ent["source_class"] = meta.get("source_class")
        ent["gold_clean"] = (meta.get("gold_violations") == [])
        ent["cache"] = meta.get("cache")
        print(f"[export]   {arch}: attestation checked — source_class="
              f"{ent['source_class']}, gold_violations="
              f"{len(meta.get('gold_violations') or [])}", file=sys.stderr)

    return out


def inner_body(index_html: str) -> str:
    """index.html's <body> inner HTML minus the app.js tag: the Artifact host supplies its own
    wrapper."""
    lo = index_html.index("<body>") + len("<body>")
    hi = index_html.index("</body>")
    body = index_html[lo:hi]
    # Drop the external app.js module tag; it is inlined after the shim.
    marker = body.index('<script type="module"')
    return body[:marker]


def _package_modules(app_js: str) -> tuple[str, str]:
    """Inline a local module graph; AST spans preserve module scopes and literals."""
    import subprocess
    from pathlib import Path
    scan = """const fs=require('node:fs');
let acorn;try{acorn=require('internal/deps/acorn/acorn/dist/acorn')}catch(e){throw Error('Node embedded Acorn unavailable: '+e.message)}
const input=JSON.parse(fs.readFileSync(0,'utf8')),result={};
for(const [name,source] of Object.entries(input)){
 const ast=acorn.parse(source,{ecmaVersion:'latest',sourceType:'module'}),imports=[];
 for(const statement of ast.body)if(statement.source)imports.push({value:statement.source.value,start:statement.source.start,end:statement.source.end});
 const walk=node=>{if(!node||typeof node!=='object')return;
  if(node.type==='ImportExpression'||(node.type==='MetaProperty'&&node.meta.name==='import'))throw Error(name+': dynamic import/import.meta require explicit packaging');
  for(const value of Object.values(node)){if(Array.isArray(value))value.forEach(walk);else if(value&&typeof value==='object')walk(value)}
 };walk(ast);result[name]=imports;
}process.stdout.write(JSON.stringify(result));"""
    def parse(sources):
        result = subprocess.run(["node", "--expose-internals", "-e", scan],
                                input=json.dumps(sources), capture_output=True, text=True)
        if result.returncode:
            raise SystemExit("export_static_viewer: module parser failed (Node with embedded Acorn required): " + result.stderr)
        return json.loads(result.stdout)
    root = Path(VIEWER_DIR).resolve()
    def dependency(parent, specifier):
        url = urllib.parse.urlsplit(specifier)
        parent_path = urllib.parse.urlsplit(parent).path
        path = (root / parent_path).parent / urllib.parse.unquote(url.path)
        path = path.resolve()
        if url.scheme or url.netloc or not url.path.startswith(("./", "../")) or not path.is_relative_to(root):
            raise SystemExit("export_static_viewer: unsupported module dependency " + specifier)
        key = path.relative_to(root).as_posix()
        if url.query: key += "?" + url.query
        if url.fragment: key += "#" + url.fragment
        return key, path
    sources, imports, pending = {"app.js": app_js}, {}, ["app.js"]
    while pending:
        batch = pending; pending = []
        parsed = parse({key: sources[key] for key in batch})
        for key, edges in parsed.items():
            imports[key] = []
            for edge in edges:
                child, path = dependency(key, edge["value"])
                if child == "app.js":
                    raise SystemExit("export_static_viewer: entry module cannot be imported by a dependency")
                imports[key].append((edge, child))
                if child not in sources:
                    sources[child] = path.read_text(); pending.append(child)
    rewritten = {}
    for key, source in sources.items():
        for edge, child in sorted(imports[key], key=lambda item: item[0]["start"], reverse=True):
            source = source[:edge["start"]] + json.dumps("viewer/" + child) + source[edge["end"]:]
        rewritten[key] = source
    table = {"viewer/" + key: "data:text/javascript;base64," + base64.b64encode(source.encode()).decode()
             for key, source in rewritten.items() if key != "app.js"}
    return ('<script type="importmap">' + json.dumps({"imports": table}) + '</script>\n', rewritten["app.js"])


def _inline_classic_scripts(body: str) -> str:
    import re
    from pathlib import Path
    root = Path(VIEWER_DIR).resolve()
    def replace(match):
        src = match.group(1)
        path = (root / urllib.parse.urlsplit(src).path).resolve()
        if not path.is_relative_to(root) or urllib.parse.urlsplit(src).scheme:
            raise SystemExit("export_static_viewer: external classic script " + src)
        source = path.read_text()
        return '<script>' + re.sub(r'</script', r'<\\/script', source, flags=re.I) + '</script>'
    return re.sub(r'<script\s+src="([^"]+)"\s*>\s*</script>', replace, body)


def _feature_styles(index_html: str) -> str:
    from html.parser import HTMLParser
    from pathlib import Path
    class Styles(HTMLParser):
        def __init__(self):
            super().__init__(); self.paths = []
        def handle_starttag(self, tag, attrs):
            values = dict(attrs)
            if tag == "link" and values.get("rel") == "stylesheet":
                self.paths.append(values["href"])
    parser = Styles(); parser.feed(index_html)
    root = Path(VIEWER_DIR).resolve()
    result = []
    for href in parser.paths:
        rel = urllib.parse.urlsplit(href)
        path = (root / rel.path).resolve()
        if rel.scheme or rel.netloc or not path.is_relative_to(root):
            raise SystemExit("export_static_viewer: external stylesheet " + href)
        if path.name != "style.css":
            result.append(path.read_text())
    return "\n".join(result)


def build_html(snap: dict, out_path: str) -> None:
    with open(os.path.join(VIEWER_DIR, "index.html")) as fh:
        index_html = fh.read()
    with open(os.path.join(VIEWER_DIR, "style.css")) as fh:
        style_css = fh.read()
    with open(os.path.join(VIEWER_DIR, "app.js")) as fh:
        app_js = fh.read()

    # Injected ids must not exist in the viewer: an injected `archBanner` once shadowed the viewer's
    # own and silently erased the provenance banner. A duplicate id is silent, so it fails here.
    for injected in ("staticExportBanner", "exportArchBanner",
                     "measuredLatencyPanel"):
        for name, src in (("index.html", index_html), ("app.js", app_js)):
            if f'"{injected}"' in src or f"'{injected}'" in src \
                    or f'id="{injected}"' in src:
                raise SystemExit(
                    f"export_static_viewer: id {injected!r} already exists in "
                    f"viewer/{name} — the injected element would collide with "
                    "the viewer's own and be silently overwritten. Rename the "
                    "injected id.")

    import_map, app_js = _package_modules(app_js)
    style_css += "\n" + _feature_styles(index_html)
    body = _inline_classic_scripts(inner_body(index_html))

    # JSON parsed once at boot; the schema blobs stay base64, inflated lazily by the shim.
    snap_json = json.dumps(snap, separators=(",", ":"))

    extra_css = """
/* --- static-export chrome (added by tools/export_static_viewer.py) --- */
#staticExportBanner{position:sticky;top:0;z-index:5000;
  font:600 12px/1.4 ui-monospace,SFMono-Regular,Menlo,monospace;
  background:#1f3a5f;color:#dbeafe;padding:7px 14px;border-bottom:1px solid #2d5a8f}
#staticExportBanner b{color:#ffe08a}
#staticExportBanner .se-dim{opacity:.8;font-weight:400}
@media (prefers-color-scheme:light){#staticExportBanner{background:#e8f0fe;color:#1e3a5f;border-bottom:1px solid #b9cdf0}#staticExportBanner b{color:#8a5a00}}
:root[data-theme=light] #staticExportBanner{background:#e8f0fe;color:#1e3a5f;border-bottom:1px solid #b9cdf0}
:root[data-theme=light] #staticExportBanner b{color:#8a5a00}
:root[data-theme=dark] #staticExportBanner{background:#1f3a5f;color:#dbeafe;border-bottom:1px solid #2d5a8f}
#exportArchBanner{font:12px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace;
  background:#141821;color:#c9d4e4;border-bottom:1px solid #2b3446;padding:6px 14px}
#exportArchBanner .ab-row{display:flex;flex-wrap:wrap;align-items:baseline;gap:6px 10px;padding:3px 0}
#exportArchBanner .ab-row+.ab-row{border-top:1px dashed #2b3446}
#exportArchBanner .ab-arch{font-weight:700;color:#fff;min-width:62px}
#exportArchBanner .ab-pill{padding:1px 8px;border-radius:9px;font-weight:700;
  letter-spacing:.03em;text-transform:uppercase;font-size:10px;white-space:nowrap}
#exportArchBanner .ab-final{background:#1d4b2a;color:#a9edbd;border:1px solid #2f7a45}
#exportArchBanner .ab-wip{background:#5a4210;color:#ffe08a;border:1px solid #8a6a1d}
#exportArchBanner .ab-info{background:#20364f;color:#bcd6f5;border:1px solid #34557d}
#exportArchBanner .ab-kv{opacity:.9}
#exportArchBanner .ab-sep{opacity:.4}
#exportArchBanner .ab-sha{flex-basis:100%;opacity:.72;word-break:break-all;font-size:11px}
#exportArchBanner .ab-sha b{color:#ffe08a;font-weight:700}
#exportArchBanner .ab-sup{flex-basis:100%;font-size:11px;opacity:.85;color:#e8c98a}
#exportArchBanner .ab-sup b{color:#ffd9a0}
:root[data-theme=light] #exportArchBanner .ab-sup{color:#7a5410}
:root[data-theme=light] #exportArchBanner .ab-sup b{color:#5d3f08}
@media (prefers-color-scheme:light){#exportArchBanner .ab-sup{color:#7a5410}
  #exportArchBanner .ab-sup b{color:#5d3f08}}
@media (prefers-color-scheme:light){#exportArchBanner{background:#f2f5fb;color:#26364d;border-bottom:1px solid #ccd8ec}
  #exportArchBanner .ab-arch{color:#0f1b2c}
  #exportArchBanner .ab-final{background:#dcf3e3;color:#155c30;border-color:#8ecfa6}
  #exportArchBanner .ab-wip{background:#fdf0cf;color:#6b4c05;border-color:#d9b45c}
  #exportArchBanner .ab-info{background:#dfeaf9;color:#1c3557;border-color:#9dbde4}
  #exportArchBanner .ab-sha b{color:#8a5a00}}
:root[data-theme=light] #exportArchBanner{background:#f2f5fb;color:#26364d;border-bottom:1px solid #ccd8ec}
:root[data-theme=light] #exportArchBanner .ab-arch{color:#0f1b2c}
:root[data-theme=light] #exportArchBanner .ab-final{background:#dcf3e3;color:#155c30;border-color:#8ecfa6}
:root[data-theme=light] #exportArchBanner .ab-wip{background:#fdf0cf;color:#6b4c05;border-color:#d9b45c}
:root[data-theme=light] #exportArchBanner .ab-info{background:#dfeaf9;color:#1c3557;border-color:#9dbde4}
:root[data-theme=light] #exportArchBanner .ab-sha b{color:#8a5a00}
:root[data-theme=dark] #exportArchBanner{background:#141821;color:#c9d4e4;border-bottom:1px solid #2b3446}
#measuredLatencyPanel{margin:14px;border:1px solid var(--border,#334);border-radius:6px;
  overflow:hidden;font:13px/1.4 system-ui,sans-serif}
#measuredLatencyPanel>summary{cursor:pointer;padding:9px 13px;font-weight:600;
  background:var(--bg-2,#151a22);list-style:none}
#measuredLatencyPanel>summary::-webkit-details-marker{display:none}
#measuredLatencyPanel .ml-body{padding:10px 13px}
#measuredLatencyPanel .ml-tag{display:inline-block;margin-left:8px;padding:1px 7px;border-radius:9px;
  font:700 10px/1.5 ui-monospace,monospace;background:#2e5e3a;color:#b5eec2;letter-spacing:.04em}
#measuredLatencyPanel .ml-scroll{overflow-x:auto;max-width:100%}
#measuredLatencyPanel table{border-collapse:collapse;font:12px/1.4 ui-monospace,monospace;min-width:520px}
#measuredLatencyPanel th,#measuredLatencyPanel td{border-bottom:1px solid var(--border,#334);
  padding:4px 10px;text-align:left;white-space:nowrap}
#measuredLatencyPanel .ml-cy{text-align:right;font-weight:700;color:var(--accent,#7fd)}
#measuredLatencyPanel .ml-note{opacity:.75;font-size:11px;margin:4px 0 8px}
#measuredLatencyPanel .ml-arch{margin-top:12px;font-weight:700}
"""

    # The fetch shim and measured-latency panel, a classic script that runs before the deferred
    # app.js.
    bootstrap = r"""
(function () {
  "use strict";
  var SNAP = __SNAP__;
  var PRIMARY = SNAP.primary;
  var schemaCache = {};            // arch -> inflated schema JSON string

  function j(obj, status) {
    return new Response(obj == null ? "" : JSON.stringify(obj),
      { status: status || 200, headers: { "Content-Type": "application/json" } });
  }
  function notFound() { return new Response("", { status: 404 }); }
  function live() {
    return j({ ok: false, available: false, error: SNAP.liveMsg }, 200);
  }

  async function inflate(b64) {
    var bin = Uint8Array.from(atob(b64), function (c) { return c.charCodeAt(0); });
    var stream = new Blob([bin]).stream().pipeThrough(new DecompressionStream("gzip"));
    return await new Response(stream).text();
  }
  async function schemaResponse(arch) {
    if (schemaCache[arch] === undefined) {
      var b64 = SNAP.schema[arch];
      schemaCache[arch] = b64 ? await inflate(b64) : null;
    }
    var s = schemaCache[arch];
    if (s == null) return notFound();
    return new Response(s, { status: 200,
      headers: { "Content-Type": "application/json" } });
  }

  // Resolve a request to a baked response. Returns a Promise<Response|null>;
  // null means "not ours" (should never happen for same-origin here).
  async function resolve(url, method) {
    var u;
    try { u = new URL(url, location.href); } catch (e) { return notFound(); }
    var p = u.pathname;
    var q = u.searchParams;

    if (method && method.toUpperCase() === "POST") return live();

    var m;
    // schemas/<arch>/<file>
    m = p.match(/schemas\/([^/]+)\/([^/]+)$/);
    if (m) {
      var arch = m[1], file = m[2];
      if (file === "schema.json") return await schemaResponse(arch);
      var key = arch + "|" + file;
      return (key in SNAP.json) ? j(SNAP.json[key]) : notFound();
    }
    // /api/<ep>
    m = p.match(/(?:^|\/)api\/([a-z_]+)$/);
    if (m) {
      var ep = m[1];
      // v= is the page's data version (app/nav.js fetchJson), which no route reads and no snapshot holds
      var ordered = new URLSearchParams(q); ordered.delete("v"); ordered.sort();
      var routeKey = "/api/" + ep + (ordered.toString() ? "?" + ordered.toString() : "");
      var route = (SNAP.routes || {})[routeKey];
      if (route) return new Response(await inflate(route.body),
        {status: route.status, headers: {"Content-Type": "application/json"}});
      if (["atlas_resolve", "atlas_rw"].indexOf(ep) >= 0) return live();
      if (ep === "attest") {
        var mn = q.get("mnemonic");
        if (mn != null) {
          return (mn in SNAP.attestByMnem)
            ? j(SNAP.attestByMnem[mn]) : j({ ok: true, available: false });
        }
        return live();                       // attest?hex= is a live probe
      }
      // decode/disasm/assemble/upload/search/kernel/...
      if (["decode", "disasm", "assemble", "upload", "search", "kernel",
           "cross_decode",
           "modcombo_synth", "suggest", "witness", "modifier_witness",
           "value_diff", "flag_compat"].indexOf(ep) >= 0) return live();
      var arch2 = q.get("arch");
      var gkey = (arch2 ? arch2 : "*") + "|api:" + ep;
      if (gkey in SNAP.json) return j(SNAP.json[gkey]);
      var star = "*|api:" + ep;
      if (star in SNAP.json) return j(SNAP.json[star]);
      return notFound();
    }
    // bare <file>.json  (primary arch)
    m = p.match(/([^/]+\.json)$/);
    if (m) {
      var f = m[1];
      if (f === "schema.json") return await schemaResponse(PRIMARY);
      var pk = PRIMARY + "|" + f;
      return (pk in SNAP.json) ? j(SNAP.json[pk]) : notFound();
    }
    // examples/trivial/... cubins etc. — live asset
    if (/examples\/trivial\//.test(p)) return notFound();
    return notFound();
  }

  var realFetch = window.fetch ? window.fetch.bind(window) : null;
  window.fetch = function (input, init) {
    var url = (typeof input === "string") ? input
      : (input && input.url) ? input.url : String(input);
    var method = (init && init.method)
      || (input && input.method) || "GET";
    // Same-origin app data only: everything the viewer asks for is baked. A
    // truly external URL (there are none under the artifact CSP) would 404.
    return resolve(url, method);
  };

  // --- custom MEASURED-LATENCY panel (baked latency.jsonl.gz) --------------
  function esc(s) { return String(s == null ? "" : s)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;"); }
  function latencyTable(rows) {
    if (!rows || !rows.length) return "<div class='ml-note'>no measured latency for this arch</div>";
    var gpu = rows[0].gpu || "?";
    var body = rows.map(function (r) {
      return "<tr><td>" + esc(r.unit) + "</td><td>" + esc(r.producer_op)
        + " &rarr; " + esc(r.consumer_class) + "</td><td class='ml-cy'>"
        + esc(r.latency_cy) + "</td><td>" + esc((r.clean_cy || []).join(", "))
        + "</td></tr>";
    }).join("");
    return "<div class='ml-note'>GPU " + esc(gpu)
      + " &middot; " + esc(rows[0].method || "") + "</div>"
      + "<div class='ml-scroll'><table><thead><tr><th>unit</th><th>producer &rarr; consumer</th>"
      + "<th class='ml-cy'>latency (cy)</th><th>clean gaps (cy)</th></tr></thead><tbody>"
      + body + "</tbody></table></div>";
  }
  function mountLatency() {
    var host = document.getElementById("measuredLatencyPanel");
    if (!host) return;
    var arches = SNAP.arches || [];
    var any = arches.some(function (a) { return (SNAP.latency[a] || []).length; });
    var html = "<summary>Measured Latency <span class='ml-tag'>MEASURED &middot; real silicon</span></summary>"
      + "<div class='ml-body'>";
    if (!any) {
      html += "<div class='ml-note'>No measured latency data was baked for these arches.</div>";
    } else {
      html += "<div class='ml-note'>Producer&rarr;consumer result latency measured by value-fuzz "
        + "gap ladder on real hardware &mdash; NOT modeled. Distinct from the (live-only) "
        + "scheduler pane.</div>";
      arches.forEach(function (a) {
        html += "<div class='ml-arch'>" + esc(a) + "</div>" + latencyTable(SNAP.latency[a] || []);
      });
    }
    host.innerHTML = html + "</div>";
  }

  // --- per-arch provenance banner (what each baked arch IS) --------------
  function nfmt(n) {
    return (typeof n === "number")
      ? n.toLocaleString("en-US") : esc(n);
  }
  function archRow(a) {
    var m = SNAP.meta[a] || {};
    var st = (SNAP.status || {})[a] || {};
    var at = m.attestation || {};
    var tone = ({ final: "ab-final", wip: "ab-wip", info: "ab-info" })[st.tone]
      || "ab-info";
    var bits = [];
    if (m.variants != null) bits.push(nfmt(m.variants) + " variants");
    if (at.pct != null) {
      var pct = at.complete ? "100%" : at.pct.toFixed(4) + "%";
      var line = "corpus decode " + pct + " (" + nfmt(at.rows_decoded) + "/"
        + nfmt(at.rows_total) + " rows";
      if (at.source_class) line += ", " + esc(at.source_class);
      if (st.gold_clean === true) line += ", --check-gold clean";
      bits.push(line + ")");
    } else {
      bits.push("corpus attestation: no claim");
    }
    var html = "<div class='ab-row'><span class='ab-arch'>" + esc(a) + "</span>"
      + (st.text ? "<span class='ab-pill " + tone + "'>" + esc(st.text) + "</span>" : "")
      + bits.map(function (b) { return "<span class='ab-kv'>" + b + "</span>"; })
            .join("<span class='ab-sep'>&middot;</span>");
    html += "<div class='ab-sha'>content sha256 <b>" + esc(m.sha256 || "?")
      + "</b>" + (st.sha_checked ? " (verified against the artefact of record)" : "")
      + "</div>";
    // Withheld evidence, in the server's own words. Silence here is what
    // makes fail-closed look identical to "this export is broken".
    var sup = m.suppressed || {};
    var supKeys = Object.keys(sup);
    if (supKeys.length) {
      html += "<div class='ab-sup'>withheld (fail-closed, not an error): "
        + supKeys.map(function (k) {
            return "<b>" + esc(k) + "</b> — no claim; " + esc(sup[k]);
          }).join(" &middot; ") + "</div>";
    }
    html += "</div>";
    return html;
  }
  function mountArchBanner() {
    var host = document.getElementById("exportArchBanner");
    if (!host) return;
    host.innerHTML = (SNAP.arches || []).map(archRow).join("");
  }

  function mountBanner() {
    var b = document.getElementById("staticExportBanner");
    if (!b) return;
    var metas = (SNAP.arches || []).map(function (a) {
      var m = SNAP.meta[a] || {};
      var at = m.attestation || {};
      var pct = (at.pct != null)
        ? (at.complete ? "100%" : at.pct.toFixed(4) + "%") : "n/a";
      return esc(a) + " " + pct + " (" + esc((m.sha256 || "").slice(0, 12)) + ")";
    }).join(" · ");
    b.innerHTML = "<b>STATIC EXPORT</b> — browse, detail, the 128-bit encoding view, "
      + "search &amp; attestation are fully live from baked schema data. "
      + "<span class='se-dim'>Live-only (need the backend): arbitrary-word decode, "
      + "nvdisasm oracle, assemble, scheduler, corpus search — shown as "
      + "“static export” where they appear. Baked: " + metas + "</span>";
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", function () {
      mountBanner(); mountArchBanner(); mountLatency();
    });
  } else { mountBanner(); mountArchBanner(); mountLatency(); }
})();
"""
    bootstrap = bootstrap.replace("__SNAP__", snap_json)
    # Guard against </script> in data.
    bootstrap = bootstrap.replace("</script>", "<\\/script>")

    parts = [
        '<style id="viewer-inline-style">\n', style_css, "\n",
        extra_css, "\n</style>\n",
        '<div id="staticExportBanner"></div>\n',
        '<div id="exportArchBanner"></div>\n',
        body,
        # Collapsed: an open panel pushed the browse UI below the fold.
        '<details id="measuredLatencyPanel"></details>\n',
        '<script>\n', bootstrap, '\n</script>\n',
        import_map, '<script type="module">\n', app_js, '\n</script>\n',
    ]
    with open(out_path, "w") as fh:
        for p in parts:
            fh.write(p)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8765",
                    help="running viewer to snapshot (default :8765, the viewer's own default)")
    ap.add_argument("--primary", default="sm_103a")
    ap.add_argument("--arch", action="append", default=[],
                    help="additional arch(es) beyond --primary")
    ap.add_argument("--arch-status", action="append", default=[],
                    metavar="ARCH=TONE:TEXT",
                    help="provenance pill for an arch; TONE in final|wip|info "
                         "(e.g. 'sm_100a=wip:composition in progress')")
    ap.add_argument("--expect-sha", action="append", default=[],
                    metavar="ARCH=SHA256",
                    help="fail unless the viewer serves exactly these bytes")
    ap.add_argument("--attest-file", action="append", default=[],
                    metavar="ARCH=PATH",
                    help="attestation artefact to cross-check (its "
                         "schema_sha256 must name the served schema); enables "
                         "the '--check-gold clean' phrasing when it is clean")
    ap.add_argument("--latency-root", metavar="DIR",
                    help="measured census folder holding <arch>/latency.jsonl.gz (default: the "
                         "folder the live viewer reads, $WIKI_ISA_DATA, else the repo's "
                         "measured/data/isa); an arch without the file gets a labelled empty panel")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-bytes", type=int, default=16 * 1024 * 1024)
    a = ap.parse_args()

    arches = [a.primary] + [x for x in a.arch if x != a.primary]
    # Checked before the snapshot. An arch without a latency file is baked with a panel that says so,
    # even when no requested arch has one, but a root that is missing, or that holds no
    # <arch>/latency.jsonl.gz for any arch at all, is not a measured census folder.
    latency_root = a.latency_root or measured_root()
    if not latency_root or not os.path.isdir(latency_root):
        raise SystemExit(f"export_static_viewer: latency root {latency_root or '(none found)'} is "
                         "not a directory; pass --latency-root or set WIKI_ISA_DATA to the "
                         "measured census folder that holds <arch>/latency.jsonl.gz")
    if not any(os.path.isfile(os.path.join(latency_root, d, "latency.jsonl.gz"))
               for d in os.listdir(latency_root)):
        raise SystemExit(f"export_static_viewer: {latency_root} holds no <arch>/latency.jsonl.gz "
                         "at all, so it is not a measured census folder; pass --latency-root")
    unmeasured = [x for x in arches
                  if not os.path.isfile(os.path.join(latency_root, x, "latency.jsonl.gz"))]
    if unmeasured:
        print(f"[export] no measured latency for {unmeasured} under {latency_root}; their panel "
              "says so", file=sys.stderr)
    print(f"[export] snapshotting {arches} from {a.url}", file=sys.stderr)
    snap = harvest(a.url, arches, a.primary, latency_root)
    snap["liveMsg"] = LIVE_MSG
    snap["status"] = build_status(snap, a.arch_status, a.expect_sha,
                                  a.attest_file)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    build_html(snap, a.out)
    size = os.path.getsize(a.out)
    print(f"[export] wrote {a.out}  ({size/1e6:.2f} MB)", file=sys.stderr)
    for arch in arches:
        m = snap["meta"][arch]
        at = m.get("attestation") or {}
        pct = ("100% (complete)" if at.get("complete")
               else (f"{at['pct']:.4f}%" if at.get("pct") is not None else "n/a"))
        print(f"[export]   {arch}: {m['variants']} variants, decode {pct}, "
              f"sha {m['sha256'][:12]}", file=sys.stderr)
    if size > a.max_bytes:
        print(f"[export] ERROR: {size} bytes exceeds --max-bytes {a.max_bytes}",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
