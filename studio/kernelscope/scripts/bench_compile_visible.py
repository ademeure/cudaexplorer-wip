"""Real HTTP/Chromium edit-to-paint samples, with PTX visible and full proofs.

Select immutable baseline/candidate packages through PYTHONPATH and use a new
--workdir for each. No GPU run is requested. Each source edit changes generated
code; a request/DOM observer records first new SASS and verified PTX after two
animation frames, not merely when the server says the build finished.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import threading
import time
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if not 1 <= args.repeats <= 20:
        parser.error("--repeats must be in 1..20")
    args.workdir.mkdir(parents=True, exist_ok=False)
    from lineinfo_split import pipeline
    from lineinfo_split.serve import make_server
    from playwright.sync_api import sync_playwright

    webui = Path(pipeline.__file__).resolve().parents[2] / "webui"
    server = make_server(port=0, webui_dir=str(webui), arch="sm_100a",
                         data_dir=str(args.workdir / "data"),
                         workdir=str(args.workdir / "build"))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    source = ('extern "C" __global__ void k(float *p) {\n'
              'int i=threadIdx.x; float x=p[i];\n'
              '#pragma unroll 32\n'
              'for(int j=0;j<32;j++) x=x*1.00001f+1.12f;\n'
              'p[i]=x; }\n')
    try:
        request = urllib.request.Request(base + "/api/recompile", method="POST",
            headers={"Content-Type": "application/json"}, data=json.dumps(dict(
                name="visible", source=source, arch="sm_100a", verify="full",
                nvcc_flags=["--no-fast-math"])).encode())
        started = time.perf_counter()
        with urllib.request.urlopen(request, timeout=180) as response:
            seeded = json.load(response)
        assert seeded.get("ok") and seeded.get("identical"), seeded
        print(json.dumps({"seed_ms": (time.perf_counter()-started)*1000}), flush=True)
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page(viewport={"width": 1720, "height": 1050})
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(base + "/index.html#kernel=visible.json")
            page.wait_for_function("window.LiveEdit && window.SrcView && SrcView.isReady() && "
                                   "SrcView.getText().includes('1.12f')", timeout=120000)
            page.evaluate("Panes.setPaneVisible('ptx', true); KSettings.set('edit.autoRecompile', false)")
            for sample in range(args.repeats):
                text = source.replace("1.12f", f"{sample+2}.12f")
                result = page.evaluate("""async text => {
                  const mark = performance.now(), rows = [];
                  const oldRender = renderSass;
                  renderSass = function(...args) {
                    const answer = oldRender.apply(this, args);
                    if (DATA && DATA.orig_source === text &&
                        document.querySelector('#sass [data-i]')) {
                      const verified = !!(DATA.equivalence && DATA.equivalence.identical);
                      requestAnimationFrame(() => requestAnimationFrame(() => rows.push({
                        ms: performance.now()-mark, verified,
                        sass_rows: document.querySelectorAll('#sass [data-i]').length,
                        ptx_rows: document.querySelectorAll('#ptx [data-i]').length
                      })));
                    }
                    return answer;
                  };
                  try {
                    SrcView.setText(text);
                    await LiveEdit.recompile();
                    await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
                    const requests = performance.getEntriesByType('resource')
                      .filter(r => r.startTime >= mark && r.name.includes('/api/recompile'))
                      .map(r => ({url:r.name, ms:r.responseEnd-mark, duration_ms:r.duration}));
                    return {rows, requests, elapsed_ms:performance.now()-mark,
                      identical:!!(DATA.equivalence && DATA.equivalence.identical),
                      words:Object.values(DATA.functions).flatMap(f => f.split_insns.filter(r => r.ic).map(r => r.ic)),
                      source:DATA.orig_source, ptx:DATA.ptx_source,
                      status:document.getElementById('edStatus').textContent};
                  } finally { renderSass = oldRender; }
                }""", text)
                assert result["source"] == text and result["identical"], result
                assert result["ptx"] and result["rows"], result
                assert any(r["verified"] and r["ptx_rows"] for r in result["rows"]), result
                assert not errors, errors
                result.pop("source")
                result.pop("ptx")
                words = result.pop("words")
                assert words, "no displayed instruction words to fingerprint"
                result["sass_sha256"] = hashlib.sha256("".join(words).encode()).hexdigest()
                print(json.dumps({"sample": sample, **result}), flush=True)
            page.screenshot(path=str(args.workdir / "verified.png"))
            browser.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


if __name__ == "__main__":
    main()
