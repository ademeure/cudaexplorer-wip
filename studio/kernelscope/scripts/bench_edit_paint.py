"""Edit-to-painted-SASS probe: one edit per sample, timed on the page's own clock.

Each sample puts a fresh 32-bit constant into the source, so the SASS pane can be watched for that immediate.
It records the keystroke (setText), every /api/ and data/ request from the Resource Timing buffer (start,
first byte, end, bytes), the replies' server timing fields, the first moment #sass holds the new immediate
(MutationObserver, then two animation frames for the paint), kscope:loop, and the main thread's busy time
(CDP Performance.getMetrics TaskDuration/ScriptDuration/LayoutDuration deltas).
"""
import argparse, json, re, secrets, sys, time
from pathlib import Path

PROBE = r"""
(() => {
  const P = window.__probe = {ev: [], want: null, seen: null, painted: null};
  const ev = (type, detail) => P.ev.push({type, t: performance.now(), detail});
  document.addEventListener("kscope:loop", () => ev("loop"));
  document.addEventListener("kscope:result", (e) => ev("result", {kind: (e.detail || {}).kind}));
  const watch = () => {
    const el = document.getElementById("sass");
    if (!el) { setTimeout(watch, 200); return; }
    new MutationObserver(() => {
      if (!P.want || P.seen) return;
      if (el.textContent.toLowerCase().includes(P.want)) {
        P.seen = performance.now();
        requestAnimationFrame(() => requestAnimationFrame(() => { P.painted = performance.now(); }));
      }
    }).observe(el, {childList: true, subtree: true, characterData: true});
  };
  watch();
  performance.setResourceTimingBufferSize(5000);
})();
"""

MID_LINE = re.compile(r"x \*= 0x[0-9a-f]+u;  // probe")
SASS_ANCHOR = "LDS $u[2], [$s+0x4]"
SASS_LINE = re.compile(r"\n\s*IADD3 \$u\[3\], PT, PT, \$imax, 0x[0-9a-f]+, RZ +// probe")


def fresh32():
    return (secrets.randbits(30) << 1) | 0x40000001   # odd, 31 bits set high so it never prints short


def edit(kind, text, c):
    if kind == "cuda":
        out = MID_LINE.sub(f"x *= {c:#x}u;  // probe", text, count=1)
    else:
        line = f"\n        IADD3 $u[3], PT, PT, $imax, {c:#x}, RZ    // probe"
        if SASS_LINE.search(text):
            out = SASS_LINE.sub(line, text, count=1)
        else:
            head, anchor, tail = text.partition(SASS_ANCHOR)
            rest, nl, more = tail.partition("\n")
            out = head + anchor + rest + line + nl + more
    assert out != text, "edit changed nothing"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--token", help="file holding the door's owner token")
    ap.add_argument("--kind", choices=("cuda", "sass"), default="cuda")
    ap.add_argument("--source", help="CUDA source for --kind cuda (put on an 'empty' kernel)")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--idle", type=float, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--rows-first", action="store_true", help="prototype: draw SASS rows before their column answers")
    ap.add_argument("--cpuprofile", action="store_true", help="sample the page's JS per edit and print the top self times")
    ap.add_argument("--stale-min", type=int, default=None, help="prototype: the page's STALE_MIN_MS")
    ap.add_argument("--burst", type=int, default=0, help="an earlier edit this many ms before the measured one")
    a = ap.parse_args()
    from playwright.sync_api import sync_playwright
    base = a.base if a.base.endswith("/") else a.base + "/"
    with sync_playwright() as pw, a.out.open("a") as out:
        br = pw.chromium.launch()
        ctx = br.new_context(viewport={"width": 1500, "height": 950})
        ctx.add_init_script(PROBE)
        if a.token:
            door = base.rsplit("/lineinfo/", 1)[0] + "/"
            origin = "/".join(door.split("/")[:3])
            r = ctx.request.post(door + "_kg/login", data=json.dumps({"token": Path(a.token).read_text().strip()}),
                                 headers={"Content-Type": "application/json", "Origin": origin})
            assert r.status == 200, r.status
        page = ctx.new_page()
        page.set_default_timeout(180_000)
        replies = []

        def on_resp(resp):
            u = resp.url
            if "/api/" not in u or u.split("?")[0].endswith("/api/status"):
                return
            try:
                body = json.loads(resp.text())
            except Exception:
                body = None
            keep = {}
            if isinstance(body, dict):
                for k in ("ok", "server_ms", "elapsed_ms", "memo", "timings_ms", "serve_ms", "phase_a_stages"):
                    if k in body:
                        keep[k] = body[k]
                t = body.get("timings")
                if isinstance(t, dict):
                    keep["total_ms"] = t.get("total_ms")
                    keep["rollup"] = {k: (v or {}).get("ms") for k, v in (t.get("rollup") or {}).items()}
                    keep["host"] = (t.get("host") or {}).get("total_ms")
            replies.append({"url": u.split("/lineinfo/")[-1][:120], "wall": time.time(), **keep})
        page.on("response", on_resp)
        cdp = ctx.new_cdp_session(page)
        cdp.send("Performance.enable")
        page.goto(base + "index.html", wait_until="domcontentloaded")
        page.wait_for_function("window.KSettings && window.SrcView && window.LiveEdit && window.BuildProfile")

        def quiet(ms=1500, cap=300):
            page.wait_for_function("""(ms) => {
              const P = window.__probe, now = performance.now();
              const busy = (LiveEdit.isBusy && LiveEdit.isBusy()) || (window.LaunchPanel && LaunchPanel.isBusy && LaunchPanel.isBusy())
                || (BuildProfile.clockId && BuildProfile.clockId() != null);
              if (busy) { P.idleSince = null; return false; }
              if (P.idleSince == null) P.idleSince = now;
              return now - P.idleSince >= ms; }""", arg=ms, timeout=cap * 1000, polling=100)

        if a.stale_min is not None:
            page.evaluate(f"window.KSCOPE_STALE_MIN_MS = {a.stale_min}")
        if a.rows_first:
            page.evaluate("""() => { const orig = window.holdSass;
                window.holdSass = function (F, insns) { orig(F, insns); return false; }; }""")
        tpl = "empty" if a.kind == "cuda" else "sass_playground"
        name = f"probe_{a.kind}_{time.strftime('%H%M%S')}"
        page.wait_for_selector("#ksNewBtn:not([hidden])", state="visible")
        page.click("#ksNewBtn")
        page.click(f'#kcNew .kc-card[data-start="{tpl}"]')
        page.fill("#kcNewName", name)
        t = time.time()
        page.click("#kcNewCreate")
        page.wait_for_function("(n) => LiveEdit.subject && (LiveEdit.subject() || {}).name === n && LiveEdit.editable()"
                               " && SrcView.isReady() && !LiveEdit.isBusy()", arg=name, timeout=300_000)
        print(f"kernel_new {tpl}: {time.time() - t:.1f} s", flush=True)
        page.evaluate("""(idle) => { if (idle !== null) KSettings.set('edit.idleSeconds', idle); KSettings.set('edit.then', '');
            const cb = document.getElementById('edAuto'); if (cb && !cb.checked) { cb.checked = true; cb.dispatchEvent(new Event('change')); } }""",
                      a.idle)
        if a.kind == "cuda":
            src = Path(a.source).read_text().replace("x *= 0x7feb352du;", "x *= 0x7feb352du;  // probe", 1)
            page.evaluate("(s) => SrcView.setText(s)", src)
            time.sleep(1)
            quiet(2000)
            print("first build of the source done", flush=True)
        # one warm edit that is not recorded
        for n in range(-1, a.n):
            quiet(1500)
            time.sleep(0.5)
            c = fresh32()
            if a.burst:
                page.evaluate("(s) => SrcView.setText(s)", edit(a.kind, page.evaluate("() => SrcView.getText()"), fresh32()))
                time.sleep(a.burst / 1000)
            text = edit(a.kind, page.evaluate("() => SrcView.getText()"), c)
            if not a.burst:
                page.evaluate("() => { performance.clearResourceTimings(); }")
                replies.clear()
            if a.cpuprofile:
                cdp.send("Profiler.enable"); cdp.send("Profiler.setSamplingInterval", {"interval": 250}); cdp.send("Profiler.start")
            m0 = {m["name"]: m["value"] for m in cdp.send("Performance.getMetrics")["metrics"]}
            t0 = page.evaluate("""([s, want]) => { const P = window.__probe; P.ev = []; P.want = want; P.seen = null; P.painted = null;
                 const t = performance.now(); SrcView.setText(s); return t; }""", [text, f"{c:#x}"])
            dl = time.time() + 120
            while time.time() < dl:
                time.sleep(0.1)
                if page.evaluate("() => window.__probe.painted != null"):
                    break
            quiet(1200)
            if a.cpuprofile:
                prof = cdp.send("Profiler.stop")["profile"]
                dt = prof["timeDeltas"]; self_us = {}
                byid = {nd["id"]: nd for nd in prof["nodes"]}
                for sid, d in zip(prof["samples"], dt[1:] + [0]):
                    cf = byid[sid]["callFrame"]
                    key = f'{cf["functionName"] or "(anon)"} {cf["url"].rsplit("/", 1)[-1]}:{cf["lineNumber"] + 1}'
                    self_us[key] = self_us.get(key, 0) + d
                top = sorted(self_us.items(), key=lambda kv: -kv[1])[:30]
                print("  profile top self ms:", "; ".join(f"{k} {v / 1000:.1f}" for k, v in top), flush=True)
            m1 = {m["name"]: m["value"] for m in cdp.send("Performance.getMetrics")["metrics"]}
            probe = page.evaluate("""() => ({P: window.__probe, res: performance.getEntriesByType('resource')
                 .filter(r => /\\/(api|data)\\//.test(r.name)).map(r => ({u: r.name.split('/lineinfo/').pop().slice(0, 120),
                 s: r.startTime, fb: r.responseStart, e: r.responseEnd, enc: r.encodedBodySize, dec: r.decodedBodySize,
                 tr: r.transferSize}))})""")
            P = probe["P"]
            busy = {k: round(1000 * (m1.get(k, 0) - m0.get(k, 0)), 1)
                    for k in ("TaskDuration", "ScriptDuration", "LayoutDuration", "RecalcStyleDuration")}
            rec = {"label": a.label, "kind": a.kind, "n": n, "t0": t0,
                   "seen_ms": (P["seen"] - t0) if P["seen"] else None,
                   "painted_ms": (P["painted"] - t0) if P["painted"] else None,
                   "loop_ms": next((e["t"] - t0 for e in P["ev"] if e["type"] == "loop"), None),
                   "busy_ms": busy,
                   "res": [{"u": r["u"], "s": round(r["s"] - t0), "fb": round(r["fb"] - t0), "e": round(r["e"] - t0),
                            "enc": r["enc"], "dec": r["dec"]} for r in sorted(probe["res"], key=lambda r: r["s"])],
                   "replies": list(replies)}
            if n >= 0:
                out.write(json.dumps(rec) + "\n")
                out.flush()
            first = rec["res"][0] if rec["res"] else {}
            print(f"#{n} painted {rec['painted_ms'] and round(rec['painted_ms'])} ms, loop {rec['loop_ms'] and round(rec['loop_ms'])},"
                  f" first req at {first.get('s')} ({first.get('u', '')[:30]}), busy {busy}", flush=True)
            for r in rec["res"]:
                print(f"    {r['s']:6d} {r['fb']:6d} {r['e']:6d}  {r['dec'] or 0:9d}B  {r['u'][:90]}", flush=True)
        br.close()


if __name__ == "__main__":
    sys.exit(main())
