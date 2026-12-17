"""Check the edit loop's page rules in headless Chromium against a running serve (docs/perf/EDIT_LOOP.md section 14).

Each check drives the real page on a fresh kernel made from bench_edit_paint_mid.cu, with automatic builds on.

- idle: the default idle delay is 0.2 s, and a person's own stored delay is kept.
- columns: after an edit no sass_pane, bank-column sass_pipe head or profile_source read goes out before the paint,
  and each answer the reply brought equals the one the page's own request gets now (the request is sent again).
- typing: a half-typed source that fails to compile while typing goes on shows no error and keeps the listing; left
  alone, its error shows only once the editor has been idle for 0.5 s, and putting the last good text back lifts it.
- sass-typing: the same for a half-typed instruction in a __sass__ block (the sass_playground template), whose error
  is the inline SASS pre-pass's, not the compiler's.
- delay: after an automatic build that a newer edit can cancel and keep its worker, the default delay stays 0.2 s,
  and a person's own delay is kept (the 0.5 s after a build with an early run needs a GPU serve).
- burst: a typing burst with gaps of 300 ms saves one version, the last edit's.
- sweep: for each single-file demo and example, built for each --arch, the answers the reply brought equal the page's
  own requests' answers (the reply's arch is forced by rewriting the build request's body).

Screenshots go to --shots, at desktop and phone width.
"""
import argparse, json, re, secrets, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MID = Path(__file__).with_name("bench_edit_paint_mid.cu")
MID_LINE = re.compile(r"x \*= 0x[0-9a-f]+u;")

# In the page: each answer the build's reply brought (`cols`, its `columns`), against the request the page would send
# for the listing on screen, sent again now; and whether the page kept each one (AppLive.sassSeeded).
COMPARE = r"""
async (cols) => {
  const F = SassFlow.current(), flow = F && F.flow, insns = F && F.insns;
  if (!flow) return {error: "no listing on screen"};
  const drop = (o) => { if (!o || typeof o !== "object") return o; const c = Object.assign({}, o);
    for (const k of ["elapsed_ms", "server_ms", "timings", "timings_ms", "serve_ms", "sass_sha256"]) delete c[k]; return c; };
  const same = (a, b) => JSON.stringify(drop(a)) === JSON.stringify(drop(b));
  const out = {fn: SassPipeApi.funcName(), arch: AppLive.arch(), rows: insns.length, seeded: AppLive.sassSeeded(),
               sent: Object.keys(cols || {})};
  if (!cols || cols.function !== out.fn) return out;
  // a kernel with __sass__ blocks draws its patched rows, not the marker rows of the reply's view, and its columns
  // are asked for those rows: nothing of the reply's is read, and there is nothing to compare
  const A0 = AppLive.artifact(), F0 = A0 && A0.data && A0.data.functions && A0.data.functions[out.fn];
  if (!F0 || F0.flow !== flow) { out.other_listing = true; return out; }
  if (cols.sass_pane) {
    const body = AppLive.storedListing(flow, insns) || {insns: insns.map((i) => i.label != null ? {label: String(i.label)}
      : {idx: i.idx, sass: i.sass, ic: i.ic}), flow: {ctrl: flow.ctrl, blocks: flow.blocks, edges: flow.edges,
      calls: flow.calls, sb_deps: flow.sb_deps}};
    out.sass_pane = same(cols.sass_pane, await Panes.op("sass_pane", {}, {body: JSON.stringify(body)}));
  }
  if (cols.sass_pipe) {
    const whole = SassPipe.peek(flow, insns), r = cols.sass_pipe;
    const req = r.head ? Object.assign({}, (SassPipe.peekHead(flow, insns, r.n) || {}).req || whole?.req || {}, {head: r.n})
      : whole && whole.req;
    out.sass_pipe = !!req && same(r, await Panes.op("sass_pipe", {}, {body: JSON.stringify(req)}));
  }
  if (cols.profile_source) {
    const A = AppLive.artifact(), split = A.data.functions[out.fn].split_insns;
    const buf = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(NcuSource.identityOf(split)));
    const sha = [...new Uint8Array(buf)].map((b) => b.toString(16).padStart(2, "0")).join("");
    const name = String(A.file || "").replace(/\.json$/, "");
    const t = await Panes.httpPost("api/profile_source", {name, function: out.fn, sass_sha256: sha});
    out.profile_source = sha === cols.profile_source.sass_sha256 && same(cols.profile_source, t && t.json);
  }
  return out;
}
"""


def fresh32():
    return (secrets.randbits(30) << 1) | 0x40000001


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--shots", type=Path, required=True)
    ap.add_argument("--checks", default="idle,columns,typing,burst,delay,sass-typing")
    ap.add_argument("--arch", action="append", default=[])
    ap.add_argument("--limit", type=int, default=0, help="sweep at most this many sources per arch")
    ap.add_argument("--only", default="", help="sweep only sources whose path holds this text")
    a = ap.parse_args()
    a.shots.mkdir(parents=True, exist_ok=True)
    checks = set(a.checks.split(","))
    from playwright.sync_api import sync_playwright
    base = a.base if a.base.endswith("/") else a.base + "/"
    failures = []

    def check(ok, what):
        print(("PASS " if ok else "FAIL ") + what, flush=True)
        if not ok:
            failures.append(what)

    with sync_playwright() as pw:
        br = pw.chromium.launch()
        ctx = br.new_context(viewport={"width": 1500, "height": 950})
        page = ctx.new_page()
        page.set_default_timeout(180_000)
        page.add_init_script("performance.setResourceTimingBufferSize(5000)")
        replies = {"columns": None, "saved": set()}

        def on_response(resp):
            u = resp.url.split("?")[0]
            if not (u.endswith("/api/recompile") or u.endswith("/api/recompile_upgrade")):
                return
            try:
                body = resp.json()
            except Exception:
                return
            if u.endswith("/api/recompile") and body.get("upgrade_pending"):
                replies["columns"] = body.get("columns")
                # a kernel with __sass__ blocks draws its patched rows, not the reply's marker rows
                replies["blocks"] = body.get("inline_sass_blocks") or 0
            # a saved version names itself, whether a memo hit's recompile or an upgrade saved it
            vid = body.get("version_id") or (body.get("version") if isinstance(body.get("version"), str) else None)
            if body.get("ok") and vid:
                replies["saved"].add(vid)
        page.on("response", on_response)
        page.goto(base + "index.html", wait_until="domcontentloaded")
        page.wait_for_function("window.KSettings && window.SrcView && window.LiveEdit && window.SassPane")

        def quiet(ms=1500):
            page.wait_for_function("""(ms) => { const now = performance.now();
              if (LiveEdit.isBusy()) { window.__q = null; return false; }
              if (window.__q == null) window.__q = now; return now - window.__q >= ms; }""", arg=ms, polling=100)

        def new_kernel(text, start="empty"):
            page.click("#ksNewBtn")
            page.click(f'#kcNew .kc-card[data-start="{start}"]')
            name = "pagecheck_" + time.strftime("%H%M%S") + "_" + secrets.token_hex(2)
            page.fill("#kcNewName", name)
            page.click("#kcNewCreate")
            page.wait_for_function("(n) => (LiveEdit.subject() || {}).name === n && LiveEdit.editable() && "
                                   "SrcView.isReady() && !LiveEdit.isBusy()", arg=name)
            page.evaluate("""() => { KSettings.set('edit.then', '');
                const cb = document.getElementById('edAuto'); if (cb && !cb.checked) { cb.checked = true;
                cb.dispatchEvent(new Event('change')); } }""")
            if text is not None:
                page.evaluate("(s) => SrcView.setText(s)", text)
                time.sleep(0.5)
            quiet(2000)
            return name

        def set_text(t):
            page.evaluate("(s) => SrcView.setText(s)", t)

        def text():
            return page.evaluate("() => SrcView.getText()")

        # the moment the edit's immediate lands in #sass, on the page's clock (as bench_edit_paint.py watches)
        page.add_init_script("""(() => { const watch = () => { const el = document.getElementById('sass');
            if (!el) { setTimeout(watch, 200); return; }
            new MutationObserver(() => { const w = window.__want; if (w && window.__seen == null &&
              (el.textContent || '').toLowerCase().includes(w)) window.__seen = performance.now(); })
              .observe(el, {childList: true, subtree: true, characterData: true}); }; watch(); })()""")

        def wait_paint(c):
            page.evaluate("(w) => { window.__want = w; window.__seen = null; }", f"{c:#x}")
            page.wait_for_function("(w) => (document.getElementById('sass').textContent || '').toLowerCase().includes(w)",
                                   arg=f"{c:#x}", polling="raf")
            return page.evaluate("() => window.__seen != null ? window.__seen : performance.now()")

        def reads_before(t):
            """The column reads that started before page time ``t``, since the last clear."""
            return page.evaluate("""(t) => performance.getEntriesByType('resource').filter((r) => r.startTime < t)
                .map((r) => r.name.split('/api/').pop().split('?')[0])
                .filter((u) => ['sass_pane', 'sass_pipe', 'profile_source'].includes(u))""", t)

        mid = MID.read_text()
        page.wait_for_selector("#ksNewBtn:not([hidden])", state="visible")
        if "idle" in checks:
            check(page.evaluate("() => KSettings.get('edit.idleSeconds')") == 0.2, "idle: the default delay is 0.2 s")
            check(page.evaluate("() => KSettings.spec('edit.idleSeconds').min") == 0.2, "idle: the minimum is 0.2 s")
        name = new_kernel(mid)

        if "columns" in checks:
            for i in range(3):
                quiet(1200)
                c = fresh32()
                page.evaluate("() => performance.clearResourceTimings()")
                set_text(MID_LINE.sub(f"x *= {c:#x}u;", text(), count=1))
                early = reads_before(wait_paint(c))
                # the bank column's whole answer may go out before the rows land (sassbank.js ask: the head is in
                # hand), and the paint never waits for it; the head, sass_pane and profile_source never go out
                quiet(800)
                pipes = page.evaluate("() => performance.getEntriesByType('resource').filter((r) => "
                                      "r.name.split('?')[0].endsWith('/api/sass_pipe')).length")
                cmp = page.evaluate(COMPARE, replies["columns"])
                seeded = cmp.get("seeded") or {}
                early = [u for u in early if u != "sass_pipe"]
                check(not early and pipes <= 1, f"columns {i}: no column read before the paint ({early}, "
                                                f"{pipes} sass_pipe in all)")
                check(seeded.get("sass_pane") and seeded.get("sass_pipe") and seeded.get("profile_source"),
                      f"columns {i}: the reply seeded every column ({seeded})")
                check(all(cmp.get(k) is True for k in ("sass_pane", "sass_pipe", "profile_source")),
                      f"columns {i}: the reply's answers equal the page's own requests' ({cmp})")
            page.screenshot(path=str(a.shots / "columns-desktop.png"))
            page.set_viewport_size({"width": 390, "height": 844})
            time.sleep(1.0)
            page.screenshot(path=str(a.shots / "columns-phone.png"))
            try:                     # a phone shows one pane at a time: its SASS tab
                page.locator("button:has-text('SASS'), [role=tab]:has-text('SASS')").first.click(timeout=3000)
                time.sleep(0.5)
                page.screenshot(path=str(a.shots / "columns-phone-sass.png"))
            except Exception as e:
                print(f"  no SASS tab at phone width: {type(e).__name__}", flush=True)
            page.set_viewport_size({"width": 1500, "height": 950})
            time.sleep(0.5)

        if "typing" in checks:
            quiet(1500)
            good = text()
            rows0 = page.evaluate("() => document.querySelectorAll('#sass [data-idx], #sass .sass-row, #sass tr').length")
            broken = MID_LINE.sub("x *= ;", good, count=1)
            page.evaluate("""() => { window.__typing = {broken: false, markers: false, empty: false};
              window.__watch = setInterval(() => {
                if (document.body.classList.contains('src-broken')) window.__typing.broken = true;
                if (LiveEdit.compileError && LiveEdit.compileError()) window.__typing.markers = true;
                if (!(document.getElementById('sass').textContent || '').trim()) window.__typing.empty = true; }, 10); }""")
            set_text(broken)
            time.sleep(0.32)          # the build fired at 0.2 s; the person types on before 0.5 s of quiet
            c = fresh32()
            set_text(MID_LINE.sub(f"x *= {c:#x}u;", good, count=1))
            wait_paint(c)
            quiet(1200)
            seen = page.evaluate("() => { clearInterval(window.__watch); return window.__typing; }")
            check(not seen["broken"] and not seen["markers"], f"typing: a mid-word failure showed no error ({seen})")
            check(not seen["empty"], "typing: the listing stayed on screen")
            # left alone, the error shows, but not before 0.5 s of quiet
            last = text()                    # the last build's text
            t0 = page.evaluate("() => { window.__err = null; window.__w2 = setInterval(() => { if (window.__err == null &&"
                               " LiveEdit.compileError && LiveEdit.compileError()) window.__err = performance.now(); }, 5);"
                               " return performance.now(); }")
            set_text(MID_LINE.sub("x *= ;", last, count=1))
            page.wait_for_function("() => window.__err != null", timeout=30_000)
            t_err = page.evaluate("() => { clearInterval(window.__w2); return window.__err; }")
            check(t_err - t0 >= 495, f"typing: the error showed {t_err - t0:.0f} ms after the edit (at least 500)")
            check(page.evaluate("() => (document.getElementById('sass').textContent || '').trim().length > 0"),
                  "typing: the failed build left the last good listing")
            page.screenshot(path=str(a.shots / "typing-error.png"))
            # putting the last build's text back (an undo) starts no build, so the page itself lifts the error
            set_text(last)
            time.sleep(0.5)
            left = page.evaluate("""() => ({error: !!(LiveEdit.compileError && LiveEdit.compileError()),
                broken: document.body.classList.contains('src-broken'),
                status: (document.getElementById('edStatus').textContent || '').slice(0, 120)})""")
            check(not left["error"] and not left["broken"] and "compile error" not in left["status"],
                  f"typing: putting the last good text back lifts the error ({left})")
            page.screenshot(path=str(a.shots / "typing-restored.png"))
            set_text(good)
            quiet(1500)

        if "burst" in checks:
            def versions():
                return len(replies["saved"])

            quiet(1500)
            v0 = versions()
            for _ in range(6):
                set_text(MID_LINE.sub(f"x *= {fresh32():#x}u;", text(), count=1))
                time.sleep(0.3)
            c = fresh32()
            set_text(MID_LINE.sub(f"x *= {c:#x}u;", text(), count=1))
            wait_paint(c)
            quiet(2500)
            v1 = versions()
            check(v1 - v0 == 1, f"burst: a burst with 300 ms gaps saved {v1 - v0} version(s), want 1")
            check(f"{c:#x}" in page.evaluate("() => document.getElementById('sass').textContent.toLowerCase()"),
                  "burst: the last edit's rows are on screen")

        if "delay" in checks:
            # After an automatic build that a newer edit can cancel and keep its worker (any build on this CPU serve:
            # no early run, no project), the default delay stays 0.2 s, and a person's own delay is kept. The 0.5 s
            # after a build with an early run needs a GPU serve: a page made to believe it has one waits for a GPU.
            quiet(1500)
            delay = page.evaluate("() => LiveEdit.autoDelayMs ? LiveEdit.autoDelayMs() : null")
            check(delay == 200, f"delay: after a build that keeps its worker the default delay is {delay} ms, want 200")
            page.evaluate("() => KSettings.set('edit.idleSeconds', 0.7)")
            delay = page.evaluate("() => LiveEdit.autoDelayMs ? LiveEdit.autoDelayMs() : null")
            check(delay == 700, f"delay: a person's own delay is kept ({delay} ms, want 700)")
            page.evaluate("() => KSettings.reset('edit.idleSeconds')")

        if "sass-typing" in checks:
            new_kernel(None, start="sass_playground")
            anchor = "LDS $u[2], [$s+0x4]"
            good = text()

            def with_line(line):
                head, anc, tail = good.partition(anchor)
                rest, nl, more = tail.partition("\n")
                return head + anc + rest + "\n        " + line + nl + more

            def error_watch():
                page.evaluate("""() => { window.__err = null; window.__t0 = performance.now();
                  window.__w3 = setInterval(() => { if (window.__err == null && ((LiveEdit.compileError &&
                    LiveEdit.compileError()) || document.body.classList.contains('src-broken')))
                    window.__err = performance.now() - window.__t0; }, 5); }""")

            def error_at():
                return page.evaluate("() => { clearInterval(window.__w3); return window.__err; }")

            half = "IADD3 $u[3], PT, PT, $im"
            for i in range(2):
                quiet(1500)
                error_watch()
                set_text(with_line(half))
                time.sleep(0.32)
                set_text(with_line(f"IADD3 $u[3], PT, PT, $imax, {fresh32():#x}, RZ"))
                time.sleep(0.3)
                quiet(1500)
                seen = error_at()
                check(seen is None, f"sass-typing {i}: a half-typed instruction showed no error (first at {seen} ms)")
            quiet(1500)
            error_watch()
            set_text(with_line(half))
            page.wait_for_function("() => window.__err != null", timeout=30_000)
            t_err = error_at()
            check(t_err >= 495, f"sass-typing: the block's error showed {t_err:.0f} ms after the edit (at least 500)")
            page.screenshot(path=str(a.shots / "sass-typing-error.png"))
            set_text(good)
            quiet(1500)

        if a.arch:
            sources = sorted(p for p in list((ROOT / "studio/kernelscope/demos").rglob("*.cu")) +
                             list((ROOT / "studio/kernelscope/examples").rglob("*.cu"))
                             if "#include \"" not in p.read_text(errors="replace") and a.only in str(p))
            stats = {"built": 0, "seeded": 0, "equal": 0, "failed_build": 0}
            def forcing(arch):
                def force(route):
                    body = json.loads(route.request.post_data or "{}")
                    body["arch"] = arch
                    body.pop("gpu_type", None)       # the GPU picked in the header names its own arch
                    route.continue_(post_data=json.dumps(body))
                return force
            for arch in a.arch:
                page.route("**/api/recompile", forcing(arch))
                for src in sources[:a.limit or None]:
                    # the first build opens the source's function; the second, a comment apart, is the edit whose
                    # reply carries that function's columns
                    for _ in range(2):
                        quiet(800)
                        set_text(src.read_text(errors="replace") + f"\n// sweep {secrets.token_hex(4)}\n")
                        time.sleep(0.4)
                        quiet(1500)
                    ce = page.evaluate("() => !!(LiveEdit.compileError && LiveEdit.compileError())")
                    got = page.evaluate("() => AppLive.arch()")
                    if ce or got != arch:
                        stats["failed_build"] += 1
                        if stats["failed_build"] <= 3:
                            print(f"  not built: {src.relative_to(ROOT)} for {arch}: compile error {ce}, "
                                  f"arch on screen {got}", flush=True)
                        continue
                    stats["built"] += 1
                    cmp = page.evaluate(COMPARE, replies["columns"])
                    seeded = cmp.get("seeded") or {}
                    if cmp.get("other_listing") or replies.get("blocks"):
                        stats["patched"] = stats.get("patched", 0) + 1
                        continue
                    keys = [k for k in ("sass_pane", "sass_pipe", "profile_source") if k in cmp]
                    if any(seeded.get(k) for k in keys):
                        stats["seeded"] += 1
                    if keys and all(cmp[k] is True for k in keys):
                        stats["equal"] += 1
                    elif keys:
                        check(False, f"sweep {arch} {src.relative_to(ROOT)}: {cmp}")
                    elif stats["built"] - stats["seeded"] <= 3:
                        print(f"  no columns: {src.relative_to(ROOT)} for {arch}: {cmp}", flush=True)
                page.unroute("**/api/recompile")
                print(f"sweep {arch}: {stats}", flush=True)
        br.close()
    print(f"{len(failures)} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
