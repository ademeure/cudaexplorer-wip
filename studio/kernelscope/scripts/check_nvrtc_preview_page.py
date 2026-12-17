# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["playwright==1.60.0"]
# ///
"""NVRTC's preview in a real page (docs/perf/EDIT_LOOP.md section 15), in headless Chromium against a running serve
whose preview is on (KSCOPE_NVRTC_PREVIEW=on, since it is off by default): an edit nvcc agrees with, a kernel nvcc
disagrees with, and one whose build watch and poll both fail until the poll gives up, with the upgrade's reply held
past that (the sequence in which the page once showed a preview as verified). `--only off`, against a serve left at the default, checks the
other side: edits of a kernel that would take a preview never show one, no build reply speaks of one, and the
builds' nvdisasm slot waits (timings.rollup["nvdisasm:slot_wait"]) are printed. `--only sass-edit` edits __sass__ blocks
(one instruction of the default starter, a half-typed instruction that fails and its repair, one instruction of a
sass_playground kernel) and fails on any frame from the keystroke to the patch's end where the SASS pane shows no rows.

It checks the preview's rule on every animation frame: rows of NVRTC's preview on screen always wear the preview
chip, and rows that are not nvcc's are never shown without it or beside a verified artifact. It takes a screenshot
at each stage into --shots and prints what each one shows.

    uv run studio/kernelscope/scripts/check_nvrtc_preview_page.py --base http://127.0.0.1:24311/ --shots DIR

--old-webui DIR serves the page scripts found in DIR instead of the serve's, to show how an older page behaves
against the same serve.
"""
import argparse, asyncio, json, secrets, sys, time
from pathlib import Path

from playwright.async_api import async_playwright

HEAD = '#include <cuda_fp16.h>\n'
BODY = '''
extern "C" __global__ void k(int* y, const int* x, const __half* h) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    int v = x[i] * K;
    y[i] = v + (int)__half2float(h[i]);
}
'''
# nvcc and NVRTC compile another constant: nvcc's view disagrees with the preview
NVRTC_K, NVCC_K = "0x2a2a2a3", "0x7070707"
DISAGREE = HEAD + f"#ifdef __CUDACC_RTC__\n#define K {NVRTC_K}\n#else\n#define K {NVCC_K}\n#endif\n" + BODY

# Every frame: what the SASS pane shows, whether its chip says "preview", and each frame that breaks the rule.
MONITOR = r"""
(() => {
  const W = window.__pv = { nvrtcOnly: null, bad: [], marks: [], t0: performance.now() };
  const chip = () => {
    const h = document.querySelector("#sassPane h2");
    const c = h ? getComputedStyle(h, "::after").content : "";
    return c && c !== "none" && c !== "normal" ? c.replace(/^"|"$/g, "") : "";
  };
  W.chip = chip;
  const tick = () => {
    try {
      const pane = document.getElementById("sassPane"), sass = document.getElementById("sass");
      if (typeof DATA !== "undefined" && DATA && DATA.preview) W.sawPreview = true;
      if (W.track) {
        // the SASS pane from a keystroke on: does it show rows, and which hold or veil marks it
        const p = document.getElementById("sassPane"), n = document.querySelectorAll("#sass .row").length;
        const none = !p || p.classList.contains("sass-wait") || n === 0;
        const st = (none ? "no rows" : "rows") + " (" + n + ")" + ["sass-held", "sass-wait", "insass-prev", "insass-veiled"]
          .filter((k) => p && p.classList.contains(k)).map((k) => " " + k).join("") +
          (none ? " | " + (document.getElementById("sass") || {}).innerText.replace(/\s+/g, " ").slice(0, 60) : "");
        if (none) W.noRows.push(Math.round(performance.now() - W.t0));
        if (st !== W.lastSt) { W.track.push({ t: Math.round(performance.now() - W.t0), st }); W.lastSt = st; }
      }
      if (pane && sass && typeof DATA !== "undefined" && DATA) {
        const rows = !pane.classList.contains("sass-wait") && !!sass.firstElementChild;
        // NVRTC's rows on screen: the constant only NVRTC compiles, or the rows of a preview artifact
        const shown = rows && (W.nvrtcOnly ? sass.innerText.toLowerCase().includes(W.nvrtcOnly) : !!DATA.preview);
        const c = chip(), marked = /preview/i.test(c);
        const verified = DATA.verified === true;
        if (shown && (!marked || verified)) {
          if (W.bad.length < 50) W.bad.push({ t: Math.round(performance.now() - W.t0), chip: c, verified });
        }
        const last = W.marks[W.marks.length - 1];
        if (!last || last.chip !== c || last.shown !== shown)
          W.marks.push({ t: Math.round(performance.now() - W.t0), chip: c, shown });
      }
    } catch (e) { /* the page is still loading */ }
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
})();
"""

STATE = r"""() => {
  const b = document.body.classList, p = document.getElementById("sassPane").classList;
  const F = typeof COMPILE_FUNCTIONS !== "undefined" && typeof FUNC !== "undefined" ? COMPILE_FUNCTIONS[FUNC] : null;
  return { chip: window.__pv.chip(), held: p.contains("sass-held"), hidden: p.contains("sass-wait"),
           sass: document.getElementById("sass").innerText.split("\n").filter((l) => /IMAD|IMUL/.test(l)).join(" | "),
           status: ((document.getElementById("edStatus") || {}).innerText || "").replace(/\s+/g, " ").slice(0, 140),
           preview: !!(DATA && DATA.preview), partial: !!(DATA && DATA.partial), verified: DATA ? DATA.verified : null,
           rows: F && F.split_insns ? F.split_insns.filter((r) => /IMAD|IMUL/.test(r.sass || "")).map((r) => r.sass).join(" | ") : "",
           bad: window.__pv.bad.length };
}"""


class Run:
    def __init__(self, page, shots: Path, label: str):
        self.page, self.shots, self.label, self.n = page, shots, label, 0
        self.report = []

    async def state(self):
        return await self.page.evaluate(STATE)

    async def shot(self, stage: str):
        self.n += 1
        path = self.shots / f"{self.label}-{self.n}-{stage}.png"
        st = await self.state()
        await self.page.screenshot(path=str(path))
        self.report.append({"stage": stage, "shot": path.name, **st})
        print(f"  [{self.label}] {stage}: chip={st['chip']!r} rows={st['rows']!r} verified={st['verified']} "
              f"preview={st['preview']} partial={st['partial']} held={st['held']} status={st['status']!r}", flush=True)
        return st

    async def until(self, js, arg=None, timeout=120):
        await self.page.wait_for_function(js, arg=arg, timeout=timeout * 1000, polling="raf")


async def new_kernel(page, name, template="empty"):
    await page.wait_for_selector("#ksNewBtn:not([hidden])", state="visible")
    await page.click("#ksNewBtn")
    await page.click(f'#kcNew .kc-card[data-start="{template}"]')
    await page.fill("#kcNewName", name)
    await page.click("#kcNewCreate")
    await page.wait_for_function("(n) => LiveEdit.subject && (LiveEdit.subject() || {}).name === n && LiveEdit.editable()"
                                 " && SrcView.isReady() && !LiveEdit.isBusy()", arg=name, timeout=300_000)
    await page.evaluate("""() => { KSettings.set('edit.then', '');
        const cb = document.getElementById('edAuto'); if (cb && !cb.checked) { cb.checked = true; cb.dispatchEvent(new Event('change')); } }""")


async def quiet(page, ms=1500, cap=300):
    await page.wait_for_function("""(ms) => {
      const W = window.__pv, now = performance.now();
      const busy = (LiveEdit.isBusy && LiveEdit.isBusy()) || (BuildProfile.clockId && BuildProfile.clockId() != null);
      if (busy) { W.idleSince = null; return false; }
      if (W.idleSince == null) W.idleSince = now;
      return now - W.idleSince >= ms; }""", arg=ms, timeout=cap * 1000, polling=100)


# the final artifact on screen: nvcc's rows, verified, no preview chip
FINAL = """(k) => typeof DATA !== 'undefined' && DATA && DATA.verified === true && !DATA.preview &&
  document.getElementById('sass').innerText.toLowerCase().includes(k) && !/preview/i.test(window.__pv.chip())"""
PREVIEW_ON = """(k) => typeof DATA !== 'undefined' && DATA && DATA.preview &&
  document.getElementById('sass').innerText.toLowerCase().includes(k)"""


async def agree(ctx, shots, stamp):
    """An edit nvcc agrees with: the preview shows with its chip, then nvcc's rows join in place, verified."""
    page = await ctx.new_page()
    await page.goto(BASE, wait_until="domcontentloaded")
    run = Run(page, shots, "agree")
    await new_kernel(page, f"pv_agree_{stamp}")
    first = "0x1234567"
    await page.evaluate("(s) => SrcView.setText(s)", HEAD + f"#define K {first}\n" + BODY)
    await run.until(FINAL, first, 180)
    await quiet(page)
    await run.shot("first-build-final")
    # hold the watch's whole view 2 s, so the preview stays long enough to photograph
    slow = {"on": True}

    async def hold(route):
        if slow["on"]:
            await asyncio.sleep(2.0)
        await route.continue_()
    await page.route("**/api/build_watch*", hold)
    k = f"{(secrets.randbits(26) << 1) | 0x10000001:#x}"
    await page.evaluate("() => { window.__pv.nvrtcOnly = null; window.__pv.bad = []; window.__pv.marks = []; }")
    await page.evaluate("(s) => SrcView.setText(s)", HEAD + f"#define K {k}\n" + BODY)
    await run.until(PREVIEW_ON, k, 60)
    st = await run.shot("edit-preview")
    slow["on"] = False
    await run.until(FINAL, k, 120)
    await quiet(page)
    await run.shot("edit-confirmed-final")
    run.bad = await page.evaluate("() => window.__pv.bad")
    run.marks = await page.evaluate("() => window.__pv.marks")
    await page.close()
    return run, st


async def disagree(ctx, shots, stamp):
    """nvcc disagrees with the preview: its rows replace the preview's, and the preview's rows are never shown
    unmarked, while the SASS pane holds them for the columns of nvcc's rows either."""
    page = await ctx.new_page()
    await page.goto(BASE, wait_until="domcontentloaded")
    run = Run(page, shots, "disagree")
    await new_kernel(page, f"pv_disagree_{stamp}")
    await page.evaluate("(k) => { window.__pv.nvrtcOnly = k; window.__pv.bad = []; }", NVRTC_K)
    # the watch's view held 2 s (a photograph of the preview), and the columns of nvcc's rows 3 s, so the pane holds
    # the preview's rows for its whole second
    gate = {"cols": False}

    async def hold(route):
        await asyncio.sleep(2.0)
        gate["cols"] = True
        await route.continue_()

    async def cols(route):
        if gate["cols"]:
            await asyncio.sleep(3.0)
        await route.continue_()
    await page.route("**/api/build_watch*", hold)
    for op in ("sass_pane", "sass_pipe", "sass_pipes", "profile_source"):
        await page.route(f"**/api/{op}*", cols)
    await page.evaluate("(s) => SrcView.setText(s)", DISAGREE)
    await run.until(PREVIEW_ON, NVRTC_K, 120)
    await run.shot("preview")
    try:
        await run.until("() => document.getElementById('sassPane').classList.contains('sass-held') && "
                        "!(DATA && DATA.preview)", None, 30)
        await run.shot("nvcc-rows-loading-preview-held")
    except Exception:
        print("  [disagree] the hold of the preview's rows was not seen (columns answered at once)", flush=True)
    await run.until(FINAL, NVCC_K, 120)
    await quiet(page)
    await run.shot("nvcc-final")
    run.bad = await page.evaluate("() => window.__pv.bad")
    run.marks = await page.evaluate("() => window.__pv.marks")
    await page.close()
    return run


async def watch_fails(ctx, shots, stamp):
    """The build watch and the poll of the fast view both fail, so after about 61 s the poll gives
    up (partialEnded) with the preview on screen; only then does the upgrade's reply come, saying the panes are
    unchanged, which is about nvcc's whole view that the page never fetched."""
    page = await ctx.new_page()
    await page.goto(BASE, wait_until="domcontentloaded")
    run = Run(page, shots, "watch-fails")
    name = f"pv_watchfail_{stamp}"
    await new_kernel(page, name)
    await page.evaluate("(k) => { window.__pv.nvrtcOnly = k; window.__pv.bad = []; }", NVRTC_K)
    upgrade = {}

    async def drop(route):
        await route.abort()

    async def late(route):
        upgrade["held_at"] = time.time()
        await asyncio.sleep(72)
        await route.continue_()
        upgrade["sent_at"] = time.time()

    async def note(resp):
        if "/api/recompile_upgrade" in resp.url:
            try:
                body = await resp.json()
            except Exception:
                body = {}
            upgrade["reply"] = {k: body.get(k) for k in ("ok", "panes_unchanged", "panes_unchanged_view", "verified")}
    page.on("response", note)
    await page.route("**/api/build_watch*", drop)
    await page.route(f"**/data/{name}.fast.json*", drop)
    await page.route("**/api/recompile_upgrade*", late)
    t0 = time.time()
    await page.evaluate("(s) => SrcView.setText(s)", DISAGREE)
    await run.until(PREVIEW_ON, NVRTC_K, 120)
    await run.shot("preview")
    await run.until("() => typeof DATA !== 'undefined' && DATA && DATA.preview && !DATA.partial", None, 120)
    print(f"  [watch-fails] the poll gave up {time.time() - t0:.0f} s after the edit", flush=True)
    await run.shot("poll-gave-up")
    # the upgrade's reply, then whatever the page does with it
    await page.wait_for_function("() => true", timeout=1000)
    while "reply" not in upgrade and time.time() - t0 < 200:
        await asyncio.sleep(0.5)
    await asyncio.sleep(4)
    await quiet(page, 1500, 120)
    st = await run.shot("after-upgrade")
    run.upgrade = upgrade
    run.bad = await page.evaluate("() => window.__pv.bad")
    run.marks = await page.evaluate("() => window.__pv.marks")
    await page.close()
    return run, st


async def left_off(ctx, shots, stamp):
    """The default: a kernel that would take a preview shows none, no build reply speaks of one, and nvcc's
    listing waits for no nvdisasm slot the preview holds -> (run, [{api, slot_wait, preview}])."""
    page = await ctx.new_page()
    await page.goto(BASE, wait_until="domcontentloaded")
    run = Run(page, shots, "off")
    replies = []

    async def note(resp):
        api = resp.url.split("?")[0].rsplit("/", 1)[-1]
        if api not in ("recompile", "recompile_upgrade"):
            return
        try:
            body = await resp.json()
        except Exception:
            return
        roll = ((body.get("timings") or {}).get("rollup") or {}) if isinstance(body, dict) else {}
        replies.append({"api": api, "slot_wait": roll.get("nvdisasm:slot_wait"),
                        "preview": '"preview":' in json.dumps(body)})
    page.on("response", note)
    await new_kernel(page, f"pv_off_{stamp}")
    await page.evaluate("() => { window.__pv.sawPreview = false; }")
    for n in range(4):
        await quiet(page)
        k = f"{(secrets.randbits(26) << 1) | 0x10000001:#x}"
        await page.evaluate("(s) => SrcView.setText(s)", HEAD + f"#define K {k}\n" + BODY)
        await run.until(FINAL, k, 180)
    await quiet(page)
    await run.shot("edits-final")
    run.saw = await page.evaluate("() => !!window.__pv.sawPreview")
    await page.close()
    return run, replies


async def tracked_edit(page, text):
    """Put ``text`` in the editor and sample the SASS pane on every frame until the build and its patch are done
    -> {frames without rows, pane states}."""
    await page.evaluate("(s) => { const W = window.__pv; W.track = []; W.noRows = []; W.lastSt = null; "
                        "W.t0 = performance.now(); SrcView.setText(s); }", text)
    try:            # a text the page refuses before building (a block that does not parse) starts no build
        await page.wait_for_function("() => LiveEdit.isBusy && LiveEdit.isBusy()", timeout=3_000, polling="raf")
        built = True
    except Exception:
        built = False
    await quiet(page, 2000, 180)
    got = await page.evaluate("() => { const W = window.__pv; const out = { track: W.track, noRows: W.noRows }; "
                              "W.track = null; return out; }")
    return {"built": built, "frames_without_rows": len(got["noRows"]), "states": got["track"]}


async def sass_edit(ctx, shots, stamp):
    """Edits of a __sass__ block, sampled on every frame from the keystroke until the build and its patch are done: the
    SASS pane never shows no rows (the previous build's patched listing stays, dimmed, until the patch applies or
    fails). One instruction of the default starter demo_saxpy_fma changed three times; a half-typed instruction there
    that fails to assemble, a misspelled opcode the patch refuses, and their repairs; one instruction of a sass_playground kernel changed twice ->
    (run, [{sequence, edit, frames without rows, pane states}])."""
    page = await ctx.new_page()
    await page.goto(BASE, wait_until="domcontentloaded")
    run = Run(page, shots, "sass-edit")
    await page.wait_for_function("() => window.LiveEdit && LiveEdit.editable && LiveEdit.editable() && "
                                 "/FADD/.test(document.getElementById('sass').innerText)", timeout=300_000)
    await page.evaluate("""() => { KSettings.set('edit.then', '');
        const cb = document.getElementById('edAuto'); if (cb && !cb.checked) { cb.checked = true; cb.dispatchEvent(new Event('change')); } }""")
    await quiet(page, 2000)
    await run.shot("starter")
    out = []
    a, b = "FADD.FTZ $output, $output, V_ax", "FADD.FTZ $output, V_ax, $output"
    for n in range(3):
        text = await page.evaluate("() => SrcView.getText()")
        assert a in text or b in text, "the starter's __sass__ block changed"
        out.append({"sequence": "starter", "edit": n,
                    **await tracked_edit(page, text.replace(a, b, 1) if a in text else text.replace(b, a, 1))})
        await run.shot(f"starter-{n}")
    good = await page.evaluate("() => SrcView.getText()")
    line = a if a in good else b
    out.append({"sequence": "half-typed", "edit": 0,
                **await tracked_edit(page, good.replace(line, "FADD.FTZ $output, $outp", 1))})
    await run.shot("half-typed")
    out.append({"sequence": "half-typed repaired", "edit": 0, **await tracked_edit(page, good)})
    await run.shot("half-typed-repaired")
    # a whole line the block takes, whose opcode no assembler knows: the patch, not the parse, refuses it
    out.append({"sequence": "unknown-opcode", "edit": 0,
                **await tracked_edit(page, good.replace(line, line.replace("FADD.FTZ", "FADDQ.FTZ"), 1))})
    await run.shot("unknown-opcode")
    out.append({"sequence": "unknown-opcode repaired", "edit": 0, **await tracked_edit(page, good)})
    await new_kernel(page, f"pv_play_{stamp}", "sass_playground")
    await page.wait_for_function("() => /LDS/.test(document.getElementById('sass').innerText)", timeout=300_000)
    await quiet(page, 2000)
    c, d = "LDS $u[2], [$s+0x4]", "LDS $u[2], [$s+0x8]"
    for n in range(2):
        text = await page.evaluate("() => SrcView.getText()")
        assert c in text or d in text, "the playground's __sass__ block changed"
        out.append({"sequence": "sass_playground", "edit": n,
                    **await tracked_edit(page, text.replace(c, d, 1) if c in text else text.replace(d, c, 1))})
        await run.shot(f"playground-{n}")
    await page.close()
    return run, out


async def main():
    global BASE
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--shots", type=Path, required=True)
    ap.add_argument("--old-webui", type=Path, help="serve these page scripts instead of the serve's")
    ap.add_argument("--only", choices=("agree", "disagree", "watch-fails", "off", "sass-edit"), action="append")
    a = ap.parse_args()
    BASE = a.base if a.base.endswith("/") else a.base + "/"
    a.shots.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%H%M%S") + ("_old" if a.old_webui else "")
    only = set(a.only or ("agree", "disagree", "watch-fails"))
    failures = []
    async with async_playwright() as pw:
        br = await pw.chromium.launch()
        ctx = await br.new_context(viewport={"width": 1500, "height": 950})
        await ctx.add_init_script(MONITOR)
        if a.old_webui:
            old = {p.name: p.read_bytes() for p in a.old_webui.iterdir() if p.suffix in (".js", ".css")}

            async def older(route):
                name = route.request.url.split("?")[0].rsplit("/", 1)[-1]
                if name == "pack.js":
                    # the serve packs the page's scripts (serve/shellpack.py); a refused pack loads them one by one
                    await route.abort()
                elif name in old:
                    ctype = "text/css" if name.endswith(".css") else "text/javascript"
                    await route.fulfill(status=200, body=old[name], headers={"Content-Type": ctype,
                                                                            "Cache-Control": "no-store"})
                else:
                    await route.continue_()
            await ctx.route("**/*.js*", older)
            await ctx.route("**/*.css*", older)
        if "agree" in only:
            print("An edit nvcc agrees with", flush=True)
            run, st = await agree(ctx, a.shots, stamp)
            if "preview (NVRTC)" not in st["chip"]:
                failures.append("agree: the preview showed without its chip")
            print(f"  [agree] chip changes: {run.marks}", flush=True)
            if run.bad:
                failures.append(f"agree: a preview's rows shown unmarked or verified on {len(run.bad)} frames: {run.bad[:3]}")
            last = run.report[-1]
            if "preview" in last["chip"].lower() or last["verified"] is not True:
                failures.append("agree: the confirmed edit is not final and verified")
        if "disagree" in only:
            print("A kernel nvcc disagrees with", flush=True)
            run = await disagree(ctx, a.shots, stamp)
            print(f"  [disagree] chip changes: {run.marks}", flush=True)
            if run.bad:
                failures.append(f"disagree: NVRTC's rows shown unmarked or verified on {len(run.bad)} frames: {run.bad[:3]}")
            if NVCC_K not in run.report[-1]["rows"].lower():
                failures.append("disagree: nvcc's rows did not replace the preview's")
        if "off" in only:
            print("Edits on a serve that leaves the preview off", flush=True)
            run, replies = await left_off(ctx, a.shots, stamp)
            print(f"  [off] build replies: {replies}", flush=True)
            if run.saw:
                failures.append("off: a preview reached the page")
            if [r for r in replies if r["preview"]]:
                failures.append("off: a build reply speaks of a preview")
        if "sass-edit" in only:
            print("Edits of one instruction in demo_saxpy_fma's __sass__ block", flush=True)
            run, edits = await sass_edit(ctx, a.shots, stamp)
            for e in edits:
                print(f"  [sass-edit] {e['sequence']} edit {e['edit']} (built: {e['built']}): "
                      f"{e['frames_without_rows']} frames without rows; pane states {e['states']}", flush=True)
            if any(e["frames_without_rows"] for e in edits):
                failures.append("sass-edit: the SASS pane showed no rows during an edit")
        if "watch-fails" in only:
            print("The build watch and the poll fail", flush=True)
            run, st = await watch_fails(ctx, a.shots, stamp)
            print(f"  [watch-fails] upgrade: {run.upgrade.get('reply')}; chip changes: {run.marks}", flush=True)
            if run.bad:
                failures.append(f"watch-fails: NVRTC's rows shown unmarked or verified on {len(run.bad)} frames: "
                                f"{run.bad[:3]}")
            if NVCC_K not in st["rows"].lower() or NVRTC_K in st["sass"].lower():
                failures.append("watch-fails: the rows after the upgrade are not nvcc's")
        await br.close()
    print(json.dumps({"failures": failures}), flush=True)
    return 1 if failures else 0


BASE = None
if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
