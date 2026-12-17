# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["playwright==1.60.0"]
# ///
"""Test the ISA Viewer on loopback with the browser restricted to the local server."""
import argparse
from pathlib import Path
import re
import sys
from urllib.parse import urlencode

from playwright.sync_api import expect, sync_playwright


def check_assembly(page):
    word = "000fc200000000030000000201007223"
    panel = page.locator("#sassLines")
    page.locator("#btnSassLines").click()
    panel.get_by_role("button", name="Try FFMA").click()
    expect(panel.locator(".sl-msg")).to_contain_text(word, timeout=90_000)
    for kind in ("bin", "cubin"):
        with page.expect_download() as download:
            panel.locator(f'[data-out="{kind}"]').click()
        data = download.value.path().read_bytes()
        if kind == "bin":
            assert data == int(word, 16).to_bytes(16, "little")
        else:
            assert data.startswith(b"\x7fELF")
    panel.get_by_role("button", name="Decode", exact=True).click()
    expect(page.locator("#disInput")).to_have_value(word)
    expect(page.locator("#disResult .hd-schema").first).to_contain_text("FFMA R0, R1, R2, R3", timeout=60_000)
    page.locator("#disToChecker").click()
    panel.locator(".sl-text").fill("UNKNOWN_INSTRUCTION R1;")
    expect(panel.locator(".sl-msg.sl-bad")).to_be_visible(timeout=60_000)
    expect(panel.locator('[data-out="decode"]')).to_be_disabled()
    panel.locator(".sl-text").fill("")
    panel.locator(".sl-close").click()


def check_narrow_search(page, url, assembly):
    size = page.viewport_size
    page.set_viewport_size({"width": 390, "height": 844})
    try:
        expect(page.locator('.tab[data-view="search"]')).to_be_in_viewport(ratio=0.99)
        expect(page.locator("#btnSassLines")).to_be_visible(visible=assembly)
        page.goto(url + "#arch:sm_89/view:search/q:FFMA/qd:missing-directory")
        empty = page.locator(".search-empty")
        expect(empty).to_contain_text("No kernels matched", timeout=60_000)
        expect(page.locator("#corpusNocase")).to_be_checked()
        expect(empty).not_to_contain_text("ignore case")
        # The button stays in its search bar, clear of the source and PTX controls.
        assert page.locator("#corpusNewSearch").evaluate("""btn => {
          const bar = btn.closest('.search-bar').getBoundingClientRect();
          const b = btn.getBoundingClientRect();
          return b.width > 0 && b.top >= bar.top && b.bottom <= bar.bottom;
        }""")
        # A landscape phone must be able to scroll past all the controls.
        page.set_viewport_size({"width": 780, "height": 400})
        page.locator("#corpusFilterSummary").click()
        empty.get_by_role("button", name="Clear filters").click(timeout=10_000)
        page.locator(".search-kernel").first.wait_for()
        expect(page.locator("#corpusSearch")).to_have_value("FFMA")
        expect(page.locator("#corpusDirFilter")).to_have_value("")
        page.locator("#corpusFilterSummary").click()
    finally:
        page.set_viewport_size(size)


def check_hex_parsing(page):
    # A bare word may contain "0b" or "0x" as ordinary digits. Decode, bit edit and X-ray all parse through here.
    words = ["000fc20000000f0000000002000b7202", "000e220000209000410000000000790b"]
    parsed = page.evaluate("""async words => {
      const { parseHexBlob } = await import('./hex.mjs');
      const texts = [words[0], words.join(' '), '0x' + words[0], '0x7202',
                     '0x' + words[0].slice(0, 16) + '_0x' + words[0].slice(16), '0b101', '0b1010', '0b', '0beef'];
      return texts.map(text => parseHexBlob(text)).map(r => [r.ok, (r.icList || []).map(ic => ic.fullHex), r.warning || null]);
    }""", words)
    assert parsed[0] == [True, words[:1], None], parsed[0]
    assert parsed[1] == [True, words, None], parsed[1]
    assert parsed[2] == [True, words[:1], None], parsed[2]
    assert parsed[3][1] == ["0" * 28 + "7202"], parsed[3]
    assert parsed[4] == [True, words[:1], None], parsed[4]
    # A lone binary literal is refused, not zero-extended into a hex word, but 0beef is hex.
    assert all(not ok for ok, _, _ in parsed[5:8]), parsed[5:8]
    assert parsed[8][1] == ["0" * 28 + "beef"], parsed[8]


def check_search_during_switch(page, url, searches):
    # A search typed while another SM's tables load must run on that SM, not vanish when the switch ends.
    page.goto(url + "#arch:sm_89/view:browse/FFMA")
    expect(page.locator("#atlasHost .at-head.op .at-mnem")).to_have_text("FFMA", timeout=60_000)
    held = []
    tables = url + "schemas/sm_80/schema.json*"
    page.route(tables, lambda route: held.append(route), times=1)
    page.locator("#archSelect").select_option("sm_80")
    page.locator('.tab[data-view="search"]').click()
    page.locator("#corpusFilterSummary").click()
    page.locator("#corpusSrcFilter").select_option("with")
    page.locator("#corpusFilterSummary").click()
    page.locator("#corpusSearch").fill("LDG")
    page.locator("#corpusSearch").press("Enter")
    expect(page.locator("#archSelect")).to_have_value("sm_80")
    before = len(searches)
    held.pop().fallback()
    expect(page.locator("#archBanner")).to_contain_text("SM 80", timeout=60_000)
    expect(page.locator("#searchStatus")).to_contain_text("kernels", timeout=60_000)
    expect(page.locator("#searchStatus")).to_contain_text("with source")
    again = [s for s in searches[before:] if "arch=sm_80" in s]
    assert len(again) == 1 and "src=with" in again[0], searches[before - 1:]
    expect(page.locator("#corpusSearch")).to_have_value("LDG")
    page.locator("#corpusFilterSummary").click()
    page.locator("#corpusSrcFilter").select_option("either")
    page.locator("#corpusFilterSummary").click()


def check(page, url, *, assembly=False):
    errors = []
    tables = []
    searches = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    allowed_posts = {"api/value_diff"}
    if assembly:
        allowed_posts.update(("api/assemble", "api/assemble_lines", "api/decode", "api/decode_batch"))

    def local(route):
        request = route.request
        path = request.url.removeprefix(url).partition("?")[0]
        if path.endswith(("schema.json", "rw_annotations.json")):
            tables.append(path)
        if path == "api/search":
            searches.append(request.url)
        if path in ("api/explain", "api/variant_sample") or (
            request.method == "POST" and path.startswith("api/") and path not in allowed_posts
        ):
            # A disabled operation can still answer HTTP 200 with a refusal.
            errors.append(f"Unexpected request to {path}")
        if request.url.startswith((url, "data:", "blob:")):
            route.continue_()
        else:
            errors.append("Unexpected external request")
            route.abort()

    page.route("**/*", local)
    page.set_default_timeout(90_000)
    if not assembly:
        # A full studio on this same port could have left a panel open.
        page.add_init_script("""localStorage.setItem("detailMode", "lab");
          localStorage.setItem("viewer.sassLines.open", "1");
          localStorage.setItem("viewer.sassLines.text", "FFMA R0, R1, R2, R3;");""")
    page.goto(url + "#arch:sm_89/view:search")
    page.locator(".sl-chip").first.wait_for()
    expect(page).to_have_title(re.compile(r"^ISA Viewer\b"))
    check_hex_parsing(page)
    label = "offline assembly" if assembly else "reference mode"
    expect(page.locator("#archBanner")).to_contain_text(label, ignore_case=True)
    expect(page.locator("#btnSassLines")).to_be_enabled(enabled=assembly)
    expect(page.locator("#sassLines")).to_be_hidden()
    for arch in ("sm_120a", "sm_89"):
        page.locator("#archSelect").select_option(arch)
        expect(page.locator("#archBanner")).to_contain_text(arch.replace("sm_", "SM "))
        page.locator(".sl-chip").first.wait_for()
    assert not tables, f"Corpus Search loaded instruction tables: {tables}"
    for view in (("lab", "xray") if assembly else ("lab", "xray", "disasm")):
        tab = page.locator(f'.tab[data-view="{view}"]')
        expect(tab).to_have_attribute("aria-disabled", "true")
        expect(tab).to_have_attribute("title", re.compile("full viewer", re.I))
    page.locator(".sl-chip").first.click()
    page.locator(".search-kernel").first.wait_for()
    expect(page.locator("#searchStatus")).to_contain_text("kernels")
    page.locator("#corpusNewSearch").click()
    page.locator(".sl-chip").first.wait_for()
    check_narrow_search(page, url, assembly)

    page.goto(url + "#arch:sm_89/view:search/q:FFMA/qd:demos")
    expect(page.locator("#searchStatus")).to_contain_text("3 kernels · 27 matching instructions", timeout=60_000)
    page.locator('.search-kernel[data-src="demos"] .skr-head').filter(has_text="sgemm_tiled").click()
    page.locator(".ks-src-scroll").first.wait_for(state="attached")
    hit = page.locator(".ks-row.ks-focus")
    expect(hit.locator(".ks-addr")).to_have_text("0x03e0")
    page.locator(".ks-pane-btn[data-pane=ptx]").first.click()
    hit.locator(".ks-sass mark").first.click()
    expect(page.locator(".kc-lock .kc-ln")).to_have_text("18")
    expect(page.locator('.kp-lock[data-ptxline="105"]')).to_be_in_viewport()
    # The pin survives hiding and reopening a column.
    for _ in range(2):
        page.locator(".ks-pane-btn[data-pane=ptx]").first.click()
    expect(page.locator('.kp-lock[data-ptxline="105"]')).to_be_in_viewport()
    hit.locator(".ks-sass mark").first.click()
    expect(page.locator(".kc-lock, .kp-lock")).to_have_count(0)
    page.goto(url + "#arch:sm_89/view:search/q:HMMA/qd:ptx")
    page.locator('.search-kernel[data-src="ptx"] .skr-head').first.click()
    page.locator(".ks-ptx-scroll").first.wait_for(state="attached")
    page.goto(url + "#arch:sm_89/view:search/q:FFMA/q2:FFMA")
    page.locator(".skr-pair-row").first.wait_for()
    assert not tables, f"The examples loaded instruction tables: {tables}"

    # A link switches tabs without focusing the label. The active tab should
    # still be visible in a phone's horizontally scrolling tab bar.
    size = page.viewport_size
    page.set_viewport_size({"width": 390, "height": 844})
    page.goto(url + "#arch:sm_89/view:isa/iq:FFMA")
    expect(page.locator('.tab.active[data-view="isa"]')).to_be_in_viewport(ratio=0.98, timeout=60_000)
    page.set_viewport_size(size)
    expect(page.locator("#isaResults")).to_contain_text("FFMA", timeout=60_000)
    page.locator("#isaResults").get_by_text("FFMA", exact=True).first.click()
    drawer = page.locator("#opDrawer")
    expect(drawer.locator(".at-head.op .at-mnem")).to_have_text("FFMA", timeout=60_000)
    expect(drawer.locator(".at-ask, .en-copy, .at-lab, .decode-section")).to_have_count(0)
    page.locator("#opDrawerClose").click()
    expect(drawer).to_be_hidden()
    page.locator("#isaSearch").fill("FTZ SAT")
    page.locator("#isaComboGo").click()
    expect(page.locator("#isaComboOut")).to_contain_text("FTZ.SAT")
    expect(page.locator('#isaComboOut .modcombo-row[data-vk="FFMA_0223"]')).to_be_visible()
    expect(page.locator("#isaComboOut .modcombo-synth")).to_have_count(0)
    page.locator("#isaSearch").fill("")
    expect(page.locator("#isaComboGo")).to_have_count(0)

    page.goto(url + "#arch:sm_89/view:browse/FFMA")
    atlas = page.locator("#atlasHost")
    expect(atlas).to_be_visible(timeout=60_000)
    name = atlas.locator(".at-head.op .at-mnem")
    expect(name).to_have_text("FFMA", timeout=60_000)
    expect(atlas.locator(".at-ask, .en-copy, .at-lab")).to_have_count(0)
    expect(atlas.locator(".en-bit")).to_have_count(128)
    expect(atlas.locator(".df-tier").first).to_contain_text("synth")
    toggle = atlas.locator(".at-copy-tg").first
    toggle.click()
    inline = atlas.locator(".at-copy")
    inline.get_by_text("block", exact=True).first.click()
    expect(inline.locator(".cb-text")).to_contain_text("__sass__")
    expect(inline.locator(".cb-text")).to_contain_text("FFMA")
    expect(inline.locator(".cb-word")).to_have_count(0)
    toggle.click()

    def open_tab(view):
        tab = page.locator(f'.tab[data-view="{view}"]')
        if not tab.is_visible():
            page.locator("#navMoreLabel").click()
        tab.click()
        expect(page.locator("body")).to_have_attribute("data-view", view)

    open_tab("timing")
    page.locator(".tl-q").fill("FFMA")
    # The page keeps every row and hides the ones the filter leaves out.
    expect(page.locator(".tl-row:visible").first).to_contain_text("FFMA", timeout=60_000)
    page.locator(".tl-q").fill("HFMA2")
    row = page.locator(".tl-row").filter(has_text="fixed_overrides.values.HFMA2.lat")
    expect(row.locator("td").first).to_contain_text("HFMA2 latency within its pipe")
    # The readable names are searchable, and yield is active-low: y0 sets it.
    page.locator(".tl-q").fill("issue gap")
    expect(page.locator(".tl-row").filter(has_text="issue.gap_stall1_y0")).to_contain_text("with yield")
    expect(page.locator(".tl-row").filter(has_text="issue.gap_stall1_y1")).to_contain_text("without yield")
    expect(page.locator(".tl-row td:nth-child(2)")).not_to_contain_text(["- cy"])
    page.locator(".tl-q").fill("FFMA")
    # On a phone the scrollbar changes how the controls wrap as rows arrive.
    # WebKit reports a resize loop if a height update triggers a second layout.
    page.set_viewport_size({"width": 390, "height": 844})
    open_tab("archdiff")
    frame = page.frame_locator(".archdiff-frame")
    frame.locator(".row-toggle").first.wait_for()
    page.set_viewport_size(size)
    frame.locator('[data-tab="vocab"]').click()
    frame.locator('[data-tab="attest"]').click()
    open_tab("coverage")
    expect(page.locator("#coverageGrid")).to_contain_text("Corpus Search")
    expect(page.locator("#coverageGrid a[download]")).to_have_count(0)
    expect(page.locator("#coverageGrid")).not_to_contain_text("release checks")
    page.locator("#detailedReport summary").first.click()
    expect(page.locator("#coverageReport")).to_contain_text("sass-isa/search.py --stats")
    expect(page.locator("#coverageReport .cov-summary")).to_have_count(0)
    page.locator("#coverageReport").get_by_role("link", name="CUDA demos").click()
    expect(page.locator("#searchStatus")).to_contain_text("3 kernels · 27 matching instructions", timeout=60_000)
    # Hold the real data request so a fast disk cannot hide an inert first click.
    pending = []
    tile_data = url + "**/tileir_correlation.json*"
    page.route(tile_data, lambda route: pending.append(route), times=1)
    expect(page.locator('.tab[data-view="cutile"]')).to_contain_text("preview")
    with page.expect_request(tile_data):
        open_tab("cutile")
    next_kernel = page.locator("#cutileNextKernel")
    mode = page.locator('button[data-mode="ops"]')
    expect(page.locator("#cutileDatasetStats")).to_contain_text("Loading")
    expect(next_kernel).to_be_hidden()
    expect(mode).to_be_disabled()
    pending.pop().continue_()
    next_kernel.click()
    expect(page.locator("#cutileKernelPosition")).to_contain_text("2 /")
    mode.click()
    page.locator("#cutileSearch").fill("mma")
    open_tab("ptx")
    page.locator(".pm-q").fill("fma.rn.f32")
    page.locator('.pm-row[data-k="fma.rn.f32"]').first.click()
    expect(page.locator('.pm-detail[data-side="ptx"]').first).to_contain_text("FFMA", timeout=60_000)
    expect(page.locator(".pm-q")).to_have_value("fma.rn.f32")
    open_tab("browse")
    if assembly:
        check_assembly(page)
    page.locator("#archSelect").select_option("sm_120a")
    expect(page.locator("#archBanner")).to_contain_text(re.compile("SM 120a", re.I), timeout=90_000)
    page.goto(url + "#arch:sm_120a/view:browse/IMAD")
    expect(name).to_have_text("IMAD", timeout=60_000)
    expect(atlas.locator(".at-lab")).to_have_count(0)
    assert not any(p.endswith("rw_annotations.json") for p in tables), tables
    # Never route a link for a CUDA-only target to the last selected SM.
    for fragment in ("sm_107a/FFMA", "sm_107/view:search/q:FFMA"):
        page.goto(url + "#arch:" + fragment)
        expect(page.locator("#archSwitchFail")).to_contain_text("supports CUDA compilation")
        expect(page.locator("#archSelect")).to_have_value("sm_120a")
        expect(name).to_have_text("IMAD")
        assert "sm_107" not in page.url
        page.locator("#archSwitchDismiss").click()
    # A link to a view this viewer cannot show says why where it lands.
    page.goto(url + "#arch:sm_89/view:xray")
    notice = page.locator("#viewUnavailable")
    expect(notice).to_contain_text("Explain encoding is not available here", timeout=60_000)
    expect(notice).to_contain_text("full viewer")
    page.locator("#viewUnavailableDismiss").click()
    expect(notice).to_have_count(0)
    if not assembly:
        # A Decode share link keeps its words but sends nothing to the disabled decoder (local() flags a request).
        page.goto(url + "#arch:sm_89/view:disasm/hex:MDAwZmMyMDAwMDAwMGYwMDAwMDAwMDAyMDAwYjcyMDI")
        expect(notice).to_contain_text("Decode is not available here", timeout=60_000)
        page.wait_for_timeout(500)
    # An Encoding Lab address is an atlas link with instruction bits.
    page.goto(url + "#arch:sm_89/FFMA/ic:000fc200000000010000000302047223/view:browse")
    expect(notice).to_contain_text("Encoding Lab is not available here", timeout=60_000)
    # The bit map has no tab, and a full viewer's instruction page links to it.
    if not assembly:
        page.goto(url + "#arch:sm_89/FFMA/view:bits")
        expect(notice).to_contain_text("Bit map is not available here", timeout=60_000)
        expect(notice).to_contain_text("full viewer")
    check_search_during_switch(page, url, searches)
    assert not errors, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--assembly", action="store_true", help="test the optional --viewer --sass PATH mode")
    parser.add_argument("--browser", choices=("chromium", "firefox", "webkit"), default="chromium")
    args = parser.parse_args()
    with sync_playwright() as driver:
        browser = getattr(driver, args.browser).launch(headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 920}, service_workers="block")
        url = f"http://127.0.0.1:{args.port}/"
        # on a Mac, uv run local.py --viewer makes a key at each start, and its address with the key answers with the
        # cookie every later request needs (core/rsi_core/launch_key.py), which the page's request context keeps
        key = Path.home() / f".config/cudaexplorer/viewer-{args.port}/launch-key"
        try:
            if sys.platform == "darwin" and key.exists():
                assert page.request.get(url + "?" + urlencode({"launch_key": key.read_text().strip()})).ok
            check(page, url, assembly=args.assembly)
        finally:
            browser.close()
    print("Offline viewer checks passed on", args.browser, "(including assembly and decode)" if args.assembly else "")


if __name__ == "__main__":
    main()
