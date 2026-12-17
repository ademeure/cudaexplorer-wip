# /// script
# requires-python = ">=3.12"
# dependencies = ["playwright==1.60.0"]
# ///
"""Exercise the offline editor in a disposable browser profile, including a restart."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import http.client
from pathlib import Path
import tempfile
from urllib.parse import urlsplit

from playwright.sync_api import expect, sync_playwright


@contextmanager
def browser_page(browser, data, url):
    context = browser.launch_persistent_context(data, headless=True, viewport={"width": 1440, "height": 920})
    requests, errors = [], []
    try:
        def local(route):
            request = route.request
            if request.url.startswith((url, "blob:", "data:")) and request.method == "GET":
                return route.continue_()
            requests.append(request.method + " " + request.url.split("?")[0])
            route.abort()

        context.route("**/*", local)
        page = context.pages[0]
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.set_default_timeout(30000)
        page.goto(url)
        try:
            page.wait_for_function("() => document.body.dataset.ready || document.querySelector('#status.error')",
                                   timeout=60000)
        except Exception:
            print(page.locator("#status").inner_text(), errors)
            raise
        assert page.locator("body").get_attribute("data-ready"), page.locator("#status").inner_text()
        expect(page.locator(".monaco-editor").first).to_be_visible(timeout=30000)
        yield page
        assert not requests, requests
        assert not errors, errors
    finally:
        context.close()


def check(browser, profile, url):
    source = 'extern "C" __global__ void twice(float *x) { x[0] *= 2; }\n'
    changed = source.replace("*= 2", "*= 3")
    name = "sample.cu"
    with browser_page(browser, profile, url) as page:
        expect(page.locator("#name")).to_have_value("saxpy_fma.cu")
        link = page.get_by_role("link", name="Licenses")
        expect(link).to_be_visible()
        assert link.get_attribute("href") == "/notices.txt"
        with page.expect_popup() as popup:
            link.click()
        expect(popup.value.locator("body")).to_contain_text("CC BY 4.0")
        popup.value.close()
        plans = page.locator('#examples optgroup[label="Launch plans and timing"] option')
        assert plans.all_text_contents() == ["plans_timing.cu", "rmsnorm.toml", "rmsnorm_vec4.toml"]
        short = page.locator('#examples optgroup[label="Short examples"] option').all_text_contents()
        assert [n.split("_", 1)[0] for n in short[::2]] == [f"demo{i}" for i in range(1, 19)]
        assert short[1::2] == [n.removesuffix(".cu") + ".toml" for n in short[::2]]
        page.select_option("#examples", "demo8_branch.toml")
        page.wait_for_function("() => monaco.editor.getModels()[0].getValue().includes('[shapes.skip]')")
        page.select_option("#examples", "demo13_sched.cu")
        expect(page.locator("#name")).to_have_value("demo13_sched.cu")
        page.wait_for_function("() => monaco.editor.getModels()[0].getValue().includes('W0 R- B-')")
        page.select_option("#examples", "scoreboards.cu")
        expect(page.locator("#name")).to_have_value("scoreboards.cu")
        kinds = page.evaluate("""() => monaco.editor.tokenize(
          monaco.editor.getModels()[0].getValue(), 'cuda'
        ).flat().map(x => x.type.split('.').slice(0, 2).join('.'))""")
        assert {"meta.ctrl", "keyword.cuda", "keyword.opcode"} <= set(kinds), kinds
        page.select_option("#examples", "weighted_sum.toml")
        page.wait_for_function("() => monaco.editor.getModels()[0].getLanguageId() === 'toml'")
        page.set_input_files("#file", {"name": name, "mimeType": "text/plain", "buffer": source.encode()})
        expect(page.locator("#name")).to_have_value(name)
        page.set_input_files("#other", {"name": "other.cu", "mimeType": "text/plain", "buffer": changed.encode()})
        expect(page.locator("#baseline")).to_have_text("other.cu")
        expect(page.locator("#current")).to_have_text(name)
        expect(page.locator("#changes")).to_have_text("1 change")
        expect(page.locator("#restore")).to_be_disabled()
        page.click("#next")
        page.click("#previous")
        page.keyboard.press("Meta+s")
        expect(page.locator("#status")).to_contain_text("Saved revision 1")
        expect(page.locator("#baseline")).to_have_text("other.cu")
        assert page.evaluate("() => monaco.editor.getDiffEditors()[0].getModel().modified.getValue()") == source
        page.click("#diff")
        expect(page.locator("#details")).to_be_hidden()
        expect(page.locator("#restore")).to_be_enabled()
        page.evaluate("(text) => monaco.editor.getModels()[0].setValue(text)", changed)
        page.keyboard.press("Control+s")
        expect(page.locator("#status")).to_contain_text("Saved revision 2")
        page.click("#diff")
        expect(page.locator(".monaco-diff-editor")).to_be_visible()
        page.wait_for_function("() => monaco.editor.getDiffEditors()[0]?.getLineChanges()?.length > 0")
        values = page.evaluate("""() => {
          const pair = monaco.editor.getDiffEditors()[0].getModel();
          return [pair.original.getValue(), pair.modified.getValue()];
        }""")
        assert values == [source, changed], values
    with browser_page(browser, profile, url) as page:
        expect(page.locator("#name")).to_have_value(name)
        expect(page.locator("#versions option")).to_have_count(2)
        expect(page.locator("#versions")).to_have_value("0")
        page.click("#diff")
        expect(page.locator("#baseline")).to_have_text(name + " · v1")
        expect(page.locator("#changes")).to_have_text("1 change")
        with page.expect_download() as got:
            page.click("#download")
        assert got.value.suggested_filename == name
        assert Path(got.value.path()).read_bytes() == changed.encode()
        page.select_option("#versions", "0")
        page.click("#restore")
        page.click("#save")
        expect(page.locator("#status")).to_contain_text("Saved revision 3")
        assert page.evaluate("() => monaco.editor.getModels()[0].getValue()") == source
        page.set_input_files("#other", {"name": "binary", "mimeType": "application/octet-stream", "buffer": b"\x00"})
        expect(page.locator("#status.error")).to_contain_text("text source")
        page.set_input_files("#file", {"name": "latin1.cu", "mimeType": "text/plain", "buffer": b"// caf\xe9\n"})
        expect(page.locator("#status.error")).to_have_text("latin1.cu is not UTF-8 text. Save it as UTF-8 and open it again.")
        expect(page.locator("#details")).to_be_hidden()
        page.evaluate("(text) => monaco.editor.getModels()[0].setValue(text)", changed)
        expect(page.locator("#versions")).to_have_value("2")
        page.once("dialog", lambda dialog: dialog.dismiss())
        page.click("#new")
        expect(page.locator("#name")).to_have_value(name)
        assert page.evaluate("() => monaco.editor.getModels()[0].getValue()") == changed


def check_hosts(url):
    # Revisions are stored per address: localhost goes to the printed address, and any other name is refused.
    port = urlsplit(url).port
    for host, path, status, text in (
            (f"localhost:{port}", "/editor.js?v=1", 307, f"http://127.0.0.1:{port}/editor.js?v=1"),
            (f"LOCALHOST:{port}", f"http://localhost:{port}/", 307, f"http://127.0.0.1:{port}/"),
            (f"example.com:{port}", "/", 403, f"Open http://127.0.0.1:{port}/ instead")):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn.request("GET", path, headers={"Host": host})
        response = conn.getresponse()
        body = response.read().decode()
        conn.close()
        assert response.status == status, (host, response.status)
        location = response.getheader("Location")
        assert (location == text) if status == 307 else (text in body), (host, location, body)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8764)
    parser.add_argument("--browser", choices=("chromium", "firefox", "webkit"), default="chromium")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as driver:
        check_hosts(f"http://127.0.0.1:{args.port}/")
        check(getattr(driver, args.browser), Path(tmp), f"http://127.0.0.1:{args.port}/")
    print("Open, save, compare, restart, download and restore passed on", args.browser)


if __name__ == "__main__":
    main()
