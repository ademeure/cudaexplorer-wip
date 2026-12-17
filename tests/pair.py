# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["playwright==1.60.0"]
# ///
"""Build an edit through the paired-folder protocol on a local CPU studio.

Chromium's private file system stands in for an empty user-selected folder.
Only the test copies files between the real browser handles and the Python helper.
"""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
from time import monotonic

from playwright.sync_api import sync_playwright

from studio import DEMO, ROOT, servers


PICKER = """
window.showDirectoryPicker = async opts => {
    if (opts?.id !== 'kscope-pair') throw Error('Unexpected picker');
    const root = await navigator.storage.getDirectory();
    return window.folder = await root.getDirectoryHandle('vectors', {create:true});
};
window.readFile = async name => {
    if (!window.folder) return null;
    try {
        return await (await (await folder.getFileHandle(name)).getFile()).text();
    } catch (error) {
        if (error.name === 'NotFoundError') return null;
        throw error;
    }
};
window.writeFile = async ([name, text]) => {
    const f = await folder.getFileHandle(name, {create:true});
    const stream = await f.createWritable();
    await stream.write(text);
    await stream.close();
};
"""


def build(page, path, cmd, edit=None):
    subprocess.run(cmd, cwd=path, check=True, capture_output=True, timeout=10)
    if edit:
        page.evaluate("writeFile", edit)
    go = path / "go"
    go.unlink(missing_ok=True)
    request = subprocess.Popen(cmd + ['{"want":["build"]}'], cwd=path,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        limit = monotonic() + 10
        while not go.exists() and request.poll() is None and monotonic() < limit:
            page.wait_for_timeout(50)
        assert go.is_file(), "kgo.py did not write a request"
        data = json.loads(go.read_text())
        assert data["want"] == ["build"]
        page.evaluate("writeFile", [go.name, go.read_text()])
        limit = monotonic() + 120
        while request.poll() is None and monotonic() < limit:
            text = page.evaluate("readFile", "kscope-state.json")
            if text:
                tmp = path / "next"
                tmp.write_text(text)
                tmp.replace(path / "kscope-state.json")
            page.wait_for_timeout(200)
        _, err = request.communicate(timeout=10)
        reply = json.loads((path / "kscope-state.json").read_text())["requests"][data["id"]]
        assert request.returncode == 0 and reply["state"] == "done", (reply["state"], err)
        assert set(reply["results"]) == {"build"} and reply["mode"] == "cheap"
    finally:
        if request.poll() is None:
            request.terminate()
            request.wait(timeout=10)


def try_helper(page, path):
    def read(name):
        return page.evaluate("readFile", name)

    helper = ROOT / "studio/kernelscope/webui/kgo.py"
    assert read("kgo.py") == helper.read_text()
    assert "CPU builds only" in read("kscope-guide.md")
    assert "kscope-extra.json" in read("AGENTS.md")
    assert read("launch.toml")
    extra = json.loads(read("kscope-extra.json"))
    assert extra["allowed"] == [] and extra["mode"] == "cheap"
    (path / "kscope-state.json").write_text(read("kscope-state.json"))
    source = "demo_saxpy_fma.cu"
    original = read(source)
    assert original == DEMO.read_text()
    cmd = [sys.executable, str(helper)]
    build(page, path, cmd)
    print("The original built. Sending the edited starter for a CPU build.", flush=True)
    fused = original[:original.index("        FMUL")] + "        " + original[original.index("FFMA.FTZ $output"):]
    build(page, path, cmd, [source, fused])
    page.wait_for_function("""() => {
        const sass = document.querySelector('#sass').innerText;
        return sass.includes('FFMA') && !sass.includes('FMUL');
    }""")


def check(page, studio, viewer):
    errors = []
    page.on("pageerror", lambda err: errors.append(str(err)))
    page.route("**/*", lambda route: route.continue_() if route.request.url.startswith(
        (studio, viewer, "blob:", "data:")) else route.abort())
    page.set_default_timeout(120_000)
    page.add_init_script(PICKER)
    page.goto(studio + "pair.html")
    page.wait_for_function("() => document.querySelector('#brief').innerText.includes('You are pairing')")
    page.evaluate("""async () => Promise.all(Array.from(document.images, img => {
        img.loading = 'eager';
        return img.decode();
    }))""")
    page.goto(studio, wait_until="domcontentloaded")
    ready = "() => window.LiveEdit?.editable() && window.AppLive?.workingVersion()"
    page.wait_for_function(ready)
    page.locator("#sass a.op-isa[data-opcode=FMUL]").first.wait_for()
    page.locator("#fwBtn").click()
    assert page.locator("#fwAgentOn").is_checked()
    assert page.locator("#fwAgentMode").input_value() == "cheap"
    assert page.evaluate('KSettings.get("pair.allow")') == ""
    assert page.locator("#fwKinds").is_hidden()
    assert "CPU" in page.locator("#fwPairModeNote").inner_text()

    # A saved GPU choice must survive a CPU visit without permitting a GPU request.
    page.locator("#fwAgentMode").select_option("fast")
    page.evaluate('KSettings.set("pair.allow", "time")')
    page.reload(wait_until="domcontentloaded")
    page.wait_for_function(ready)
    page.locator("#fwBtn").click()
    assert page.evaluate('KSettings.get("pair.allow")') == "time"
    assert page.locator("#fwKinds").is_hidden()
    assert page.locator("#fwAgentMode").input_value() == "fast"
    page.locator("#fwAgentMode").select_option("cheap")
    with page.expect_response(studio + "api/page_settings") as event:
        page.get_by_role("button", name="Pair in a folder").first.click()
    assert event.value.ok and event.value.json()["rows"] > 0
    limit = monotonic() + 120
    for name in ("kscope-state.json", "kscope-extra.json", "kscope-sass-reference.txt", "kscope-sass-atlas.md"):
        while not page.evaluate("async name => !!(await readFile(name))", name):
            assert monotonic() < limit, f"The paired folder did not receive {name}"
            page.wait_for_timeout(200)
    print("Paired the folder. Requesting the original build.", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        try_helper(page, Path(tmp))
    assert page.evaluate('KSettings.get("pair.allow")') == "time"
    assert not errors, errors
    print("A paired CPU edit produced FFMA. Saved GPU settings survived and remained inactive.")


if __name__ == "__main__":
    with sync_playwright() as driver, driver.chromium.launch() as browser, servers() as (studio, viewer, *_):
        check(browser.new_page(viewport={"width": 1560, "height": 950}), studio, viewer)
