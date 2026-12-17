# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["playwright==1.60.0"]
# ///
"""Exercise the Linux CPU installation in a disposable project on two loopback ports."""
from contextlib import contextmanager
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import shlex
import socket
import subprocess
import sys
import tempfile
import time
import tomllib
from urllib.parse import urlsplit

from playwright.sync_api import sync_playwright

from viewer import check_assembly


ROOT = Path(__file__).resolve().parents[1]
HOST = "127.0.0.1"
DEMO = ROOT / "studio/kernelscope/demos/starting/saxpy_fma/saxpy_fma.cu"
PLAIN = """extern "C" __global__ void saxpy(float *p) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    p[i] += 3.125f;
}
"""


@contextmanager
def servers():
    with socket.socket() as first, socket.socket() as second:
        first.bind((HOST, 0))
        second.bind((HOST, 0))
        ports = [s.getsockname()[1] for s in (first, second)]
    studio, viewer = [f"http://{HOST}:{p}/" for p in ports]
    with tempfile.TemporaryDirectory() as data:
        command = ["uv", "run", "local.py", "--cpu", "--data", data,
                   "--port", str(ports[0]), "--viewer-port", str(ports[1])]
        print("Starting two local CPU services. The first run builds the Linux tools.", flush=True)
        # Once the browser opens, the HTTP request log can include draft and request IDs.
        output = tempfile.TemporaryFile(mode="w+t", dir=data)
        proc = subprocess.Popen(command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT)
        try:
            until = time.monotonic() + 2400
            for port in ports:
                while True:
                    if proc.poll() is not None or time.monotonic() >= until:
                        output.seek(0)
                        raise RuntimeError("The local services failed to start.\n" + output.read()[-1500:])
                    try:
                        with socket.create_connection((HOST, port), timeout=5):
                            break
                    except OSError:
                        time.sleep(1)
            yield studio, viewer, output
        finally:
            proc.terminate()
            proc.wait(timeout=60)
            output.close()


def verified_binary(page, studio, alias):
    aliases = page.request.get(studio + "data/vindex.json").json()["aliases"]
    binary = page.request.get(studio + "api/version/" + aliases[alias] + "/cubin")
    assert binary.ok and binary.body().startswith(b"\x7fELF"), (alias, binary.status)
    sha = hashlib.sha256(binary.body()).hexdigest()
    verdict = binary.headers.get("x-kernelscope-verdict", "")
    assert verdict.startswith("verified;") and sha in verdict, (alias, verdict)
    return sha


def check_starters(page, studio):
    root = ROOT / "studio/kernelscope/demos/starting"
    for stem in ("saxpy_fma", "scoreboards", "registers", "loopy", "gemm", "complex_math"):
        print(f"Building {stem} from New kernel.", flush=True)
        name = "copy_" + stem
        (plan,) = (root / stem).glob("*.toml")
        source = (root / stem / (stem + ".cu")).read_text()
        reply = page.request.post(studio + "api/kernel_new", data={
            "name": name, "template": "starter_" + stem, "arch": "sm_120a",
        }, timeout=180_000).json()
        assert reply.get("ok") and reply.get("created"), (name, reply.get("error"))
        assert reply["plan_saved"]["function"] == plan.stem
        saved = page.request.post(studio + "api/plan", data={
            "name": name, "function": plan.stem, "format": "toml",
        }).json()
        assert saved.get("ok") and not saved.get("broken") and saved["source"] == plan.read_text(), name
        original = verified_binary(page, studio, "current:" + name)
        if "__sass__(" in source:
            assert reply["inline_sass_patch"]["patch_id"] == 1, name
            assert verified_binary(page, studio, "patch:" + name + ":p1") != original, name
    print("All six starters built with their plans and current verification records.")


def cli_config(output):
    # The launcher prints CX_CONFIG just after both ports open. Read the existing
    # log without moving its write position or displaying the private record.
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        lines = os.pread(output.fileno(), os.fstat(output.fileno()).st_size, 0).decode(errors="replace")
        for line in lines.split("\n")[:-1]:
            if line.strip().startswith("CX_CONFIG="):
                return shlex.split(line)[0].split("=", 1)[1]
        time.sleep(0.2)
    raise AssertionError("The Linux launcher did not print a CLI configuration.")


def keyed_address(output):
    """The IDE's address as the launcher printed it. On a Mac it ends in ?launch_key=, and it answers with the cookie
    that every later request needs (core/rsi_core/launch_key.py)."""
    deadline = time.monotonic() + 300      # as long as the launcher waits for both home pages
    while time.monotonic() < deadline:
        lines = os.pread(output.fileno(), os.fstat(output.fileno()).st_size, 0).decode(errors="replace")
        for line in lines.split("\n")[:-1]:
            if line.startswith("Open CUDA Explorer at "):
                return line.split()[4]
        time.sleep(0.2)
    raise AssertionError("The launcher did not print the IDE's address.")


def check_raw_controls(output):
    """Exercise the local MCP client. Raw instruction words are for inspection only."""
    record = cli_config(output)
    lesson = ROOT / "studio/kernelscope/demos/tutorial/raw_sass"
    source = (lesson / "raw_sass.cu").read_text()
    # The rows read #CLIP_LO and #CLIP_HI, and #if picks the raw word, from the plan's [defines].
    defines = tomllib.loads((lesson / "quantize_int8.toml").read_text())["defines"]
    short = source.replace("{S4} FFMA", "{S1} FFMA", 1)
    forced = source.replace("sched(exact)", "force", 1)
    assert len({source, short, forced}) == 3
    for detail, code in (("standard", source), ("standard", short), ("brief", forced)):
        request = {"name": "raw_controls", "gpu_type": "RTX-PRO-6000", "source": code, "detail": detail,
                   "defines": defines}
        result = subprocess.run(
            ["uv", "run", "cx.py", "--config", record, "--studio", "call", "propose_version", "-"],
            cwd=ROOT, input=json.dumps(request), text=True, stdout=subprocess.PIPE, timeout=180, check=True)
        reply = json.loads(result.stdout)
        assert reply.get("ok"), (detail, reply.get("error"))
        patch = reply["inline_sass_patch"]
        assert patch["schedule_verdict"]["state"] == "unverified", detail
        assert patch["schedule_verdict"]["next"].startswith("Inspect"), detail
        warning = patch["unverified_schedule"]
        if code == forced:
            assert warning["kind"] == "forced"
            assert any(item["code"] == "raw_needs_exact" for item in warning["forced"])
        else:
            assert warning["kind"] == "raw_words"
            if code == short:
                assert any(dep["pinned"] == 1 and dep["need"] == 4 for dep in warning["deps"])
    print("The CLI reported the raw and forced builds as unverified. Neither was run.")


def download_and_pin(page):
    """The two CPU-only actions in the studio walkthrough work before a first rebuild."""
    page.get_by_role("button", name="Export or import the source", exact=True).click()
    page.locator('[name="srctScope"][value="file"]').check()
    with page.expect_download() as event:
        page.locator("#srctDownload").click()
    assert event.value.path().read_bytes() == DEMO.read_bytes()
    page.locator("#srctClose").click()

    page.wait_for_function("() => window.RefCompare?.known()")
    page.locator("#refChip").click()
    assert not page.locator('#refCtl [data-pin="go"]').count(), "CPU mode offered a GPU comparison"
    page.locator('#refCtl [data-pin="pin"]').click()
    page.wait_for_function("() => RefCompare.known() && RefCompare.pinned()")
    pin = page.evaluate("RefCompare.pinnedRef().version_id")
    assert pin == page.evaluate("AppLive.workingVersion()")
    page.reload(wait_until="domcontentloaded")
    page.wait_for_function("""() => window.Boundary?.buildFor() && window.LiveEdit?.editable()
        && window.RefCompare?.known() && window.AppLive?.workingVersion()""")
    assert page.evaluate("RefCompare.pinnedRef().version_id") == pin
    return pin


def compare_and_unpin(page, pin):
    """The same project's fused version replaces a multiply and an add with one instruction."""
    page.wait_for_function("() => RefCompare.known()")
    assert page.evaluate("RefCompare.pinnedRef().version_id") == pin
    toggle = page.locator("#sdToggle")
    toggle.check()
    page.wait_for_function("""() => document.querySelector("#sdSummary")?.innerText
        .split(/\\s+/).join(" ") === "+1 −2" """, timeout=30_000)
    toggle.uncheck()
    page.locator("#refChip").click()
    page.locator('#refCtl [data-pin="clear"]').click()
    page.wait_for_function("() => RefCompare.known() && !RefCompare.pinned()")
    page.keyboard.press("Escape")
    print("Downloaded the starter, reopened its pin and verified the CPU diff (+1 −2).")


def check_guide(page, studio):
    page.goto(studio + "guide.html#attribution")
    assert page.locator("#attribution").evaluate("note => note.open")
    link = page.get_by_role("link", name="Licenses")
    assert link.get_attribute("href") == "notices.txt"
    response = link.evaluate("a => fetch(a.href).then(r => r.ok && r.text())")
    assert response and all(term in response for term in ("CC BY 4.0", "Lucide", "H5Web"))
    missing = page.evaluate("""() => Array.from(document.links, a => a.hash)
        .filter(hash => hash && !document.getElementById(hash.slice(1)))""")
    assert not missing, missing
    shots = page.evaluate("""async () => Promise.all(Array.from(document.images, async img => {
        img.loading = 'eager';
        await img.decode();
        return [img.getAttribute('src'), img.alt, img.naturalWidth, img.naturalHeight,
                +img.getAttribute('width'), +img.getAttribute('height')];
    }))""")
    folder = ROOT / "studio/kernelscope/webui"
    assert {row[0] for row in shots} == {
        path.relative_to(folder).as_posix() for path in (folder / "guide").iterdir() if path.is_file()
    }
    assert any("FMUL" in row[1] for row in shots)
    for src, alt, width, height, w, h in shots:
        assert alt and (width, height) == (w, h) and (folder / src).stat().st_size <= 250 * 1024, src


def check_generated_example(page, viewer, pinned_ic):
    """Follow the actual Studio link first, then try the independent example source."""
    arch = "sm_120a"
    index = json.loads((ROOT / "sass-isa/schemas" / arch / "witnesses.json").read_bytes())
    kinds = page.request.get(viewer + "api/sampleable", params={"arch": arch}, timeout=90_000).json()
    assert kinds.get("ok") and set(kinds.get("generated", ())) == set(index["vks"])
    button = page.locator("#detailInner #btnGenerated")
    button.wait_for(timeout=30_000)
    assert button.inner_text() == "Example"
    # Loading the example index must leave the word from Studio alone.
    assert int(page.locator("#detailInner .hex-val-full").input_value(), 16) == pinned_ic
    with page.expect_response(lambda r: "/api/variant_sample?" in r.url and "source=generated" in r.url) as event:
        button.click()
    sample = event.value.json()
    assert sample.get("ok") and sample.get("found") and sample["source"] == "schema_generated"
    assert sample["arch"] == arch and sample["vk"].startswith("FMUL_") and not sample.get("kernel")
    word = int(sample["ic_hex"], 16)
    assert word in {int(item, 16) for item in index["vks"][sample["vk"]]["generated"]}
    page.get_by_text("Generated from the schema", exact=False).first.wait_for()
    assert int(page.locator("#detailInner .hex-val-full").input_value(), 16) == word
    # The default sample endpoint must never silently switch to generated words.
    observed = page.request.get(viewer + "api/variant_sample",
                                params={"arch": arch, "vk": sample["vk"]}, timeout=60_000).json()
    assert observed.get("ok") and observed.get("source") != "schema_generated"


def check(page, studio, viewer):
    errors = []
    def check_request(request):
        if request.url == studio + "api/ref_compare":
            errors.append("CPU mode requested a GPU comparison")

    page.on("pageerror", lambda err: errors.append(str(err)))
    page.on("request", check_request)
    page.route("**/*", lambda r: r.continue_() if r.request.url.startswith(
        (studio, viewer, "blob:", "data:")) else r.abort())
    page.set_default_timeout(180_000)
    page.goto(studio, wait_until="domcontentloaded")
    page.wait_for_function("() => window.Boundary?.buildFor() && window.LiveEdit?.editable()")
    page.wait_for_function("() => ['FMUL', 'FADD'].every(op => document.getElementById('sass').innerText.includes(op))")
    page.wait_for_function("() => performance.getEntriesByName('cudaexplorer.editable').length === 1")
    marks = page.evaluate("""() => performance.getEntriesByType('mark')
        .filter(m => m.name.startsWith('cudaexplorer.')).map(m => [m.name.split('.')[1], m.startTime])""")
    assert len(marks) == len(dict(marks)) and set(dict(marks)) == {
        "head", "layout", "source", "sass", "monaco", "editable",
    }, marks
    print("Browser milestones in ms from navigation", {name: round(t, 1) for name, t in marks})
    assert page.request.get(studio + "api/status").json().get("share_links") is False
    assert not page.evaluate("window.KShare?.canShare()")
    assert not page.locator("#srcShareBtn").is_visible()
    opcode = page.locator("#sass a.op-isa[data-opcode=FMUL]").first
    opcode.wait_for()
    fmul = urlsplit(opcode.get_attribute("href"))
    assert fmul.netloc == urlsplit(viewer).netloc and opcode.get_attribute("target") == "_blank"
    assert fmul.fragment.startswith("arch:sm_120a/FMUL/ic:")
    # The original and edited binary each need a current record. A build can
    # show SASS even if the schedule tables did not match their pinned inputs.
    for name in ("current:demo_saxpy_fma", "patch:demo_saxpy_fma:p1"):
        verified_binary(page, studio, name)
    release = json.loads((ROOT / "DISTRIBUTION.json").read_bytes())
    targets = page.evaluate("Boundary.buildTargets().map(t => t.sm_arch)")
    assert sorted(targets) == sorted(release["architectures"] + release["cuda_only"])
    for arch in targets:
        found = page.request.get(viewer + "api/isa_search?q=FFMA&arch=" + arch).json()
        if arch in release["cuda_only"]:
            assert found.get("ok") is False and "supports CUDA compilation" in found["error"], found
        else:
            assert found["ok"] and found["total_variants"] > 0, (arch, found.get("error"))

    word = page.request.post(viewer + "api/modcombo_synth", data={
        "arch": "sm_89", "vk": "FFMA_0223", "mods": "FTZ,SAT", "oracle": False,
    }).json()
    assert word.get("ok") and word["verdict"] == "routed" and "FFMA.FTZ.SAT" in word["text"], word

    lines = page.request.post(viewer + "api/assemble_lines", data={
        "arch": "sm_89", "lines": ["NOP ;", "EXIT ;"], "cubin": True,
    }).json()
    assert lines.get("ok") and lines.get("cubin_b64"), lines.get("cubin_refused") or lines.get("error")
    cubin = base64.b64decode(lines["cubin_b64"], validate=True)
    words = b"".join(int(row["ic_hex"], 16).to_bytes(16, "little") for row in lines["rows"])
    assert cubin.startswith(b"\x7fELF") and len(words) == 32 and words in cubin

    deadline = time.monotonic() + 90
    while True:
        info = page.request.get(viewer + "api/corpus_meta").json()
        if not info.get("warming") or time.monotonic() >= deadline:
            break
        time.sleep(0.5)
    summary = json.loads((ROOT / "sass-isa/viewer/gallery/meta.json").read_bytes())
    assert info["ok"] and info["meta"]["kernels"] == summary["kernels"]
    assert set(summary["arch_kernels"]) == set(release["architectures"])
    for group, query, path in (("demos", "FFMA", "studio/kernelscope/demos/"),
                               ("registry", "FFMA", "registry/"), ("ptx", "HMMA", None)):
        result = page.request.get(viewer + f"api/search?arch=sm_89&dir={group}&q={query}&limit=1").json()
        assert result["ok"] and result["total_matches"] > 0, result
        hit = result["results"][0]
        kid = hit["id"]
        kernel = page.request.get(viewer + f"api/kernel?id={kid}&arch=sm_89").json()
        assert kernel["ok"] and kernel["ptx"] and kernel["linemap"]
        if path:
            assert kernel["srctext"] and all(p.startswith(path) for p in kernel["srctext"])
        else:
            assert not kernel.get("srctext")
        assert kernel["ic_present"] == len(kernel["sass"]) > 0 and "ic_error" not in kernel
        for address, text, word in hit["examples"]:
            assert kernel["sass"][address // 16] == [address, text]
            assert kernel["ic"][address // 16] == word
    paired = page.request.get(viewer + "api/search?arch=sm_89&q=FFMA&q2=FFMA&stall_a_min=1&limit=1").json()
    assert paired["ok"] and paired["total_matches"] and paired["stall_skipped"] == 0, paired
    regex = page.request.get(viewer + "api/search?arch=sm_89&q=LDG%7CSTG&limit=1").json()
    assert regex["ok"] and regex["total_matches"] > 0, regex

    def choose(arch):
        card = page.evaluate("a => Boundary.buildTargets().find(t => t.sm_arch === a).gpu_type", arch)
        page.locator("#bndChip").click()
        page.locator(f'#bndCtl [data-build-for="{card}"]').click()
        page.wait_for_function("card => Boundary.buildFor() === card", arg=card)
        page.keyboard.press("Escape")

    def build(source=None):
        if source:
            page.locator(".monaco-editor:visible").first.click(position={"x": 140, "y": 60})
            page.keyboard.press("Control+a")
            page.evaluate("s => navigator.clipboard.writeText(s)", source)
            page.keyboard.press("Control+v")
        page.wait_for_function("() => !document.getElementById('edGo').disabled")
        with page.expect_response(lambda r: r.request.method == "POST" and r.url.endswith("/api/recompile")) as event:
            page.click("#edGo")
        return event.value.json()

    pin = download_and_pin(page)
    choose("sm_107a")
    refused = build()
    assert not refused["ok"] and "supports CUDA compilation" in refused["error"], refused
    built = build(PLAIN)
    assert built["ok"] and built["arch"] == "sm_107a", built
    # An early /recompile response carries a listing. The studio publishes
    # the version ID after /recompile_upgrade and the optional inline patch.
    def saved_version(arch, instruction):
        page.wait_for_function("""([target, op]) => AppLive.arch() === target && !AppLive.isPreVerify()
            && !document.getElementById('edGo').disabled && document.getElementById('sass').innerText.includes(op)
            && AppLive.workingVersion()""", arg=[arch, instruction])
        active = page.evaluate("AppLive.workingVersion()")
        index = page.request.get(studio + "data/vindex.json").json()
        target = next(v["target"] for v in index["versions"] if v["id"] == active)
        assert active.startswith("v_") and active in index["aliases"].values(), active
        assert target["kernel"] == "demo_saxpy_fma" and target["arch"] == arch, target
        return active

    held = saved_version("sm_107a", "STG")
    page.click("#steToggle")
    page.wait_for_function("""() => document.querySelector('#sbToast:not([hidden])')?.innerText.includes('supports CUDA compilation')
        && !SassEditor.isOpen()""")
    choose("sm_120a")
    reply = page.request.post(studio + "api/sass_textedit", data={"name": "demo_saxpy_fma", "function": "saxpy"})
    assert reply.status == 409 and reply.json()["code"] == "cuda_only_arch", (reply.status, reply.json().get("code"))
    original = DEMO.read_text()
    fused = original[:original.index("        FMUL")] + "        " + original[original.index("FFMA.FTZ $output"):]
    built = build(fused)
    assert built["ok"] and built["arch"] == "sm_120a", built
    current = saved_version("sm_120a", "FFMA")
    assert current != held
    compare_and_unpin(page, pin)
    # Rebuilding the same name must not enable SASS operations on its older CUDA-only version.
    for op, body in [
        ("sass_diff", {"a": held, "b": current}),
        ("sass_diff", {"a": current, "b": held[:14]}),
        ("diff", {"name": "demo_saxpy_fma", "kind": "sass", "a": held, "b": current}),
        ("sass_capture", {"version": held}),
        ("sassrun", {"name": "demo_saxpy_fma", "version_id": held[:14], "function": "saxpy", "dry_run": True}),
    ]:
        response = page.request.post(studio + "api/" + op, data=body)
        assert response.status == 409 and response.json().get("code") == "cuda_only_arch", (op, response.status)
    # Create a real gallery entry. The dropdown can load from metadata even
    # in an incomplete install that omitted the source or the adjacent plan.
    page.click("#ksNewBtn")
    page.locator("#kcNewExamples").wait_for()
    assert page.locator('#kcNewExamples optgroup[label="Starters"] option').count() == 6
    assert page.locator('#kcNewExamples optgroup[label="Short examples"] option').count() == 18
    assert page.locator('#kcNewExamples optgroup[label="Tutorials"] option').count() == 17
    page.select_option("#kcNewExamples", "starter_saxpy_fma")
    assert "FFMA" in page.inner_text("#kcNewGlimpse")
    page.select_option("#kcNewExamples", "starter_complex_math")
    assert "__fdiv_rn" in page.inner_text("#kcNewExampleNote")
    page.select_option("#kcNewExamples", "example_sched")
    assert "W0" in page.inner_text("#kcNewGlimpse")
    page.fill("#kcNewName", "my_scoreboards")
    with page.expect_response(lambda r: r.request.method == "POST" and r.url.endswith("/api/kernel_new")
                              and not r.request.post_data_json.get("dry_run")) as event:
        page.click("#kcNewCreate")
    created = event.value.json()
    assert created.get("ok") and created.get("created"), created.get("error")
    assert created["inline_sass_patch"]["patch_id"] == 1
    assert created["plan_saved"]["function"] == "demo_sched"
    page.wait_for_function("() => !KCatalog.stats().newOpen && AppLive.arch() === 'sm_120a'")
    info = page.request.post(studio + "api/plan", data={
        "name": "my_scoreboards", "function": "demo_sched", "format": "toml",
    }).json()
    plan = ROOT / "studio/kernelscope/demos/inline_sass/demo13_sched.toml"
    assert info.get("ok") and not info.get("broken") and info["source"] == plan.read_text()

    # The studio link opens the original word, which the Decode readout shows. The heading names the word's
    # variant beside that variant's schema sample, whose reserved modifier names (FMUL.FTZ's variant samples
    # as FMUL.INVALID0) must be marked as placeholders and never read as the word itself.
    page.goto(viewer + "#" + fmul.fragment)
    page.wait_for_function(
        '() => /FMUL(\\.FTZ)? R/.test(document.getElementById("detailDecodeReadout")?.innerText || "")',
        timeout=90_000,
    )
    heading = page.locator("#detailInner .sample-line").first
    text = heading.inner_text()
    marked = "".join(heading.locator(".tok-rsv").all_inner_texts())
    assert "Variant FMUL_" in text and text.count("INVALID") == marked.count("INVALID"), (text, marked)
    check_generated_example(page, viewer, int(fmul.fragment.split("/ic:", 1)[1], 16))
    heading.get_by_role("link", name="Find FMUL examples").click()
    page.locator(".search-kernel").first.wait_for(timeout=45_000)
    assert "arch:sm_120a/view:search/" in page.url and "FMUL" in page.url

    page.goto(viewer + "#arch:sm_89/view:browse/FFMA")
    page.locator("#atlasHost .at-head.op .at-mnem").first.wait_for(timeout=90_000)
    check_assembly(page)
    check_guide(page, studio)
    assert not errors, errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--starters", action="store_true", help="also check starter plans and raw SASS warnings")
    args = parser.parse_args()
    with sync_playwright() as driver, driver.chromium.launch() as browser, servers() as (studio, viewer, output):
        page = browser.new_page(viewport={"width": 1560, "height": 950},
                                permissions=["clipboard-read", "clipboard-write"])
        if sys.platform == "darwin":
            # the cookie that the IDE's and the viewer's every later request needs, kept by the page's context
            assert page.request.get(keyed_address(output)).ok
        check(page, studio, viewer)
        if args.starters:
            check_starters(page, studio)
            check_raw_controls(output)
        page.close()
    print("The verified starter binaries, ISA viewer, CUDA-only target, SASS rebuild and short example passed.")
