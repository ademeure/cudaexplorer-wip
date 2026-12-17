#!/usr/bin/env python3
"""Start a scratch KernelScope serve and screenshot one of its pages with headless Chromium.

    python3 scripts/shot.py [--cu FILE.cu ...] [--arch sm_89] PAGE OUT.png [WIDTH HEIGHT WAIT_MS] [ACTION ...]

The serve runs in this process over the real webui files and a private, empty data folder in a temporary
directory, so it never reads or writes a workspace. Each --cu file is built into it first through
``/api/recompile``, which needs nvcc; without one the catalog stays empty. An ACTION runs after the page loaded
and WAIT_MS passed: "click:#selector", "select:#id=value", "fill:#id=value" or "wait:#selector".

It needs playwright and its Chromium (``pip install playwright && playwright install chromium``), and the
serve's Python dependencies on PYTHONPATH, as for ``lineinfo_split.cli serve``.
"""
import argparse
import os
import signal
import sys
import tempfile
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
WEBUI = os.path.join(HERE, "..", "webui")
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)


def private_webui(root):
    """``<root>/webui``: a symlink to every entry of the real webui except data/, which is a new empty folder."""
    webui = os.path.join(root, "webui")
    os.mkdir(webui)
    for entry in os.listdir(WEBUI):
        if entry != "data":
            os.symlink(os.path.abspath(os.path.join(WEBUI, entry)), os.path.join(webui, entry))
    os.mkdir(os.path.join(webui, "data"))
    return webui


def act(page, action):
    kind, _, val = action.partition(":")
    sel, _, value = val.partition("=")
    if kind == "click":
        page.click(val)
    elif kind == "select":
        page.select_option(sel, value)
    elif kind == "fill":
        page.fill(sel, value)
    elif kind == "wait":
        page.wait_for_selector(val)
    else:
        raise SystemExit(f"shot: unknown action {action!r}")
    page.wait_for_timeout(600)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cu", action="append", default=[], help="a CUDA file to build into the serve first")
    ap.add_argument("--arch", default="sm_89", help="the GPU target of the serve and its builds")
    ap.add_argument("page")
    ap.add_argument("out")
    ap.add_argument("rest", nargs="*", help="WIDTH HEIGHT WAIT_MS, then actions")
    args = ap.parse_args()
    numbers = [int(x) for x in args.rest[:3] if x.isdigit()]
    width, height, wait = (numbers + [1680, 1020, 1500][len(numbers):])[:3]
    actions = args.rest[len(numbers):]
    out = os.path.abspath(args.out)
    for sig in (signal.SIGTERM, signal.SIGHUP):   # so the temporary directory goes on a kill too
        signal.signal(sig, lambda n, _f: sys.exit(128 + n))
    os.environ.setdefault("KERNELSCOPE_NO_PREWARM", "1")   # the warm workers a shot never uses
    os.environ.setdefault("KBOX_MCP_OFFLINE", "1")   # so the picture never depends on a real GPU boundary
    from playwright.sync_api import sync_playwright
    from lineinfo_split.serve.startup import make_server
    from install_demos import post
    with tempfile.TemporaryDirectory(prefix="kscope-shot-") as tmp:
        for name in ("XDG_STATE_HOME", "KSCOPE_SHARE_DIR", "KBOX_VERDICT_STORE", "KBOX_MCP_CACHE_DIR"):
            os.environ[name] = os.path.join(tmp, name.lower())
        webui = private_webui(tmp)
        srv = make_server(host="127.0.0.1", port=0, webui_dir=webui, data_dir=os.path.join(webui, "data"),
                          workdir=os.path.join(tmp, "work"), arch=args.arch)
        threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        try:
            for path in args.cu:
                name = os.path.splitext(os.path.basename(path))[0]
                with open(path, encoding="utf-8") as f:
                    post(base, "recompile", dict(name=name, source=f.read(), arch=args.arch, need_ptx=False))
            with sync_playwright() as p:
                browser = p.chromium.launch(args=["--no-sandbox"])
                page = browser.new_page(viewport={"width": width, "height": height})
                page.goto(f"{base}/{args.page}")
                page.wait_for_timeout(wait)
                for action in actions:
                    act(page, action)
                page.screenshot(path=out, full_page=False)
                browser.close()
        finally:
            srv.shutdown()
            srv.server_close()
    print("wrote", out)


if __name__ == "__main__":
    main()
