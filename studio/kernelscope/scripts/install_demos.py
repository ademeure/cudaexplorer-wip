#!/usr/bin/env python3
"""Build a folder of demo kernels into a running KernelScope serve.

Each ``.cu`` file in --directory is sent to the serve's ``/api/recompile`` under its file name, and a file with
an ``__sass__`` block is then patched with ``/api/inline_sass``. The example installers under
``studio/kernelscope/examples`` and ``studio/kernelscope/demos`` import ``post`` from here.

A request to the box's own serve (``http://127.0.0.1:8321``) carries the agent token from
``~/.config/kscope-agents/agent.token`` when that file is there, because a serve that keeps personal workspaces
answers no unnamed caller. It goes straight to the serve, past any proxy, and follows no redirect. A request to
any other serve goes without a token."""
import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lineinfo_split.client import local_agent_token, loopback_opener  # noqa: E402


def post(base, op, body, timeout=600):
    """The serve's JSON reply to ``op`` with ``body``. An HTTP error, a reply without ``ok``, or a plan whose
    evaluation broke raises RuntimeError."""
    token = local_agent_token(base)
    headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {token}"} if token else {})}
    req = urllib.request.Request(base.rstrip("/") + "/api/" + op, data=json.dumps(body).encode(), headers=headers)
    opener = loopback_opener() if token else urllib.request.build_opener()
    try:
        with opener.open(req, timeout=timeout) as response:
            result = json.load(response)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"{op}: HTTP {exc.code}: {exc.read().decode()}") from exc
    if not result.get("ok"):
        raise RuntimeError(f"{op}: {result}")
    if op == "plan" and "source" in body and result.get("broken"):
        raise RuntimeError(f"plan evaluation failed: {result.get('eval')}")
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="http://127.0.0.1:8321")
    ap.add_argument("--arch", required=True, help="GPU target, e.g. sm_103a for B300")
    ap.add_argument("--directory", type=Path, default=Path(__file__).resolve().parents[1] / "demos/inline_sass")
    ap.add_argument("--refs", action="store_true", help="also build and pin the demo1/7/14 reference twins")
    args = ap.parse_args()
    paths = sorted(args.directory.glob("*.cu"))
    if not paths:
        ap.error(f"no CUDA sources in {args.directory}")
    failures = []
    for path in paths:
        try:
            source = path.read_text()
            built = post(args.base, "recompile", dict(name=path.stem, source=source, arch=args.arch, need_ptx=False))
            if "__sass__(" in source:
                # the patch is for the state the build made, its reply's `working`
                post(args.base, "inline_sass", dict(name=path.stem, expect=built.get("working")))
            if args.refs and path.stem in ("demo1_alias", "demo7_else", "demo14_fast_div"):
                post(args.base, "inline_sass_ref", dict(name=path.stem))
            print(f"{path.stem}: installed", flush=True)
        except Exception as exc:
            failures.append(path.stem)
            print(f"{path.stem}: FAILED: {exc}", flush=True)
    if failures:
        raise SystemExit("Failed: " + ", ".join(failures))


if __name__ == "__main__":
    main()
