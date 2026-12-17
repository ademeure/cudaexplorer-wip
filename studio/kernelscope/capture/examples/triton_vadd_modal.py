"""Capture demo_triton_dsl's build for one more arch on a Modal GPU (an example).

An imported kernel runs only by replaying a launch captured on its exact cubin, so each arch that
the starting kernel demo_triton_dsl ships (studio/kernelscope/demos/starting/triton_dsl/<arch>/)
needs one run of the Triton program, with the capture on, on a GPU of that arch. This app runs
``tests/gpu_launch_cases.py triton_vadd`` once on the GPU ``GPU`` names, in an image with the Triton
the other builds used (3.7.1, which torch 2.12.1+cu132 pins), and writes the fixture directory
the case checked on the GPU (the replay is bit-exact, the host oracle ``x + 2y`` holds, the
unpatched control differs)::

    modal run triton_vadd_modal.py --out <new>/bundle

Both shipped builds were made this way on 2026-10-31: sm_103a on a B300 (about 0.1 USD) and sm_120a
on an RTX-PRO-6000. Then import it into a
scratch store and write its plan with ``plan_generate`` (TUTORIAL_BUNDLES.md, "A starting kernel a
DSL built").
"""
from __future__ import annotations

import json
import os

import modal

CAPTURE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # studio/kernelscope/capture
SOURCE = os.path.join(os.path.dirname(CAPTURE), "tests", "fixtures", "import", "_src", "triton_vadd.py")
GPU = "B300"            # the arch to capture for: a GPU of it (sm_103a here)

app = modal.App("kscope-triton-vadd-capture")
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.12.1", index_url="https://download.pytorch.org/whl/cu132")
         .pip_install("numpy")
         .add_local_dir(CAPTURE, "/kscope/capture", ignore=["**/__pycache__", "*.egg-info"])
         .add_local_file(SOURCE, "/kscope/src/triton_vadd.py"))


# a short cap: the case takes about 30 s, and a GPU bills by the second
@app.function(gpu=GPU, image=image, timeout=150)
def capture() -> dict:
    import subprocess
    import sys
    import tempfile
    import triton
    tbin = os.path.join(os.path.dirname(triton.__file__), "backends", "nvidia", "bin")
    work = tempfile.mkdtemp(prefix="kscope_")
    fixture = os.path.join(work, "fixture")
    env = dict(os.environ, KSCOPE_HOST="modal", KSCOPE_FIXTURE_SRC="/kscope/src",
               TRITON_CACHE_DIR=os.path.join(work, "tc"), PYTHONUNBUFFERED="1",
               PATH=tbin + os.pathsep + os.environ.get("PATH", ""))
    p = subprocess.run([sys.executable, "/kscope/capture/tests/gpu_launch_cases.py", "triton_vadd",
                        os.path.join(work, "sink"), "--fixture", fixture],
                       capture_output=True, text=True, env=env, timeout=110)
    files = {}
    for root, _, names in os.walk(fixture):
        for n in names:
            with open(os.path.join(root, n), "rb") as f:
                files[os.path.relpath(os.path.join(root, n), fixture)] = f.read()
    return {"rc": p.returncode, "stdout": p.stdout[-4000:], "stderr": p.stderr[-4000:], "files": files}


@app.local_entrypoint()
def main(out: str):
    if os.path.lexists(out):
        raise SystemExit(f"{out} exists: name a new directory")
    r = capture.remote()
    for rel, data in r["files"].items():
        dest = os.path.join(out, rel)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        with open(dest, "wb") as f:
            f.write(data)
    print(json.dumps({k: v for k, v in r.items() if k != "files"}, indent=1))
    if r["rc"] or not r["files"]:
        raise SystemExit("the capture did not pass its own checks: nothing to ship")
