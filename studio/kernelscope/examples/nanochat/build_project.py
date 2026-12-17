#!/usr/bin/env python3
"""Build (and optionally install) the nanochat-block project@2 bundle.

  python build_project.py                 # write nanochat-block.project.json
  python build_project.py --post URL      # POST to a running serve

One target (nanochat_block.cu + 3 .cuh), three kernels, every one pre-bound
to the REAL captured activations from capture_block.py (copy
examples/nanochat/data/*.h5 into the serve's <data>/nc/).  Dims are the
capture's real shapes: B=1 T=64 C=256 H=4 D=64.
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))

DIMS = {"B": 1, "T": 64, "C": 256, "H": 4, "D": 64, "D2": "D/2",
        "N": "B*T*C", "FCH": "B*T*4*C",
        "buffer_elems": "B*T*max(4*C, H*D)"}
DEFAULTS = {"launch": {"grid": "ceil_div(N, 256)", "block": [256, 1, 1],
                       "shmem": 0}}

_E = {
    # one block per row, tree reduction in shmem (blockDim floats)
    "nb::rmsnorm_forward_kernel": {
        "dims": {"N": "B*T"},
        "launch": {"grid": "B*T", "block": [256, 1, 1], "shmem": "256*4"},
        "input": {"per_buffer": {
            "1": {"pattern": "h5", "path": "nc/nc_rmsnorm.h5",
                  "dataset": "input_0"}}}},
    # one thread per rotation pair over B*T*H*(D/2)
    "nb::rotary_forward_kernel": {
        "launch": {"grid": "ceil_div(B*T*H*D2, 256)", "block": [256, 1, 1]},
        "input": {"per_buffer": {
            "1": {"pattern": "h5", "path": "nc/nc_rotary.h5",
                  "dataset": "input_0"},
            "2": {"pattern": "h5", "path": "nc/nc_rotary.h5",
                  "dataset": "input_1"},
            "3": {"pattern": "h5", "path": "nc/nc_rotary.h5",
                  "dataset": "input_2"}}}},
    # elementwise over the MLP hidden (B,T,4C)
    "nb::relu2_forward_kernel": {
        "dims": {"n": "FCH"},
        "launch": {"grid": "ceil_div(FCH, 256)", "block": [256, 1, 1]},
        "input": {"per_buffer": {
            "1": {"pattern": "h5", "path": "nc/nc_relu2.h5",
                  "dataset": "input_0"}}}},
}


def project():
    files = {}
    src = os.path.join(HERE, "src")
    for n in sorted(os.listdir(src)):
        with open(os.path.join(src, n), encoding="utf-8") as f:
            files[n] = {"content": f.read()}
    return {
        "schema": "lineinfo-split/project@2",
        "name": "nanochat-block",
        "files": files,
        "targets": [{"id": "nb", "main": "nanochat_block.cu",
                     "include_dirs": ["."]}],
        "dims": dict(DIMS),
        "defaults": DEFAULTS,
        "entries": dict(_E),
        "notes": ("nanochat (karpathy/nanochat, MIT) block primitives — "
                  "weightless RMSNorm, half-split rotary (base 100000), "
                  "relu^2 — hand-ported and bound to REAL captured "
                  "activations (capture_block.py; copy data/*.h5 into the "
                  "serve's <data>/nc/)."),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--post", metavar="URL")
    args = ap.parse_args()
    doc = project()
    out = os.path.join(HERE, "nanochat-block.project.json")
    if not args.post:
        with open(out, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=1)
        print("wrote", out)
        return
    import urllib.request
    body = json.dumps({"id": "nanochat-block", "project": doc}).encode()
    req = urllib.request.Request(
        args.post.rstrip("/") + "/api/project_save", data=body,
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        print("nanochat-block ->", json.load(r))


if __name__ == "__main__":
    main()
