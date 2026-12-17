#!/usr/bin/env python3
"""Build (and optionally install) the two llm.c proof-of-concept project@2 bundles.

  python build_projects.py                  # write llmc-train / llmc-dev-cuda .project.json
  python build_projects.py --post URL       # POST both to a running serve

Plans travel beside the bundles (plans/, from gen_plans.py; install_plans.py posts them);
demo.sh runs both. ``llmc-train``: train_gpt2.cu and its 21-header closure, one target with 25
entries. ``llmc-dev-cuda``: 22 dev/cuda TUs sharing common.h, whose kernel names deliberately
collide across targets. Shared dims (GPT-2 124M, small batch): B=1, T=64, C=768, NH=12,
V=50257, N=B*T*C, buffer_elems=B*T*max(4*C, V).
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

DIMS = {"B": 1, "T": 64, "C": 768, "NH": 12, "V": 50257, "Vp": 50304,
        "HS": "C/NH", "N": "B*T*C", "buffer_elems": "B*T*max(4*C, Vp)"}
DEFAULTS = {"launch": {"grid": "ceil_div(N, 256)", "block": [256, 1, 1],
                       "shmem": 0}}

# Per-entry overrides for what the global default cannot describe (grid semantics, 2-D launches,
# dynamic smem, overloaded scalar names), mirroring the host launch sites (file:line noted).
_E = {
    # attention.cuh:215/233/259/274 — (B,N=T,NH,d=HS), grid covers B*NH*T*HS
    **{f"train_gpt2::{k}": {
        "dims": {"N": "T", "d": "HS"},
        "launch": {"grid": "ceil_div(B*NH*T*HS, 256)", "block": [256, 1, 1]}}
       for k in ("permute_kernel", "permute_kernel_backward",
                 "unpermute_kernel", "unpermute_kernel_backward")},
    # attention.cuh:223 — softmax rows are B*NH; one warp per row of T
    "train_gpt2::softmax_forward_kernel5": {
        "dims": {"N": "B*NH"},
        "launch": {"grid": "ceil_div(B*NH*T*32, 256)", "block": [256, 1, 1]}},
    # attention.cuh:266 — 2-D grid [T/4, B*NH]
    "train_gpt2::softmax_autoregressive_backward_inplace_kernel": {
        "launch": {"grid": ["ceil_div(T, 4)", "B*NH", 1],
                   "block": [256, 1, 1]}},
    # fused_classifier.cuh:147 — one block per row (N=B*T), P = padded vocab
    "train_gpt2::fused_classifier_kernel5": {
        "dims": {"P": "Vp"},
        "launch": {"grid": "B*T", "block": [1024, 1, 1]}},
    # layernorm.cuh:437-449 — warp-x layout, block_y=8, smem=(2+8)*C*bf16
    "train_gpt2::layernorm_forward_kernel6": {
        "dims": {"N": "B*T"},
        "launch": {"grid": "ceil_div(B*T, 8)", "block": [32, 8, 1],
                   "shmem": "(2+8)*C*2"}},
    "train_gpt2::layernorm_forward_kernel3": {
        "dims": {"N": "B*T"},
        "launch": {"grid": "ceil_div(B*T*32, 256)", "block": [256, 1, 1]}},
    # layernorm.cuh:478-482 — fused residual: same warp-x layout, 2x smem
    "train_gpt2::fused_residual_forward_kernel5": {
        "dims": {"N": "B*T"},
        "launch": {"grid": "ceil_div(B*T, 8)", "block": [32, 8, 1],
                   "shmem": "(2+2*8)*C*2"}},
    # layernorm.cuh:495-503 — occupancy grid (any works: last-block flag),
    # smem=(2*C + 2*(512-32)*4)*f32; scratch (param 3) MUST start zeroed
    "train_gpt2::layernorm_backward_kernel10": {
        "launch": {"grid": 56, "block": [512, 1, 1],
                   "shmem": "(2*C + 2*(512-32)*4)*4"},
        "input": {"per_buffer": {"3": {"pattern": "zero"}}}},
    # matmul.cuh:255-266 — block (4,8,z), OC_per_warp=64 at bf16, grid_y=1
    "train_gpt2::matmul_backward_bias_kernel9": {
        "dims": {"OC": "4*C"},
        "launch": {"grid": ["ceil_div(4*C, 64)", 1, 1],
                   "block": [4, 8, 16]}},
    # matmul.cuh:272 — reduce over OC columns
    "train_gpt2::reduce_add_sum_kernel": {
        "dims": {"OC": "4*C"},
        "launch": {"grid": "ceil_div(4*C, 256*4)", "block": [256, 1, 1]}},
    # cuda_utils.cuh — single-block reduction
    "train_gpt2::global_sum_single_block_kernel": {
        "launch": {"grid": 1, "block": [1024, 1, 1]}},
}

# Real GPT-2 124M activations (capture_kqv.py -> <data>/kqv/*.h5) at B=1, T=64: fch = B*T*4C
# (pre-GELU), kqv input_0 = B*T*3C (fused QKV out), input_1 = B*T*C (post-ln1), tokens = T ids.
_H5 = {
    "train_gpt2::gelu_forward_kernel2": {
        "1": ("gpt2_fch_L10.h5", "input_0")},
    "train_gpt2::gelu_backward_inplace_kernel": {
        "1": ("gpt2_fch_L10.h5", "input_0")},
    "train_gpt2::permute_kernel": {
        "3": ("gpt2_kqv_L10.h5", "input_0")},
    "train_gpt2::layernorm_forward_kernel3": {
        "3": ("gpt2_kqv_L10.h5", "input_1")},
    "train_gpt2::residual_forward_kernel": {
        "1": ("gpt2_kqv_L2.h5", "input_1"),
        "2": ("gpt2_kqv_L10.h5", "input_1")},
    "train_gpt2::encoder_forward_kernel3": {
        "1": ("gpt2_tokens.h5", "input_0")},
}


def _with_real_data(entries, h5map):
    """Deep-merge h5 per-buffer bindings into per-entry overrides."""
    import copy
    entries = copy.deepcopy(entries)
    for key, bufs in h5map.items():
        ov = entries.setdefault(key, {})
        pb = ov.setdefault("input", {}).setdefault("per_buffer", {})
        for pi, (fname, ds) in bufs.items():
            pb[pi] = {"pattern": "h5", "path": f"kqv/{fname}", "dataset": ds}
    return entries


def read_tree(root):
    files = {}
    for dirpath, _dirs, names in os.walk(root):
        for n in sorted(names):
            p = os.path.join(dirpath, n)
            rel = os.path.relpath(p, root).replace(os.sep, "/")
            with open(p, encoding="utf-8") as f:
                files[rel] = {"content": f.read()}
    return files


def train_project():
    files = read_tree(os.path.join(HERE, "train"))
    return {
        "schema": "lineinfo-split/project@2",
        "name": "llmc-train",
        "files": files,
        "targets": [{"id": "train_gpt2", "main": "train_gpt2.cu",
                     "include_dirs": ["."]}],
        "dims": dict(DIMS),
        "defaults": DEFAULTS,
        "entries": _with_real_data(_E, _H5),
        "notes": ("llm.c (karpathy/llm.c @ f1e2ace, MIT) train_gpt2.cu + "
                  "include closure; one CUDA-13 cudaMemAdvise fix, marked "
                  "[kernelscope import] in llmc/cuda_utils.cuh. Six kernels "
                  "ship BOUND to real GPT-2 124M activations (kqv/*.h5 — "
                  "capture_kqv.py; copy examples/llmc/data/*.h5 into the "
                  "serve's <data>/kqv/)."),
    }


# dev/cuda overrides, read off each file's host launcher (floatX = bf16 where used; the
# attention/softmax/matmul-forward/trimat/layernorm-forward files are float): block shapes,
# dynamic smem, scalars outside the vocabulary and zero-seeded accumulators.
_ED = {
    # layernorm_backward.cu:1265-1281 — ceil_div(32*N,256) warp-per-row,
    # smem 2*C floats; params 11/12 are host-memset f32 accumulators
    "layernorm_backward::layernorm_backward_kernel2": {
        "dims": {"N": "B*T"},
        "launch": {"grid": "ceil_div(32*B*T, 256)", "block": [256, 1, 1],
                   "shmem": "2*C*4"},
        "input": {"per_buffer": {"11": {"pattern": "zero"},
                                 "12": {"pattern": "zero"}}}},
    # :1283-1298 — strided grid (host: SM-count based; any resident count)
    **{f"layernorm_backward::layernorm_backward_{k}": {
        "launch": {"grid": 8, "block": [256, 1, 1], "shmem": "2*C*4"}}
       for k in ("kernel3", "kernel4")},
    # :1300-1310 — scratch (param 3) is a zeroed f32 accumulator + flag
    "layernorm_backward::layernorm_backward_kernel5": {
        "launch": {"grid": 8, "block": [1024, 1, 1], "shmem": "(2*C+1)*4"},
        "input": {"per_buffer": {"3": {"pattern": "zero"}}}},
    **{f"layernorm_backward::layernorm_backward_{k}": {
        "launch": {"grid": 8, "block": [512, 1, 1], "shmem": "(2*C+1)*4"},
        "input": {"per_buffer": {"3": {"pattern": "zero"}}}}
       for k in ("kernel6", "kernel7", "kernel8")},
    # :1355-1362 — smem (2C + 2*block + 1) floats
    "layernorm_backward::layernorm_backward_kernel9": {
        "launch": {"grid": 8, "block": [512, 1, 1],
                   "shmem": "(2*C + 2*512 + 1)*4"},
        "input": {"per_buffer": {"3": {"pattern": "zero"}}}},
    # :1365-1380 — block forced ≤512; rounded_C=C at C=768; f128::size=4
    "layernorm_backward::layernorm_backward_kernel10": {
        "launch": {"grid": 8, "block": [512, 1, 1],
                   "shmem": "(2*C + 2*(512-32)*4)*4"},
        "input": {"per_buffer": {"3": {"pattern": "zero"}}}},

    # matmul_backward_bias.cu:495-512 — dim3(ceil(OC/256), gy) ×
    # dim3(32,16), smem 256 floats; dbias IS the zeroed f32 buffer here
    "matmul_backward_bias::matmul_backward_bias_kernel7": {
        "dims": {"OC": "4*C", "block_size": 512},
        "launch": {"grid": ["ceil_div(4*C, 256)", 2, 1],
                   "block": [32, 16, 1], "shmem": "256*4"},
        "input": {"per_buffer": {"0": {"pattern": "zero"}}}},
    # :516-553 — dim3(ceil(OC/64), 1) × dim3(4,8,16); OC_per_warp = 8*8;
    # one key covers both bool_constant instantiations
    **{f"matmul_backward_bias::matmul_backward_bias_{k}": {
        "dims": {"OC": "4*C"},
        "launch": {"grid": ["ceil_div(4*C, 64)", 1, 1],
                   "block": [4, 8, 16]},
        "input": {"per_buffer": {"0": {"pattern": "zero"}}}}
       for k in ("kernel8", "kernel9")},
    # :553 — dst[i] = Σ_j src[j*n+i] over m rows; grid ceil(OC/(256*f128))
    "matmul_backward_bias::reduce_add_sum_kernel": {
        "dims": {"n": "4*C", "m": 8},
        "launch": {"grid": "ceil_div(4*C, 1024)", "block": [256, 1, 1]}},

    # trimat_forward.cu:246 — 128×128 macro-tiles need T ≥ 128;
    # dim3(T/128, T/128, NH*B) × dim3(16,16); one key, 4 instantiations
    "trimat_forward::trimul_global": {
        "dims": {"T": 128},
        "launch": {"grid": ["T/128", "T/128", "NH*B"],
                   "block": [16, 16, 1]},
        "args": {"0": {"count": "B*NH*T*T"}, "1": {"count": "B*T*3*C"}}},

    # layernorm_forward.cu:420-436 — N here is ROWS (B*T), not B*T*C
    "layernorm_forward::layernorm_forward_kernel1": {
        "dims": {"N": "B*T"},
        "launch": {"grid": "ceil_div(B*T, 256)", "block": [256, 1, 1]}},
    # :434/:436 — one block per row; block_size param == blockDim.x
    **{f"layernorm_forward::{k}": {
        "dims": {"N": "B*T", "block_size": 256},
        "launch": {"grid": "B*T", "block": [256, 1, 1], "shmem": "256*4"}}
       for k in ("mean_kernel", "rstd_kernel")},
    # :484-495 — dim3(32, 8); smem (2+8)*C floats
    "layernorm_forward::layernorm_forward_kernel6": {
        "dims": {"N": "B*T"},
        "launch": {"grid": "ceil_div(B*T, 8)", "block": [32, 8, 1],
                   "shmem": "(2+8)*C*4"}},

    # fused_residual_forward.cu:488-527 — warp-per-row dim3(32,8) (bf16)
    **{f"fused_residual_forward::{k}": {
        "dims": {"N": "B*T"},
        "launch": {"grid": "ceil_div(B*T, 8)", "block": [32, 8, 1]}}
       for k in ("fused_residual_forward3", "fused_residual_forward_kernel4")},
    "fused_residual_forward::fused_residual_forward_kernel5": {
        "dims": {"N": "B*T"},
        "launch": {"grid": "ceil_div(B*T, 8)", "block": [32, 8, 1],
                   "shmem": "(2+8)*C*2"}},
    # :532-548 at block 256 — warps_per_token = C/8/32 = 3, block_z = 2,
    # block_y = 4; smem (2+block_z)*C*bf16 + 64*4*block_z; resident grid
    "fused_residual_forward::fused_residual_forward_kernel6": {
        "dims": {"N": "B*T"},
        "launch": {"grid": 8, "block": [32, 4, 2],
                   "shmem": "(2+2)*C*2 + 64*4*2"}},

    # attention_backward.cu:826 — kernel6<BS><<<dim3(T, B*NH), BS>>>;
    # per-symbol keys (block must equal the template arg)
    **{("attention_backward::_Z39softmax_autoregressive_backward_"
        f"kernel6ILi{bs}EEvPfPKfS2_iiii"): {
        "launch": {"grid": ["T", "B*NH", 1], "block": [bs, 1, 1]}}
       for bs in (32, 64, 128, 256, 512, 1024)},

    # attention_forward.cu:709-760 — flash-attn: dim3(B, nh) × Br;
    # sram (2*Bc*d + Br*d + Bc*Br) floats; l zero, m -10000 (host
    # memsets); softmax_scale = 1/sqrt(d) = 0.125
    "attention_forward::attention_forward_kernel2": {
        "dims": {"N": "T", "d": "HS", "Tc": "ceil_div(T, 32)",
                 "Tr": "ceil_div(T, 32)", "Bc": 32, "Br": 32},
        "launch": {"grid": ["B", "NH", 1], "block": [32, 1, 1],
                   "shmem": "(2*32*HS + 32*HS + 32*32)*4"},
        "args": {"9": {"value": 0.125}},
        "input": {"per_buffer": {"10": {"pattern": "zero"},
                                 "11": {"pattern": "constant",
                                        "value": -10000.0}}}},

    # softmax_forward.cu:568-572 — one THREAD per row; N is rows
    **{f"softmax_forward::{k}": {
        "dims": {"N": "B*T"},
        "launch": {"grid": "ceil_div(B*T, 256)", "block": [256, 1, 1]}}
       for k in ("softmax_forward_kernel1", "softmax_forward_online_kernel1")},

    # matmul_forward.cu:175-186 — dim3(ceil(BT/16), ceil(OC/16)) × (16,16)
    "matmul_forward::matmul_forward_kernel1": {
        "dims": {"BT": "B*T", "OC": "4*C"},
        "launch": {"grid": ["ceil_div(B*T, 16)", "ceil_div(4*C, 16)", 1],
                   "block": [16, 16, 1]}},
    # :304-315 — 128×128 macro-tiles, dim3(16,16); oversized default
    # buffers absorb the row overshoot (BT=64 < 128, kernel is unguarded)
    "matmul_forward::matmul_forward_kernel4": {
        "dims": {"OC": "4*C"},
        "launch": {"grid": ["ceil_div(B*T, 128)", "ceil_div(4*C, 128)", 1],
                   "block": [16, 16, 1]}},
}


def dev_cuda_project():
    root = os.path.join(HERE, "dev_cuda")
    files = read_tree(root)
    targets = [{"id": os.path.splitext(rel)[0], "main": rel,
                "include_dirs": ["."]}
               for rel in sorted(files) if rel.endswith(".cu")]
    return {
        "schema": "lineinfo-split/project@2",
        "name": "llmc-dev-cuda",
        "files": files,
        "targets": targets,
        "dims": dict(DIMS),
        "defaults": DEFAULTS,
        "entries": dict(_ED),
        "notes": ("llm.c dev/cuda microbenchmarks (MIT): 22 independent "
                  "TUs sharing common.h; kernel spellings collide across "
                  "targets by design."),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--post", metavar="URL",
                    help="POST the projects to a serve instance's "
                         "/api/project_save instead of writing files")
    args = ap.parse_args()
    projects = [("llmc-train", train_project()),
                ("llmc-dev-cuda", dev_cuda_project())]
    if not args.post:
        for pid, proj in projects:
            out = os.path.join(HERE, f"{pid}.project.json")
            with open(out, "w") as f:
                json.dump(proj, f, indent=1)
            print(f"wrote {out} ({os.path.getsize(out)} bytes, "
                  f"{len(proj['files'])} files, "
                  f"{len(proj['targets'])} targets)")
        return 0
    import urllib.request
    for pid, proj in projects:
        body = json.dumps({"id": pid, "project": proj}).encode()
        req = urllib.request.Request(
            args.post.rstrip("/") + "/api/project_save", data=body,
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            print(pid, "->", json.loads(r.read().decode()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
