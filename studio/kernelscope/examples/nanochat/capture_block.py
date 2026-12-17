#!/usr/bin/env python3
"""Capture real nanochat block activations for the nanochat-block project.

Uses nanochat's own modules (karpathy/nanochat, MIT) on CPU with seeded weights and a real
tokenized prompt: one block's pre-attention path as gpt.py runs it (rms_norm, c_q, rotary) plus
the MLP up-projection, each dumped as kbox-flat .h5 for project@2 bindings.

  python capture_block.py --out data [--T 64]

Weights are seeded-random; architecture, math and tokens are real. CPU-only, deterministic.
Needs a clone of karpathy/nanochat, by default at torchgraph/outputs/repos/nanochat, or pass --nanochat.
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.normpath(os.path.join(
    HERE, "..", "..", "..", "..", "torchgraph", "outputs", "repos", "nanochat"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "data"))
    ap.add_argument("--T", type=int, default=64)
    ap.add_argument("--nanochat", default=_REPO)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    sys.path.insert(0, args.nanochat)

    import h5py
    import numpy as np
    import torch
    import torch.nn.functional as F
    from nanochat.gpt import CausalSelfAttention, GPTConfig, MLP, \
        apply_rotary_emb

    torch.manual_seed(0)
    B, T, C, H = 1, args.T, 256, 4
    D = C // H                       # 64; D/2 = 32 rotary pairs
    cfg = GPTConfig(sequence_len=T, vocab_size=50257, n_layer=1,
                    n_head=H, n_kv_head=H, n_embd=C)

    # real text -> real token ids (tiktoken gpt2)
    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    text = ("The scale of modern GPU kernels demands tools that can see "
            "every value as it flows through the machine, one warp at a "
            "time, without ever guessing. ") * 4
    ids = torch.tensor(enc.encode(text)[:T], dtype=torch.int32)[None, :]

    wte = torch.nn.Embedding(cfg.vocab_size, C)
    attn = CausalSelfAttention(cfg, layer_idx=0)
    mlp = MLP(cfg)

    with torch.no_grad():
        resid = wte(ids)                              # (B,T,C) residual stream
        normed = F.rms_norm(resid, (C,))              # nanochat norm()
        q = attn.c_q(normed).view(B, T, H, D)         # (B,T,H,D) pre-rotary
        # rotary tables exactly as GPT._precompute_rotary_embeddings
        base = 100000
        ch = torch.arange(0, D, 2, dtype=torch.float32)
        inv_freq = 1.0 / (base ** (ch / D))
        t = torch.arange(T, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)              # (T, D/2)
        cos, sin = freqs.cos(), freqs.sin()
        q_rot = apply_rotary_emb(q, cos[None, :, None, :], sin[None, :, None, :])
        fch = mlp.c_fc(normed)                        # (B,T,4C) pre-relu²
        act = F.relu(fch).square()

    def write(fname, bufs, attrs):
        path = os.path.join(args.out, fname)
        with h5py.File(path, "w") as f:
            for i, a in enumerate(bufs):
                f.create_dataset(
                    f"input_{i}",
                    data=np.asarray(a, dtype=np.int32 if a.dtype == torch.int32
                                    else np.float32).reshape(-1))
            f.attrs.update({"model": "nanochat (seeded weights, real "
                                     "architecture + tokens)",
                            "B": B, "T": T, "C": C, "H": H, "D": D, **attrs})
        print(f"wrote {path}  " +
              " ".join(f"input_{i}={tuple(b.shape)}" for i, b in enumerate(bufs)))

    write("nc_tokens.h5", [ids], {"note": "real tiktoken-gpt2 prompt ids"})
    write("nc_rmsnorm.h5", [resid], {
        "note": "residual stream into norm() — weightless F.rms_norm",
        "launch": "rmsnorm_forward grid=B*T block=256"})
    write("nc_rotary.h5", [q, cos, sin], {
        "note": "q pre-rotary (B,T,H,D) + cos/sin (T,D/2), base=100000, "
                "nanochat half-split convention",
        "launch": "rotary_forward grid=ceil_div(B*T*H*D/2,256)"})
    write("nc_relu2.h5", [fch], {
        "note": "MLP up-projection out (B,T,4C) — feeds relu(x)^2",
        "launch": "relu2_forward grid=ceil_div(B*T*4*C,256)"})
    # reference outputs for eyeball checks in the H5 explorer
    write("nc_reference.h5", [F.rms_norm(resid, (C,)), q_rot, act], {
        "note": "torch ground truth: input_0=rms_norm(resid), "
                "input_1=rotary(q), input_2=relu(fch)^2"})


if __name__ == "__main__":
    main()
