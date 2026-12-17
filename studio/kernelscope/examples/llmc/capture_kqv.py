#!/usr/bin/env python3
"""Capture real GPT-2 124M KQV activations for the llm.c project.

For layers 2 and 10 (and a seeded random-normal baseline through the same modules), records the
attention input (B,T,C) and fused QKV output (B,T,3C), the tensor llm.c's `permute_kernel`
consumes, as kbox-flat .h5 with B,T,C,NH as attrs. CPU-only, deterministic, seconds.

  python capture_kqv.py --out <dir> [--B 1 --T 64]

Defaults keep every dataset under the ~2 MiB inline MCP ceiling (qkv 590 KiB), so tensors bind
straight into /api/project_run inputs.
"""
import argparse
import os

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "data"))
    ap.add_argument("--B", type=int, default=1)
    ap.add_argument("--T", type=int, default=64)
    ap.add_argument("--layers", default="2,10")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    import h5py
    from transformers import GPT2LMHeadModel, GPT2Tokenizer

    torch.manual_seed(0)
    model = GPT2LMHeadModel.from_pretrained("gpt2")
    model.eval()
    tok = GPT2Tokenizer.from_pretrained("gpt2")
    cfg = model.config
    B, T, C, NH = args.B, args.T, cfg.n_embd, cfg.n_head
    layers = [int(x) for x in args.layers.split(",")]

    text = ("The scale of modern GPU kernels demands tools that can see "
            "every value as it flows through the machine, one warp at a "
            "time, without ever guessing. ") * 8
    ids = tok(text, return_tensors="pt")["input_ids"][:, :T]
    ids = ids.repeat(B, 1)

    caps = {}

    def hook(layer):
        def fn(_mod, inp, out):
            caps[layer] = (inp[0].detach(), out[0].detach()
                           if isinstance(out, tuple) else out.detach())
        return fn

    fch = {}

    def fc_hook(layer):
        def fn(_mod, _inp, out):
            fch[layer] = out.detach()
        return fn

    handles = [model.transformer.h[i].attn.c_attn.register_forward_hook(
        hook(i)) for i in layers]
    # the MLP up-projection output (B,T,4C) is exactly gelu_forward's input
    handles += [model.transformer.h[i].mlp.c_fc.register_forward_hook(
        fc_hook(i)) for i in layers]
    with torch.no_grad():
        model(ids)
    real = {i: caps[i] for i in layers}
    real_fch = {i: fch[i] for i in layers}
    caps.clear()
    # random baseline through the same modules: a seeded residual stream through layer 2
    rnd_in = torch.randn(B, T, C, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        rnd_out = model.transformer.h[layers[0]].attn.c_attn(rnd_in)
    for h in handles:
        h.remove()

    def write(name, resid, qkv, note):
        path = os.path.join(args.out, name)
        with h5py.File(path, "w") as f:
            f.create_dataset("input_0", data=np.ascontiguousarray(
                qkv.float().numpy().reshape(-1)))       # fused QKV (B*T*3C)
            f.create_dataset("input_1", data=np.ascontiguousarray(
                resid.float().numpy().reshape(-1)))     # residual (B*T*C)
            f.attrs.update({"B": B, "T": T, "C": C, "NH": NH,
                            "model": "gpt2-124M", "note": note,
                            "qkv_shape": f"({B},{T},{3 * C})",
                            "launch": f"permute_kernel grid="
                                      f"ceil_div({B * NH * T * (C // NH)},256) "
                                      f"block=256"})
        print(f"wrote {path}  qkv={tuple(qkv.shape)} "
              f"resid={tuple(resid.shape)}")

    def write_fch(name, t, note):
        path = os.path.join(args.out, name)
        with h5py.File(path, "w") as f:
            f.create_dataset("input_0", data=np.ascontiguousarray(
                t.float().numpy().reshape(-1)))          # fch (B*T*4C)
            f.attrs.update({"B": B, "T": T, "C": C, "model": "gpt2-124M",
                            "note": note,
                            "fch_shape": f"({B},{T},{4 * C})",
                            "launch": f"gelu_forward N={B * T * 4 * C}"})
        print(f"wrote {path}  fch={tuple(t.shape)}")

    # the real token ids (int32, B*T), encoder_forward's input
    tok_path = os.path.join(args.out, "gpt2_tokens.h5")
    with h5py.File(tok_path, "w") as f:
        f.create_dataset("input_0", data=np.ascontiguousarray(
            ids.numpy().reshape(-1).astype(np.int32)))
        f.attrs.update({"B": B, "T": T, "model": "gpt2-124M",
                        "note": "token ids of the captured prompt",
                        "launch": f"encoder_forward N={B * T}"})
    print(f"wrote {tok_path}  ids={tuple(ids.shape)}")

    for i in layers:
        write(f"gpt2_kqv_L{i}.h5", real[i][0], real[i][1],
              f"real activations, transformer.h[{i}].attn.c_attn")
        write_fch(f"gpt2_fch_L{i}.h5", real_fch[i],
                  f"real pre-GELU activations, transformer.h[{i}].mlp.c_fc")
    write("gpt2_kqv_random.h5", rnd_in, rnd_out,
          "seeded random residual through layer %d's real c_attn" % layers[0])


if __name__ == "__main__":
    main()
