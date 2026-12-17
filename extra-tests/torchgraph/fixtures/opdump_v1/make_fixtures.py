"""Producer of the torchgraph-opdump v1 fixtures (OPDUMP P0).

Run from anywhere, with the torchgraph package importable:

    python torchgraph/tests/fixtures/opdump_v1/make_fixtures.py [--out DIR] [stem ...]

It writes, next to this file and with TORCH_GRAPH_DUMP_PORTABLE=1 (plain
gzip, readable everywhere):

    mlp_fwbw.h5        MLPFwBw, forward+backward, line+module groups
    fp8_fp16safe.h5    FP8Mix, forward, line groups, TORCH_GRAPH_DUMP_FP16_SAFE=1
    lossy_aggressive.h5  Lossy, forward, line groups, FP16_SAFE=aggressive
    lossy_f32round.h5  Lossy, forward, line groups, FP16_SAFE=f32round
    opt_adamw.h5       one AdamW step (the optimizer section), line groups
    literals_fw.h5     Literals, forward, line groups: inf/nan/-0.0 and
                       dtype/device/memory_format/slice arguments
    dsv4_spellings.h5  the stored_as spellings an external writer uses
                       (float32_from_bfloat16 and raw_uint8_from_<1-byte
                       dtype>), under /tensors so every decoder reads them,
                       plus every one of the 256 byte codes of each fp8
                       format and of int8 (the fp8 lookup tables' domain)

The committed dumps were written by the v1 writer (P0, before OPDUMP P2) and
are the input of tests/test_opdump_golden.py; do not regenerate them with
the v2 writer. tests/test_opdump_records.py runs the same builders with
today's writer into a temp dir and checks the v2 records equal what
tg_opdump.v1 reads from these files. After regenerating them, re-record the goldens
(OPDUMP_GOLDEN_RECORD=1, see that file) and review the diff.
"""
from __future__ import annotations

import linecache
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS_NAME = "opdump_v1/models.py"   # the file name the dumps record


def _load_models() -> types.ModuleType:
    with open(os.path.join(HERE, "models.py"), encoding="utf-8") as fh:
        src = fh.read()
    # Register the source under the fixed name, so stack traces (and the
    # group names built from them) carry the code line but no checkout path.
    lines = src.splitlines(keepends=True)
    linecache.cache[MODELS_NAME] = (len(src), None, lines, MODELS_NAME)
    mod = types.ModuleType("opdump_v1_models")
    mod.__file__ = MODELS_NAME
    sys.modules[mod.__name__] = mod
    exec(compile(src, MODELS_NAME, "exec"), mod.__dict__)
    return mod


def _dump(model, x, path, *, backward, fp16_safe="", group_by=("line", "module")):
    import torch
    from torch_graph.export import capture_aten_graphs
    from torch_graph.op_dump import dump_grouped_tensors

    os.environ["TORCH_GRAPH_DUMP_PORTABLE"] = "1"
    if fp16_safe:
        os.environ["TORCH_GRAPH_DUMP_FP16_SAFE"] = fp16_safe
    else:
        os.environ.pop("TORCH_GRAPH_DUMP_FP16_SAFE", None)
    torch._dynamo.reset()
    _, cap = capture_aten_graphs(
        model, x, run_backward=backward,
        loss_fn=(lambda o: o.sum()) if backward else None,
        record_real_tensors=True)
    if os.path.exists(path):
        os.remove(path)
    dump_grouped_tensors(cap, path, group_by=list(group_by),
                         which="both" if backward else "forward",
                         stats=True, replay_scripts=True)
    os.environ.pop("TORCH_GRAPH_DUMP_FP16_SAFE", None)


def _dsv4_spellings(path):
    """An external writer's storage rule, verbatim: bf16 ->
    float32 'float32_from_bfloat16'; any 1-byte dtype -> its raw bytes as
    'raw_uint8_from_<dtype>'; always a torch_dtype attr."""
    import h5py
    import torch

    g = torch.Generator().manual_seed(3)
    base = torch.randn(4, 8, generator=g)
    vals = {
        "c_bf16": base.to(torch.bfloat16),
        "c_e4m3fn": base.to(torch.float8_e4m3fn),
        "c_e8m0fnu": (base.abs() + 0.25).to(torch.float8_e8m0fnu),
        "c_int8": (base * 40).to(torch.int8),
        "c_uint8": (base.abs() * 40).to(torch.uint8),
        "c_bool": base > 0,
        "c_e5m2": base.to(torch.float8_e5m2),
    }
    codes = torch.arange(256, dtype=torch.uint8)
    for dt in (torch.float8_e4m3fn, torch.float8_e5m2,
               torch.float8_e8m0fnu, torch.int8):
        vals[f"all_{str(dt).split('.')[-1]}"] = codes.view(dt)
    if os.path.exists(path):
        os.remove(path)
    with h5py.File(path, "w") as hf:
        hf.create_group("_meta")
        grp = hf.create_group("tensors")
        for name, val in vals.items():
            t = val.detach().cpu()
            stored_as = ""
            if t.dtype == torch.bfloat16:
                t, stored_as = t.to(torch.float32), "float32_from_bfloat16"
            elif t.element_size() == 1:
                t, stored_as = t.view(torch.uint8), \
                    f"raw_uint8_from_{str(val.dtype).split('.')[-1]}"
            ds = grp.create_dataset(name, data=t.numpy())
            ds.attrs["torch_dtype"] = str(val.dtype)
            if stored_as:
                ds.attrs["stored_as"] = stored_as


def _optimizer(m, path):
    """One captured AdamW step (the kbox generator's optimizer section)."""
    import torch
    from torch_graph.export import capture_optimizer_aten
    from torch_graph.op_dump import dump_grouped_tensors

    os.environ["TORCH_GRAPH_DUMP_PORTABLE"] = "1"
    os.environ.pop("TORCH_GRAPH_DUMP_FP16_SAFE", None)
    torch._dynamo.reset()
    torch.manual_seed(4)
    model = m.OptTiny()
    x = torch.randn(2, 4)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, foreach=False)
    model(x).sum().backward()        # a first step gives the state
    opt.step()
    opt.zero_grad(set_to_none=True)
    model(x).sum().backward()
    cap = capture_optimizer_aten(
        opt, record_real_tensors=True,
        param_name_map={id(p): n for n, p in model.named_parameters()})
    if os.path.exists(path):
        os.remove(path)
    dump_grouped_tensors(cap, path, group_by=["line"], which="forward",
                         stats=True, replay_scripts=True)


def builders() -> dict:
    """{stem: build(path)} for every fixture. The same builders, run with
    today's writer, give the v2 dumps OPDUMP's equivalence test compares
    against these v1 files."""
    import torch

    m = _load_models()
    return {
        "mlp_fwbw": lambda p: (torch.manual_seed(0), _dump(
            m.MLPFwBw(), torch.randn(4, 16), p, backward=True)),
        "fp8_fp16safe": lambda p: (torch.manual_seed(1), _dump(
            m.FP8Mix(), torch.randn(4, 16), p, backward=False,
            fp16_safe="1", group_by=("line",))),
        "lossy_aggressive": lambda p: (torch.manual_seed(2), _dump(
            m.Lossy(), torch.randn(2, 8), p, backward=False,
            fp16_safe="aggressive", group_by=("line",))),
        "lossy_f32round": lambda p: (torch.manual_seed(2), _dump(
            m.Lossy(), torch.randn(2, 8), p, backward=False,
            fp16_safe="f32round", group_by=("line",))),
        "opt_adamw": lambda p: _optimizer(m, p),
        "literals_fw": lambda p: (torch.manual_seed(5), _dump(
            m.Literals(), torch.randn(2, 8), p, backward=False,
            group_by=("line",))),
        "dsv4_spellings": _dsv4_spellings,
    }


def main(argv: list[str]) -> int:
    """Build the named fixtures (stems), or all of them. ``--out DIR``
    writes them to DIR instead of next to this file (tests/conftest.py
    builds the v2 dumps that way, in a fresh interpreter)."""
    out_dir = HERE
    if argv[:1] == ["--out"]:
        if len(argv) < 2:
            print("--out needs a directory")
            return 2
        out_dir, argv = argv[1], argv[2:]
    builders_ = builders()
    unknown = set(argv) - set(builders_)
    if unknown:
        print(f"unknown fixture(s) {sorted(unknown)}; known: {sorted(builders_)}")
        return 2
    for stem in argv or builders_:
        path = os.path.join(out_dir, f"{stem}.h5")
        builders_[stem](path)
        print(f"{stem}.h5: {os.path.getsize(path)} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
