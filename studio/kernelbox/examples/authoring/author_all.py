#!/usr/bin/env python3
"""Author every example kernel dataset in kernels/ into self-describing .h5, CPU only.

    PYTHONPATH=studio/kernelbox/python:studio/kerneltools/python studio/kernelbox/.venv/bin/python \
        studio/kernelbox/examples/authoring/author_all.py

Datasets land in data/ beside this script (plus a softmax_suite/ from kbox.author_suite); each
loads with ``kernelbox.h5.load_test`` and carries its source, launch and tolerances in HDF5
attrs. Tests call ``main(out_dir)``."""
from __future__ import annotations

import os

import torch
import torch.nn.functional as F

import kernelbox as kbox

HERE = os.path.dirname(os.path.abspath(__file__))
KERNEL_DIR = os.path.join(HERE, "kernels")


def _read(name: str) -> str:
    with open(os.path.join(KERNEL_DIR, name), "r", encoding="utf-8") as f:
        return f.read()


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def author_saxpy(out_dir: str) -> dict:
    n = 4096
    return kbox.author_case(
        os.path.join(out_dir, "saxpy.h5"),
        kernel_source=_read("saxpy.cu"), func_name="saxpy",
        inputs=[kbox.input_spec("f32", [n], name="x"),
                kbox.input_spec("f32", [n], name="y")],
        reference=lambda t: 2.0 * t.x + t.y,
        grid=[_cdiv(n, 256), 1, 1], block=[256, 1, 1], seed=11,
        notes="out = 2*x + y; the scale is the kernel's in-file "
              "A_SCALE default (2.0f), no runtime define needed")


def author_gelu(out_dir: str) -> dict:
    n = 4096
    return kbox.author_case(
        os.path.join(out_dir, "gelu.h5"),
        kernel_source=_read("gelu.cu"), func_name="gelu",
        inputs=[kbox.input_spec("f32", [n], name="x")],
        reference=lambda t: F.gelu(t.x, approximate="tanh"),
        grid=[_cdiv(n, 256), 1, 1], block=[256, 1, 1], seed=12,
        notes="elementwise tanh-approx GELU")


def author_softmax(out_dir: str) -> dict:
    rows, cols, block = 64, 256, 128
    return kbox.author_case(
        os.path.join(out_dir, "softmax_rows.h5"),
        kernel_source=_read("softmax_rows.cu"), func_name="softmax_rows",
        inputs=[kbox.input_spec("f32", ["ROWS", "COLS"], name="x")],
        dims={"ROWS": rows, "COLS": cols},
        reference=lambda t: torch.softmax(t.x, dim=1),
        defines={"COLS": cols, "BLOCK": block},
        grid=[rows, 1, 1], block=[block, 1, 1], seed=13,
        notes="one block per row; BLOCK define must equal blockDim.x")


def author_layernorm(out_dir: str) -> dict:
    rows, cols, block = 64, 256, 128
    return kbox.author_case(
        os.path.join(out_dir, "layernorm_rows.h5"),
        kernel_source=_read("layernorm_rows.cu"), func_name="layernorm_rows",
        inputs=[kbox.input_spec("f32", ["ROWS", "COLS"], name="x"),
                kbox.input_spec("f32", ["COLS"], name="gamma",
                                distribution="uniform", low=0.5, high=1.5),
                kbox.input_spec("f32", ["COLS"], name="beta")],
        dims={"ROWS": rows, "COLS": cols},
        reference=lambda t: F.layer_norm(t.x, (cols,), t.gamma, t.beta,
                                         eps=1e-5),
        defines={"COLS": cols, "BLOCK": block},
        grid=[rows, 1, 1], block=[block, 1, 1], seed=14,
        notes="row layernorm with affine gamma/beta; EPS is the kernel's "
              "in-file default 1e-5f (torch's default)")


def author_matmul(out_dir: str) -> dict:
    m, n, k, tile = 64, 96, 128, 16
    return kbox.author_case(
        os.path.join(out_dir, "matmul_tiled.h5"),
        kernel_source=_read("matmul_tiled.cu"), func_name="matmul_tiled",
        inputs=[kbox.input_spec("f32", ["M", "K"], name="a"),
                kbox.input_spec("f32", ["K", "N"], name="b")],
        dims={"M": m, "N": n, "K": k},
        reference=lambda t: t.a @ t.b,
        defines={"M": m, "N": n, "K": k, "TILE": tile},
        grid=[_cdiv(n, tile), _cdiv(m, tile), 1], block=[tile, tile, 1],
        seed=15,
        notes="tiled shared-memory SGEMM; default binding works because "
              "n = element count of C = M*N")


def author_cumsum(out_dir: str) -> dict:
    rows, cols = 32, 256
    return kbox.author_case(
        os.path.join(out_dir, "cumsum_rows.h5"),
        kernel_source=_read("cumsum_rows.cu"), func_name="cumsum_rows",
        inputs=[kbox.input_spec("f32", ["ROWS", "COLS"], name="x")],
        dims={"ROWS": rows, "COLS": cols},
        reference=lambda t: torch.cumsum(t.x, dim=1),
        defines={"COLS": cols},
        grid=[rows, 1, 1], block=[cols, 1, 1], seed=16,
        notes="Hillis-Steele row scan; blockDim.x MUST equal COLS "
              "(one thread per row element)")


def author_softmax_suite(out_dir: str) -> dict:
    block = 128
    return kbox.author_suite(
        os.path.join(out_dir, "softmax_suite"),
        kernel_source=_read("softmax_rows.cu"), func_name="softmax_rows",
        inputs=[kbox.input_spec("f32", ["ROWS", "COLS"], name="x")],
        cases=[kbox.case("r32_c128", {"ROWS": 32, "COLS": 128}, seed=101),
               kbox.case("r64_c256", {"ROWS": 64, "COLS": 256}, seed=102),
               kbox.case("r16_c512", {"ROWS": 16, "COLS": 512}, seed=103)],
        reference=lambda t: torch.softmax(t.x, dim=1),
        defines=lambda c: {"COLS": c["dims"]["COLS"], "BLOCK": block},
        grid=lambda c: [c["dims"]["ROWS"], 1, 1],
        block=[block, 1, 1],
        notes="same kernel, three row geometries; COLS define varies per case")


CASE_AUTHORS = (author_saxpy, author_gelu, author_softmax, author_layernorm,
                author_matmul, author_cumsum)


def _fmt_tensors(descs: list[dict]) -> str:
    return ", ".join(
        f"{d['key']}:{d['dtype'].replace('torch.', '')}{d['shape']}"
        for d in descs)


def _print_case(summ: dict, root: str) -> None:
    rel = os.path.relpath(summ["path"], root)
    print(f"  {rel}")
    print(f"    inputs:   {_fmt_tensors(summ['inputs'])}")
    print(f"    expected: {_fmt_tensors(summ['expected'])}")


def main(out_dir: str | None = None) -> dict:
    """Author every dataset into out_dir (default data/ beside this file) -> ``{"cases": [...],
    "suites": [...]}``, the composer's summaries."""
    out_dir = os.path.abspath(out_dir or os.path.join(HERE, "data"))
    os.makedirs(out_dir, exist_ok=True)

    cases = []
    print(f"authoring kernel datasets -> {out_dir}")
    for author in CASE_AUTHORS:
        summ = author(out_dir)
        cases.append(summ)
        _print_case(summ, out_dir)

    suite = author_softmax_suite(out_dir)
    print(f"  softmax_suite/ ({len(suite['cases'])} cases)")
    for cs in suite["cases"]:
        _print_case(cs, out_dir)

    total = len(cases) + len(suite["cases"])
    print(f"done: {len(cases)} single cases + 1 suite "
          f"({len(suite['cases'])} cases) = {total} datasets")
    return {"cases": cases, "suites": [suite]}


if __name__ == "__main__":
    main()
