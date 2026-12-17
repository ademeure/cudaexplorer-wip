#!/usr/bin/env python3
"""convert.py: KernelBench-Hard (KBH) and KernelBench-Mega (KBM) numbers on this suite's measured
roofs (sm120/sol.json).

convert.py [kbh|kbm|all] [--sol F] [--problem P] [--fractions P=LOG] [--our-peak GBPS] [--json OUT]
convert.py timing OURS.json KBH.json [--sol F]

KBH grades shape i as f_i = work_i / t_i / peak_KBH with its own formulas and assumed peaks. Our
share of the speed of light is s_i = SOL_i / t_i = f_i * c_i with c_i = SOL_i * peak_KBH / work_i,
which needs no KBH time; geomean(s) = G * geomean(c). Per-shape fractions from a KBH log give
per-shape rows and the implied KBH time.

Our SOL fixes what KBH's grading gets wrong: measured roofs, not the Workstation board's assumed
peaks; MoE FLOPs per routed row (KBH drops the top-K factor, capping fractions near 0.145); each
shape on max(flop time, bytes time). KBH zeroes 128 MiB before each call, leaving an L2 of dirty
lines that our full-dirty prep does not reproduce, so no per-cell flush factor is applied:
``bench.py run --timing kbh`` times our kernels the KBH way and ``convert.py timing`` sets both
side by side. Rows flag launch-bound shapes and the edition (a Workstation board moves bytes up to
1792 / our DRAM peak faster). KBM is compared in us per token against our SOL cold and warm, never
through its box-dependent speedups.

Upstream: github.com/Infatoshi/kernelbench.com at UPSTREAM["commit"]; benchmarks/hard and
benchmarks/mega are MIT, (c) 2026 Elliot Arledge (NOTICE beside this file). Formulas, shapes and
cell numbers are pinned from those files; no upstream code is copied."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import re
import sys

from kerneltools.climb import roofs

HERE = os.path.dirname(os.path.abspath(__file__))
UPSTREAM = {"repo": "https://github.com/Infatoshi/kernelbench.com",
            "commit": "a575863d095c90ac8850866c2a4ae82c7ec80118",
            # pinned_digest() when last checked against a clone at "commit" (``convert.py
            # verify-upstream CLONE``); tests/test_bench_convert.py pins it.
            "verified_digest": "366cfc8119d82021e031df95e005d37084d139cb93fe77ea9cfe6bf3231095f9",
            "license": "MIT, (c) 2026 Elliot Arledge (benchmarks/hard/LICENSE, "
                       "benchmarks/mega/LICENSE)"}
# benchmarks/hard/src/hardware/rtx_pro_6000.py: peak_tflops_dense and peak_bandwidth_gb_s.
KBH_PEAK_TFLOPS = {"fp8": 1000.0, "bf16": 500.0, "fp32": 125.0}
KBH_BW_GBPS = 1800.0
# 28 Gbps GDDR7 x 512 bits.
WORKSTATION_GBPS = 1792.0

# Per KBH problem (benchmarks/hard/problems-rtxpro6000/<name>/): regime, peak key and
# formulas verbatim from problem.yaml, its shapes, our bytes/outputs/FLOPs/peak in its
# variables, our ``port`` (sm120 task, dim map, ``fixed`` keys, ``pending`` shapes) and its
# best correct cell (leaderboard.json).
KBH = {
    "01_fp8_gemm": {
        "regime": "compute", "peak": "fp8",
        "flops": "2 * M * N * K", "bytes": "M*K + K*N + M*N*2",
        "shapes": [{"M": 4096, "N": 4096, "K": 4096}, {"M": 4096, "N": 4096, "K": 4127},
                   {"M": 32, "N": 8192, "K": 8192}, {"M": 4096, "N": 14336, "K": 4096}],
        "ours": {"bytes": "M*K + K*N + 2*M*N + 4*N", "outputs": "2*M*N",
                 "flops": "2*M*N*K", "peak": "fp8_tc"},
        "port": {"task": "kbh01_fp8_gemm", "dims": {"M": "M", "N": "N", "K": "K"}},
        "best": {"fraction": 0.409, "by": "or-fable/deepseek/deepseek-v4-flash-0731"}},
    "02_kda_cutlass": {
        "regime": "compute", "peak": "bf16",
        "flops": "4 * B * T * H * (K*V + CHUNK_SIZE*K + CHUNK_SIZE*V)",
        "bytes": "B*T*H*K*2 + B*T*H*K*2 + B*T*H*V*2 + B*T*H*K*4 + B*T*H*2 + B*T*H*V*2",
        "shapes": [{"B": 2, "T": 1024, "H": 8, "K": 128, "V": 128, "CHUNK_SIZE": 64},
                   {"B": 2, "T": 2048, "H": 8, "K": 128, "V": 128, "CHUNK_SIZE": 64},
                   {"B": 1, "T": 4096, "H": 8, "K": 128, "V": 128, "CHUNK_SIZE": 64},
                   {"B": 1, "T": 2048, "H": 4, "K": 128, "V": 128, "CHUNK_SIZE": 64}],
        "ours": {"bytes": "B*T*H*K*2*2 + B*T*H*V*2 + B*T*H*K*4 + B*T*H*2 + B*T*H*V*2",
                 "outputs": "B*T*H*V*2",
                 "flops": "4*B*T*H*(K*V + CHUNK_SIZE*K + CHUNK_SIZE*V)", "peak": "bf16_tc"},
        "port": {"task": "kbh02_kda_cutlass", "dims": {"B": "B", "T": "T", "H": "H"},
                 "fixed": {"K": 128, "V": 128, "CHUNK_SIZE": 64}},
        "best": {"fraction": 0.0513, "by": "deepseek-claude/deepseek-v4-pro"}},
    "03_paged_attention": {
        "regime": "memory", "peak": "bf16",
        "flops": "4 * batch * num_heads * seq_len * head_dim",
        "bytes": "2 * batch * seq_len * num_kv_heads * head_dim * 2 + "
                 "batch * num_heads * head_dim * 2 * 2",
        "shapes": [{"batch": 8, "num_heads": 32, "num_kv_heads": 8, "head_dim": 128,
                    "seq_len": 1024, "page_size": 16},
                   {"batch": 32, "num_heads": 32, "num_kv_heads": 8, "head_dim": 128,
                    "seq_len": 2048, "page_size": 16},
                   {"batch": 4, "num_heads": 64, "num_kv_heads": 8, "head_dim": 128,
                    "seq_len": 4096, "page_size": 16},
                   {"batch": 16, "num_heads": 32, "num_kv_heads": 8, "head_dim": 128,
                    "seq_len": 1535, "page_size": 16},
                   {"batch": 8, "num_heads": 16, "num_kv_heads": 4, "head_dim": 64,
                    "seq_len": 2000, "page_size": 16}],
        "ours": {"bytes": "2*batch*seq_len*num_kv_heads*head_dim*2 + "
                          "batch*num_heads*head_dim*2*2 + "
                          "batch*cdiv(seq_len, page_size)*4 + batch*4",
                 "outputs": "batch*num_heads*head_dim*2",
                 "flops": "4*batch*num_heads*seq_len*head_dim", "peak": "bf16_tc"},
        "port": {"task": "kbh03_paged_attention", "dims": {"batch": "B", "num_heads": "H", "num_kv_heads": "Hkv", "head_dim": "D", "seq_len": "L", "page_size": "P"}},
        "best": {"fraction": 0.6926, "by": "or-fable/qwen/qwen3.8-max [xhigh]"}},
    "05_topk_bitonic": {
        "regime": "memory", "peak": "fp32",
        "flops": "batch * n * 4", "bytes": "batch * n * 4 + batch * k * (4 + 8)",
        "shapes": [{"batch": 1, "n": 131072, "k": 64}, {"batch": 64, "n": 8192, "k": 8},
                   {"batch": 32, "n": 16384, "k": 32}, {"batch": 16, "n": 12000, "k": 16},
                   {"batch": 128, "n": 4096, "k": 1}],
        "ours": {"bytes": "batch*n*4 + batch*k*12", "outputs": "batch*k*12",
                 "flops": "0", "peak": None},
        "port": {"task": "kbh05_topk_bitonic", "dims": {"batch": "B", "n": "N", "k": "K"}},
        "best": {"fraction": 0.0946, "by": "or-opus/anthropic/claude-opus-5 [max]"}},
    "06_sonic_moe_swiglu": {
        "regime": "compute", "peak": "bf16",
        "flops": "2 * T_total * H * (2 * I)",
        "bytes": "T_total*K*H*2 + E*H*(2*I)*2 + T_total*K*I*2",
        "shapes": [{"T_total": 32768, "H": 4096, "I": 1536, "E": 128, "K": 8},
                   {"T_total": 4096, "H": 2048, "I": 1024, "E": 64, "K": 4},
                   {"T_total": 16384, "H": 2048, "I": 4096, "E": 64, "K": 8}],
        "ours": {"bytes": "T_total*K*H*2 + E*H*2*I*2 + T_total*K*I*2 + (E+1)*4",
                 "outputs": "T_total*K*I*2",
                 "flops": "2*T_total*K*H*2*I", "peak": "bf16_tc"},
        "port": {"task": "kbh06_sonic_moe_swiglu", "dims": {"T_total": "T", "H": "H", "I": "I", "E": "E", "K": "K"}},
        "best": {"fraction": 0.1081, "by": "deepseek-claude/deepseek-flash"}},
    "07_w4a16_gemm": {
        "regime": "memory", "peak": "bf16",
        "flops": "2 * M * N * K",
        "bytes": "M*K*2 + (K/2)*N + (K/128)*N*2 + (K/128)*N*2 + M*N*2",
        "shapes": [{"M": 1, "N": 12288, "K": 4096}, {"M": 32, "N": 12288, "K": 4096},
                   {"M": 256, "N": 12288, "K": 4096}, {"M": 1, "N": 4096, "K": 4096},
                   {"M": 16, "N": 14336, "K": 4096}],
        "ours": {"bytes": "M*K*2 + K*N//2 + 2*(K//128)*N*2 + M*N*2", "outputs": "M*N*2",
                 "flops": "2*M*N*K", "peak": "bf16_tc"},
        "port": {"task": "kbh07_w4a16_gemm", "dims": {"M": "M", "N": "N", "K": "K"}},
        "best": {"fraction": 0.3733, "by": "kinetic-claude/kinetic-0715"}},
}

# KBM 02_kimi_linear_decode's Config (reference.py).
KBM_CONFIG = {"d": 2304, "H": 32, "Dk": 128, "conv": 4, "mH": 32, "lora": 512,
              "nope": 128, "rope": 64, "vh": 128, "E": 64, "act": 8, "sh": 1,
              "m": 1024, "g": 128}
KBM_CTX = (2048, 8192, 16384)
# Published RTX PRO 6000 cells, us per token: tok_s at ctx 2048, per-ctx times from the DEVLOG.
KBM_CELLS = [
    {"cell": "claude-opus-5-5", "score": 35.460, "us": {2048: 1e6 / 6306},
     "source": "results.csv tok_s 6306"},
    {"cell": "claude-sonnet-5-5", "score": 32.131, "us": {2048: 1e6 / 5607},
     "source": "results.csv tok_s 5607"},
    {"cell": "openai/gpt-6-astra-pro", "score": 24.804, "us": {2048: 1e6 / 3093},
     "source": "results.csv tok_s 3093"},
    {"cell": "claude-fable-5-1", "score": 15.840,
     "us": {2048: 344.0, 8192: 388.0, 16384: 431.0},
     "source": "benchmarks/mega/DEVLOG.md 2026-09-02 (0.344/0.388/0.431 ms/tok)"},
]

_FUNCS = {"cdiv": lambda a, b: -(-a // b), "min": min, "max": max}
_OPS = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b,
        ast.Mult: lambda a, b: a * b, ast.Div: lambda a, b: a / b,
        ast.FloorDiv: lambda a, b: a // b}


def ev(expr: str, p: dict) -> float:
    """An arithmetic formula over the shape's params: numbers, names, + - * / //, parentheses
    and cdiv/min/max; ``/`` is true division."""
    def go(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) \
                and not isinstance(n.value, bool):
            return n.value
        if isinstance(n, ast.Name) and n.id in p:
            return p[n.id]
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](go(n.left), go(n.right))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) \
                and n.func.id in _FUNCS and not n.keywords:
            return _FUNCS[n.func.id](*[go(a) for a in n.args])
        raise ValueError(f"{expr!r}: {ast.dump(n)[:60]} is not allowed")
    return go(ast.parse(expr, mode="eval").body)


def our_dram_peak() -> float:
    """Our DRAM peak (GB/s): the GPU catalog's sm_120a dram_peak_gbps."""
    from kernelbox.climb import score
    return float(score.PEAKS["sm_120a"]["bw"]["gddr7"])


def _geomean(xs) -> float:
    xs = list(xs)
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def _label(shape: dict) -> str:
    return " ".join(f"{k}{v}" for k, v in shape.items())


def kbh_row(sol: dict, problem: str, shape: dict, fraction=None,
            our_peak_gbps: float | None = None) -> dict:
    """One KBH shape on our roofs: our SOL (legacy rule), KBH's ideal time for its own work at
    its own peak, c, and with a fraction f the implied KBH time and our share f * c."""
    p = KBH[problem]
    o = p["ours"]
    nbytes, outb, flops = ev(o["bytes"], shape), ev(o["outputs"], shape), ev(o["flops"], shape)
    curve = "read" if outb < roofs.READ_SHARE * nbytes else "copy"
    r = roofs.shape_sol(sol, total=nbytes, curve=curve, flops=flops, peak=o["peak"],
                        outputs=outb)
    kf, kb = ev(p["flops"], shape), ev(p["bytes"], shape)
    work = kf if p["regime"] == "compute" else kb
    ideal = work / (KBH_PEAK_TFLOPS[p["peak"]] * 1e6) if p["regime"] == "compute" \
        else work / (KBH_BW_GBPS * 1e3)
    c = r["sol_us"] / ideal
    bytes_bound = r["curve"] in ("read", "copy", "inplace")
    pk = our_peak_gbps or our_dram_peak()
    row = {"problem": problem, "shape": shape, "label": _label(shape),
           "bytes": nbytes, "flops": flops, "kbh_flops": kf, "kbh_bytes": kb,
           "kbh_work": work, "kbh_ideal_us": ideal, "sol_us": r["sol_us"],
           "limit": r["curve"], "launch_bound": r["launch_bound"], "c": c,
           "edition": min(1.0, pk / WORKSTATION_GBPS) if bytes_bound else 1.0,
           "fraction": fraction, "kbh_us": None, "ours_pct": None}
    if fraction is not None:
        row["kbh_us"] = ideal / fraction
        row["ours_pct"] = 100.0 * fraction * c
    return row


def vetted_result(d: str, task: str, sol_path: str | None = None) -> tuple:
    """``(result, None)``: the task's ``baseline.result.json`` when it passes bench.py's
    publishing rules (``result_problems``, ``baseline_problems``) against these files and
    ``sol_path``; else ``(None, why)``, why None when there is no result."""
    try:
        with open(os.path.join(d, "baseline.result.json")) as f:
            res = json.load(f)
    except (OSError, ValueError):
        return None, None
    b = _bench()
    try:
        t = b.Task(d)
        probs = b.result_problems(t, res, sol_path)
        if not probs:
            from rsi_core.private_tmp import private_tmp_dir
            work = private_tmp_dir("kbox-bench")
            os.makedirs(work, exist_ok=True)
            probs = b.baseline_problems(t, res, work)
    except Exception as e:          # noqa: BLE001 - a refusal, said, never a crash
        # An unknown state refuses: a task that does not load or a
        # baseline without nvcc shows no row.
        probs = [f"{type(e).__name__}: {e}"]
    if res.get("task") != task:
        probs.append(f"the result is task {res.get('task')!r}'s")
    if probs:
        return None, f"{task}: " + "; ".join(probs)
    return res, None


# Our port of KBM 02, and the dim holding upstream's context length.
KBM_PORT = {"task": "kbm02_kimi_linear_decode", "ctx": "ctx"}


def port_rows(problem: str, base: str | None = None, sol_path: str | None = None) -> dict:
    """Our port's vetted baseline per upstream shape: ``{"rows": {index: {us, shape, task}},
    "why"}``, the median of the target shape matched through ``port``'s dim map. A result
    failing :func:`vetted_result` leaves ``rows`` empty with ``why``."""
    port = KBH[problem].get("port")
    if not port:
        return {"rows": {}, "why": None}
    d = os.path.join(base or os.path.join(HERE, "sm120"), port["task"])
    res, why = vetted_result(d, port["task"], sol_path)
    if res is None:
        return {"rows": {}, "why": why}
    b = _bench()
    rows = b.summarize_result(res)["rows"]
    out, miss = {}, []
    for i, sh in enumerate(KBH[problem]["shapes"]):
        want = {port["dims"][k]: v for k, v in sh.items() if k in port["dims"]}
        hit = [r for r in rows if all(r["params"].get(k) == v for k, v in want.items())]
        if len(hit) == 1:
            out[i] = {"us": hit[0]["median_us"], "shape": hit[0]["shape"],
                      "task": port["task"]}
        elif not hit and i in port.get("pending", ()):
            continue
        else:
            # Said, never a silent gap in the port's geomean.
            miss.append(f"{_label(sh)} matches {len(hit)} target shapes")
    return {"rows": out, "why": f"{port['task']}: " + "; ".join(miss) if miss else None}


def kbh_problem(sol: dict, problem: str, fractions=None,
                our_peak_gbps: float | None = None, sol_path: str | None = None,
                ports: bool = True) -> dict:
    """A problem's rows and geomean share of our SOL (G * geomean(c), or per-shape f * c), and
    the share had the cell run on a Workstation board."""
    p = KBH[problem]
    if fractions is not None and len(fractions) != len(p["shapes"]):
        raise ValueError(f"{problem}: {len(fractions)} fractions for "
                         f"{len(p['shapes'])} shapes")
    rows = [kbh_row(sol, problem, sh, None if fractions is None else fractions[i],
                    our_peak_gbps) for i, sh in enumerate(p["shapes"])]
    pr = port_rows(problem, sol_path=sol_path) if ports else {"rows": {}, "why": None}
    for i, r in pr["rows"].items():
        # Our baseline beside the cell: its share of this row's SOL and the
        # fraction KBH's formula gives.
        rows[i].update(port_us=r["us"], port_pct=100.0 * rows[i]["sol_us"] / r["us"],
                       port_shape=r["shape"], port_kbh_f=rows[i]["kbh_ideal_us"] / r["us"])
    if fractions is None:
        g = p["best"]["fraction"]
        pct = 100.0 * g * _geomean(r["c"] for r in rows)
    else:
        g = _geomean(fractions)
        pct = _geomean(r["ours_pct"] for r in rows)
    ed = _geomean(r["edition"] for r in rows)
    return {"problem": problem, "regime": p["regime"], "kbh_fraction": g,
            "best_by": p["best"]["by"] if fractions is None else None,
            "rows": rows, "ours_pct": pct, "ours_pct_if_workstation": pct * ed,
            "port_refused": pr["why"]}


def fractions_from_log(path: str) -> list:
    """Per-shape fractions from a KBH log's ``shape=i solution_peak_fraction=x`` lines."""
    got = {}
    with open(path) as f:
        for ln in f:
            m = re.search(r"shape=(\d+)\s+solution_peak_fraction=([0-9.eE+-]+)", ln)
            if m:
                got[int(m.group(1))] = float(m.group(2))
    if sorted(got) != list(range(len(got))):
        raise ValueError(f"{path}: shapes {sorted(got)} are not 0..{len(got) - 1}")
    return [got[i] for i in range(len(got))]


def _ql(i: int, o: int, g: int) -> int:
    """A W4A16 linear's bytes: packed int4 plus bf16 scales and zeros."""
    return i * o // 2 + 2 * (i // g) * o * 2


def kbm_state_bytes() -> int:
    """One KBM step's in-out state: 3 KDA layers' S (f32) and their q/k/v conv windows (bf16)."""
    c = KBM_CONFIG
    return 3 * (c["H"] * c["Dk"] * c["Dk"] * 4 + 3 * (c["conv"] - 1) * c["H"] * c["Dk"] * 2)


def kbm_split(ctx: int) -> dict:
    """KBM's bytes per decoded token as byte kinds: ``resident`` (read the same every step,
    fits L2), ``written`` (state rewrite, MLA cache append, output) and ``streamed``
    (routed experts, MLA cache read)."""
    c = KBM_CONFIG
    d, H, Dk, g = c["d"], c["H"], c["Dk"], c["g"]
    kda_w = (4 * _ql(d, H * Dk, g) + _ql(H * Dk, d, g) + d * H * 2
             + 3 * H * Dk * c["conv"] * 2 + 2 * d * 2)
    kda_state_rw = 2 * (H * Dk * Dk * 4) + 2 * (3 * (c["conv"] - 1) * H * Dk * 2)
    mla_w = (_ql(d, c["mH"] * (c["nope"] + c["rope"]), g) + _ql(d, c["lora"] + c["rope"], g)
             + _ql(c["lora"], c["mH"] * (c["nope"] + c["vh"]), g) + _ql(c["mH"] * c["vh"], d, g)
             + 2 * d * 2)
    expert = _ql(d, c["m"], g) * 2 + _ql(c["m"], d, g)
    moe_w = d * c["E"] * 2 + (c["act"] + c["sh"]) * expert
    # The norms are inside kda_w and mla_w; the routers are the MoE's.
    dense_w = 3 * kda_w + mla_w + 4 * d * c["E"] * 2
    total_w = 3 * kda_w + mla_w + 4 * moe_w
    cache_r, cache_w = ctx * (c["lora"] + c["rope"]) * 2, (c["lora"] + c["rope"]) * 2
    total = total_w + 3 * kda_state_rw + cache_r + cache_w + 2 * d * 2
    state = kbm_state_bytes()
    assert 3 * kda_state_rw == 2 * state
    resident = dense_w + c["sh"] * 4 * expert + state
    written = state + cache_w + d * 2
    return {"streamed": total - resident - written, "resident": resident, "written": written}


def kbm_rows(sol: dict, ports: bool = True, base: str | None = None,
             sol_path: str | None = None) -> list:
    """Every published KBM cell at each ctx, and our vetted port's baseline, as us per token
    against our SOL cold (every byte crosses DRAM) and warm (None without a warm curve)."""
    out = []
    ours = {}
    if ports:
        d = os.path.join(base or os.path.join(HERE, "sm120"), KBM_PORT["task"])
        res, _why = vetted_result(d, KBM_PORT["task"], sol_path)
        if res is not None:
            for r in _bench().summarize_result(res)["rows"]:
                ours[r["params"].get(KBM_PORT["ctx"])] = r["median_us"]
            timed = res.get("l2_start")
    for ctx in KBM_CTX:
        split = kbm_split(ctx)
        total = sum(split.values())
        st = kbm_state_bytes()
        cold = roofs.shape_sol(sol, total=total, split=split, inplace=st, l2="full-clean")
        warm = roofs.shape_sol(sol, total=total, split=split, inplace=st, l2="warm") \
            if roofs.resident_budget(sol) else None
        for cell in KBM_CELLS:
            us = cell["us"].get(ctx)
            if us is None:
                continue
            out.append({"cell": cell["cell"], "ctx": ctx, "us": us, "bytes": total,
                        "split": split, "score": cell["score"], "source": cell["source"],
                        "sol_cold_us": cold["sol_us"], "cold_pct": 100.0 * cold["sol_us"] / us,
                        "sol_warm_us": warm["sol_us"] if warm else None,
                        "warm_pct": 100.0 * warm["sol_us"] / us if warm else None,
                        "warm_limit": warm["curve"] if warm else None})
        if ctx in ours:
            us = ours[ctx]
            out.append({"cell": f"ours: {KBM_PORT['task']} baseline, timed {timed}",
                        "ctx": ctx, "us": us, "bytes": total, "split": split,
                        "score": None, "source": f"sm120/{KBM_PORT['task']}/baseline.result.json",
                        "sol_cold_us": cold["sol_us"], "cold_pct": 100.0 * cold["sol_us"] / us,
                        "sol_warm_us": warm["sol_us"] if warm else None,
                        "warm_pct": 100.0 * warm["sol_us"] / us if warm else None,
                        "warm_limit": warm["curve"] if warm else None})
    return out


def _bench():
    """bench.py beside this file (its table rules), loaded by path."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("kbox_bench_for_convert",
                                                  os.path.join(HERE, "bench.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def timing_rows(ours: dict, kbh: dict, sol: dict | None = None) -> list:
    """Per shape, the suite's timing beside KBH's method on our board for one kernel, each
    scored as bench.py's tables do and against its own SOL (KBH's also against the dirty read
    roof when read-bound). Both results must pass, on one GPU, with the same shapes."""
    for r in (ours, kbh):
        if r.get("format") != "kbox-bench-result@2":
            raise ValueError(f"not a bench result: format {r.get('format')!r}")
        if r.get("ok") is not True:
            raise ValueError(f"the {r.get('timing', 'suite')} result did not pass "
                             "(ok is not true)")
    if sorted(map(str, ours.get("gpus") or [])) != sorted(map(str, kbh.get("gpus") or [])) \
            or not ours.get("gpus"):
        raise ValueError(f"the results ran on other GPUs: {ours.get('gpus')} vs "
                         f"{kbh.get('gpus')}")
    if ours.get("task") != kbh.get("task") or \
            ours.get("cubin_code_sha256") != kbh.get("cubin_code_sha256"):
        raise ValueError("the two results time another task or kernel "
                         f"({ours.get('task')}/{str(ours.get('cubin_code_sha256'))[:12]} vs "
                         f"{kbh.get('task')}/{str(kbh.get('cubin_code_sha256'))[:12]})")
    if ours.get("timing", "suite") != "suite" or kbh.get("timing") != "kbh":
        raise ValueError(f"timing {ours.get('timing', 'suite')!r} and {kbh.get('timing')!r}: "
                         "want the suite's and --timing kbh")
    b = _bench()
    a = {r["shape"]: r for r in b.summarize_result(ours)["rows"]}
    k = {r["shape"]: r for r in b.summarize_result(kbh)["rows"]}
    if set(a) != set(k) or not a:
        raise ValueError(f"the results time other shapes: {sorted(a)} vs {sorted(k)}")
    out = []
    for shape, ra in a.items():
        rk = k[shape]
        dirty = None
        if sol and "read_dirty" in sol and rk.get("curve") == "read":
            dirty = roofs.curve_us(sol, "read_dirty", ra["gbps"] * ra["median_us"] * 1e3)
        out.append({"shape": shape, "sol_us": ra["sol_us"], "curve": ra["curve"],
                    "kbh_sol_us": rk["sol_us"], "ours_us": ra["median_us"],
                    "kbh_us": rk["median_us"], "kbh_over_ours": rk["median_us"] / ra["median_us"],
                    "ours_pct": ra["pct_sol"], "kbh_pct": rk["pct_sol"],
                    "sol_dirty_us": dirty,
                    "kbh_pct_dirty": 100.0 * dirty / rk["median_us"] if dirty else None})
    return out


def _load_sol(path: str | None) -> dict:
    with open(path or os.path.join(HERE, "sm120", "sol.json")) as f:
        return json.load(f)


def _pct(x) -> str:
    return "—" if x is None else f"{x:.0f}%"


def print_kbh(tables: list, sol: dict) -> None:
    print(f"KernelBench-Hard on our roofs (sol.json {sol.get('when')}, gpu "
          f"{(sol.get('gpu') or {}).get('uuid')}); upstream {UPSTREAM['commit'][:12]}")
    print("c = SOL * peak_KBH / work_KBH; ours = f * c. if WS: the cell ran on a "
          "Workstation board (1792 GB/s).")
    print("Port: our task's baseline (sm120/<task>/baseline.result.json): median us, % of "
          "our SOL, and the KBH fraction its time earns under KBH's formula and peak.")
    print("| Problem | Shape | SOL us | Limit | c | KBH f | KBH us | Ours | if WS | "
          "Port us | Port % | Port as KBH f | Flags |")
    print("|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for t in tables:
        for r in t["rows"]:
            f = r["fraction"]
            print(f"| {t['problem']} | {r['label']} | {r['sol_us']:.1f} | {r['limit']} | "
                  f"{r['c']:.2f} | {'' if f is None else f'{f:.4f}'} | "
                  f"{'' if r['kbh_us'] is None else format(r['kbh_us'], '.1f')} | "
                  f"{_pct(r['ours_pct'])} | "
                  f"{_pct(None if r['ours_pct'] is None else r['ours_pct'] * r['edition'])} | "
                  f"{'' if r.get('port_us') is None else format(r['port_us'], '.1f')} | "
                  f"{_pct(r.get('port_pct'))} | "
                  f"{'' if r.get('port_kbh_f') is None else format(r['port_kbh_f'], '.4f')} | "
                  f"{'launch-bound' if r['launch_bound'] else ''} |")
        gc = _geomean(r["c"] for r in t["rows"])
        ported = [r for r in t["rows"] if r.get("port_us") is not None]
        whole = len(ported) == len(t["rows"])
        pg = _geomean(r["port_pct"] for r in ported) if whole else None
        pf = _geomean(r["port_kbh_f"] for r in ported) if whole else None
        print(f"| **{t['problem']}** | geomean ({t['best_by'] or 'per-shape fractions'}) | | | "
              f"{gc:.2f} | {t['kbh_fraction']:.4f} | | **{_pct(t['ours_pct'])}** | "
              f"{_pct(t['ours_pct_if_workstation'])} | | {_pct(pg)} | "
              f"{'' if pf is None else format(pf, '.4f')} | {t['regime']} regime |")
        if t.get("port_refused"):
            print(f"|  | port: {t['port_refused']} | | | | | | | | | | | |")


def print_kbm(rows: list, sol: dict) -> None:
    print(f"KernelBench-Mega 02_kimi_linear_decode, us per token on our roofs "
          f"(sol.json {sol.get('when')})")
    print("| Cell | ctx | MB/token | streamed / resident / written MB | us/token | "
          "SOL cold us | % cold | SOL warm us | % warm |")
    print("|---|---:|---:|---|---:|---:|---:|---:|---:|")
    for r in rows:
        s = r["split"]
        cell = r["cell"] if r["score"] is None else f"{r['cell']} ({r['score']:.2f}x)"
        print(f"| {cell} | {r['ctx']} | {r['bytes'] / 1e6:.1f} | "
              f"{s['streamed'] / 1e6:.1f} / {s['resident'] / 1e6:.1f} / {s['written'] / 1e6:.3f} | "
              f"{r['us']:.1f} | {r['sol_cold_us']:.1f} | {_pct(r['cold_pct'])} | "
              f"{'—' if r['sol_warm_us'] is None else format(r['sol_warm_us'], '.1f')} | "
              f"{_pct(r['warm_pct'])} |")


# benchmarks/hard/src/eval/timing.py: the flush before each launch.
KBH_FLUSH_TEXT = "_L2_FLUSH_BYTES = 128 * 1024 * 1024"


def pinned_facts() -> dict:
    """The facts taken from upstream: each KBH problem's formulas, regime and peak key, the
    board's peaks and the flush."""
    return {"commit": UPSTREAM["commit"],
            "kbh": {n: {k: p[k] for k in ("flops", "bytes", "regime", "peak")}
                    for n, p in sorted(KBH.items())},
            "peak_tflops": dict(sorted(KBH_PEAK_TFLOPS.items())),
            "peak_bandwidth_gb_s": KBH_BW_GBPS, "flush": KBH_FLUSH_TEXT}


def pinned_digest() -> str:
    return hashlib.sha256(json.dumps(pinned_facts(), sort_keys=True).encode()).hexdigest()


def upstream_problems(root: str, check_commit: bool = True) -> list:
    """How the pinned facts differ from an upstream clone at ``root`` (empty: they match);
    ``check_commit`` requires the pinned commit."""
    import subprocess
    probs = []
    if check_commit:
        head = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True,
                              text=True).stdout.strip()
        if head != UPSTREAM["commit"]:
            return [f"{root} is at {head[:12] or 'no commit'}, not the pinned "
                    f"{UPSTREAM['commit'][:12]}"]

    def read(rel):
        try:
            with open(os.path.join(root, rel)) as f:
                return f.read()
        except OSError as e:
            probs.append(f"{rel}: {e.strerror}")
            return ""
    for name, p in KBH.items():
        y = read(f"benchmarks/hard/problems-rtxpro6000/{name}/problem.yaml")
        for key, want in (("flops_formula", p["flops"]), ("bytes_formula", p["bytes"])):
            m = re.search(rf'^{key}:\s*"([^"]+)"', y, re.M)
            if not (m and m.group(1) == want):
                probs.append(f"{name}: {key} is {m.group(1) if m else None!r}, pinned {want!r}")
        for key, want in (("regime", p["regime"]), ("peak_tflops_key", p["peak"])):
            # The whole value: ``compute-extra`` is not ``compute``.
            if not re.search(rf"^{key}:\s*{re.escape(want)}\s*(?:#.*)?$", y, re.M):
                probs.append(f"{name}: {key} is not {want!r}")
    hw = read("benchmarks/hard/src/hardware/rtx_pro_6000.py")
    # 1800.01 is not 1800.0.
    if not re.search(rf"peak_bandwidth_gb_s={re.escape(str(KBH_BW_GBPS))}(?![\d.])", hw):
        probs.append(f"rtx_pro_6000.py: no peak_bandwidth_gb_s={KBH_BW_GBPS}")
    for k, v in KBH_PEAK_TFLOPS.items():
        if not re.search(rf'"{re.escape(k)}":\s*{re.escape(str(v))}(?![\d.])', hw):
            probs.append(f"rtx_pro_6000.py: {k} is not {v}")
    if not re.search(rf"^{re.escape(KBH_FLUSH_TEXT)}\s*(?:#.*)?$",
                     read("benchmarks/hard/src/eval/timing.py"), re.M):
        probs.append(f"timing.py: no line {KBH_FLUSH_TEXT!r}")
    return probs


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="convert.py", description=__doc__.split("\n\n")[0])
    p.add_argument("what", nargs="?", default="all",
                   choices=("all", "kbh", "kbm", "timing", "verify-upstream"))
    p.add_argument("results", nargs="*",
                   help="timing: OURS.json KBH.json; verify-upstream: a clone of UPSTREAM's repo")
    p.add_argument("--sol", help="the sol.json (default: sm120/sol.json)")
    p.add_argument("--problem", action="append", choices=sorted(KBH))
    p.add_argument("--fractions", action="append", default=[], metavar="PROBLEM=LOG",
                   help="per-shape fractions from a KBH benchmark log")
    p.add_argument("--our-peak", type=float, help="our DRAM peak, GB/s (default: the catalog's)")
    p.add_argument("--json", help="write the tables here")
    a = p.parse_args(argv)
    if a.what == "verify-upstream":
        if len(a.results) != 1:
            p.error("verify-upstream takes a clone of the upstream repo at the pinned commit")
        probs = upstream_problems(a.results[0])
        for q in probs:
            print(q)
        print(f"{'differs' if probs else 'matches'}: the pinned facts, digest {pinned_digest()} "
              f"(UPSTREAM['verified_digest'] {UPSTREAM['verified_digest']})")
        return 1 if probs else 0
    sol = _load_sol(a.sol)
    out = {"upstream": UPSTREAM, "sol": {"when": sol.get("when"), "gpu": sol.get("gpu")}}
    if a.what == "timing":
        if len(a.results) != 2:
            p.error("timing takes OURS.json KBH.json")
        with open(a.results[0]) as f1, open(a.results[1]) as f2:
            ours, kbh = json.load(f1), json.load(f2)
        rows = timing_rows(ours, kbh, sol)
        print(f"{ours.get('task')}: the suite's timing ({ours.get('l2_start', 'full-clean')}) "
              "and KBH's method on our board (full-dirty L2 before each launch, median)")
        print("| Shape | SOL us | Ours us | KBH-method us | ratio | Ours % | KBH-method % | "
              "KBH-method % of dirty roof |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|")
        for r in rows:
            print(f"| {r['shape']} | {r['sol_us']:.1f} | {r['ours_us']:.1f} | {r['kbh_us']:.1f} | "
                  f"{r['kbh_over_ours']:.2f} | {_pct(r['ours_pct'])} | {_pct(r['kbh_pct'])} | "
                  f"{_pct(r['kbh_pct_dirty'])} |")
        out["timing"] = rows
    else:
        fr = {}
        for spec in a.fractions:
            name, _, path = spec.partition("=")
            if name not in KBH or not path:
                p.error(f"--fractions {spec!r}: PROBLEM=LOG, PROBLEM one of {sorted(KBH)}")
            fr[name] = fractions_from_log(path)
        if a.what in ("all", "kbh"):
            tables = [kbh_problem(sol, n, fr.get(n), a.our_peak, sol_path=a.sol)
                      for n in (a.problem or KBH)]
            print_kbh(tables, sol)
            out["kbh"] = tables
        if a.what in ("all", "kbm"):
            if a.what == "all":
                print()
            rows = kbm_rows(sol, sol_path=a.sol)
            print_kbm(rows, sol)
            out["kbm"] = rows
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1, default=str)
            f.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
