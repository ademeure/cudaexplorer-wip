"""bench/convert.py: KernelBench-Hard / -Mega numbers on our measured roofs.

KBH grades a shape as f = work / t / peak_KBH with its own formulas and
assumed peaks; our %SOL is s = SOL / t. So s = f * c with
c = SOL * peak_KBH / work, which needs no KBH time. These tests pin the
conversions of an earlier hand-made scoping study (its SOL and byte
calculations) on the sol.json it used, frozen in
fixtures/bench/sol_scope_20260930.json, and the corrections the
converter makes: MoE FLOPs counted per routed row, the edition of the
board, the dirty flush, launch-bound rows.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import shutil
from pathlib import Path

import pytest

from kerneltools.climb import roofs

KBOX = Path(__file__).resolve().parents[2] / "studio" / "kernelbox"
FIX = Path(__file__).resolve().parent / "fixtures" / "bench"
SCOPE_SOL = json.loads((FIX / "sol_scope_20260930.json").read_text())


def _load():
    spec = importlib.util.spec_from_file_location("kbox_bench_convert",
                                                  KBOX / "bench" / "convert.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


convert = _load()

#: the scoping study's geomean of the KBH best cell on our roofs, unrounded
#: (the study printed them rounded: ~79%, ~15%, ...)
SCOPE_GEOMEAN = {"01_fp8_gemm": 79.2, "02_kda_cutlass": 14.9, "03_paged_attention": 92.8,
                 "05_topk_bitonic": 63.1, "06_sonic_moe_swiglu": 82.8, "07_w4a16_gemm": 65.8}
#: the scoping study's compact table: (SOL us, limit, c) per shape
SCOPE_ROWS = {
    "01_fp8_gemm": [(148.0, "fp8_tc", 1.08), (149.1, "fp8_tc", 1.08), (48.4, "read", 11.26),
                    (517.9, "fp8_tc", 1.08)],
    "02_kda_cutlass": [(12.5, "copy", 2.90), (21.7, "copy", 2.53), (21.7, "copy", 2.53),
                       (8.3, "copy", 3.88)],
    "03_paged_attention": [(26.1, "read", 1.40), (177.3, "read", 1.19), (47.9, "read", 1.28),
                           (69.5, "read", 1.24), (14.9, "read", 1.64)],
    "05_topk_bitonic": [(3.6, "read", 12.20), (5.6, "read", 4.80), (5.6, "read", 4.79),
                        (4.2, "read", 9.79), (5.6, "read", 4.80)],
    "06_sonic_moe_swiglu": [(14204, "bf16_tc", 8.61), (416, "read", 6.06),
                            (9469, "bf16_tc", 8.61)],
    "07_w4a16_gemm": [(21.6, "read", 1.46), (22.3, "read", 1.45), (55.5, "bf16_tc", 2.84),
                      (10.1, "read", 2.03), (24.9, "read", 1.41)],
}


@pytest.mark.parametrize("problem", sorted(SCOPE_GEOMEAN))
def test_the_best_cells_convert_as_scope_says(problem):
    t = convert.kbh_problem(SCOPE_SOL, problem, ports=False)
    assert t["ours_pct"] == pytest.approx(SCOPE_GEOMEAN[problem], abs=0.5)
    assert t["kbh_fraction"] == convert.KBH[problem]["best"]["fraction"]


@pytest.mark.parametrize("problem", sorted(SCOPE_ROWS))
def test_each_shape_matches_scopes_table(problem):
    rows = convert.kbh_problem(SCOPE_SOL, problem, ports=False)["rows"]
    assert len(rows) == len(SCOPE_ROWS[problem])
    for r, (sol_us, limit, c) in zip(rows, SCOPE_ROWS[problem]):
        assert r["sol_us"] == pytest.approx(sol_us, rel=0.005, abs=0.05)
        assert r["limit"] == limit
        assert round(r["c"], 2) == pytest.approx(c, abs=0.011)


def test_moe_flops_count_every_routed_row():
    """KBH's formula leaves out the top-K routed rows: our SOL counts them,
    the conversion keeps KBH's formula (it recovers KBH's time)."""
    p = convert.KBH["06_sonic_moe_swiglu"]
    for shape, r in zip(p["shapes"], convert.kbh_problem(SCOPE_SOL, "06_sonic_moe_swiglu", ports=False)["rows"]):
        assert r["flops"] == pytest.approx(shape["K"] * r["kbh_flops"])
    big = convert.kbh_problem(SCOPE_SOL, "06_sonic_moe_swiglu", ports=False)["rows"][0]
    assert big["c"] == pytest.approx(8 * 500.0 / SCOPE_SOL["mma_bf16"]["tflops"], rel=1e-6)


def test_the_edition_correction_applies_to_bandwidth_bound_rows():
    """KBH assumes a Workstation board; ours is the Server Edition. A cell
    timed on a Workstation moved its bytes faster: on our board it sits at
    our DRAM peak / 1792 of the converted share (SCOPE: paged ~93%, ~83%)."""
    t = convert.kbh_problem(SCOPE_SOL, "03_paged_attention", our_peak_gbps=1597.6, ports=False)
    assert t["ours_pct_if_workstation"] == pytest.approx(82.7, abs=0.5)
    fp8 = convert.kbh_problem(SCOPE_SOL, "01_fp8_gemm", our_peak_gbps=1597.6, ports=False)
    # three fp8_tc-bound shapes keep their share, the skinny read-bound one scales
    f = 1597.6 / convert.WORKSTATION_GBPS
    want = fp8["ours_pct"] * f ** 0.25
    assert fp8["ours_pct_if_workstation"] == pytest.approx(want, rel=1e-6)


def test_every_topk_shape_is_launch_bound():
    rows = convert.kbh_problem(SCOPE_SOL, "05_topk_bitonic", ports=False)["rows"]
    assert all(r["launch_bound"] for r in rows)
    assert not any(r["launch_bound"] for r in convert.kbh_problem(SCOPE_SOL, "01_fp8_gemm", ports=False)["rows"])


def test_per_shape_fractions_replace_the_geomean():
    fr = [0.5, 0.4, 0.1, 0.3]
    t = convert.kbh_problem(SCOPE_SOL, "01_fp8_gemm", fractions=fr, ports=False)
    for r, f in zip(t["rows"], fr):
        assert r["ours_pct"] == pytest.approx(100 * f * r["c"])
        assert r["kbh_us"] == pytest.approx(r["kbh_ideal_us"] / f)
    g = math.exp(sum(math.log(100 * f * r["c"]) for f, r in zip(fr, t["rows"])) / 4)
    assert t["ours_pct"] == pytest.approx(g)
    with pytest.raises(ValueError):
        convert.kbh_problem(SCOPE_SOL, "01_fp8_gemm", fractions=[0.5], ports=False)


def test_fractions_parse_from_a_benchmark_log(tmp_path):
    log = tmp_path / "bench.log"
    log.write_text("noise\nshape=0 solution_peak_fraction=0.5\nshape=2 "
                   "solution_peak_fraction=0.1\nshape=1 solution_peak_fraction=0.4\n"
                   "shape=3 solution_peak_fraction=0.3\n")
    assert convert.fractions_from_log(str(log)) == [0.5, 0.4, 0.1, 0.3]


def test_the_kbm_leader_passes_the_cold_roof_and_not_the_warm_one():
    """SCOPE: Opus 5.5 decodes a ctx-2048 token in 158.6 us, 101.5% of the
    cold read-curve SOL (243 MB a token): it must reuse L2 across tokens."""
    rows = convert.kbm_rows(SCOPE_SOL, ports=False)
    lead = next(r for r in rows if r["cell"] == "claude-opus-5-5" and r["ctx"] == 2048)
    assert lead["us"] == pytest.approx(1e6 / 6306, rel=1e-9)
    assert lead["cold_pct"] == pytest.approx(101.5, abs=0.3)
    assert lead["bytes"] == pytest.approx(243.4e6, rel=0.002)
    # the fixture has no warm curve: no warm %SOL rather than a guess
    assert lead["warm_pct"] is None


def test_kbm_split_is_the_scope_byte_count():
    """SCOPE's 120.7 MB reused a step counts the KDA state twice (read and
    rewrite): the split reads it once as resident and writes it once."""
    st = convert.kbm_state_bytes()
    assert st == pytest.approx(3 * (32 * 128 * 128 * 4 + 3 * 3 * 32 * 128 * 2))
    for ctx, mb in ((2048, 243.4), (8192, 250.5), (16384, 259.9)):
        s = convert.kbm_split(ctx)
        assert sum(s.values()) == pytest.approx(mb * 1e6, rel=0.001)
        assert s["resident"] + st == pytest.approx(120.7e6, rel=0.002)
        assert s["written"] > st and s["resident"] < 128 << 20


def test_the_kbm_warm_roof_keeps_the_state_in_l2():
    sol = json.loads((KBOX / "bench" / "sm120" / "sol.json").read_text())
    lead = next(r for r in convert.kbm_rows(sol)
                if r["cell"] == "claude-opus-5-5" and r["ctx"] == 2048)
    split = lead["split"]
    # warm: the routed experts and the cache cross DRAM, the rest is in L2
    assert lead["sol_warm_us"] == pytest.approx(
        roofs.curve_us(sol, "read", split["streamed"] + split["written"]
                       - convert.kbm_state_bytes()), rel=1e-6)
    assert 45 < lead["warm_pct"] < 60 and 95 < lead["cold_pct"] < 110


def test_the_pinned_upstream_facts_are_the_verified_ones():
    """The formulas, regimes, peaks and flush this file takes from upstream
    are the ones last checked against a clone at the pinned commit. An edit
    changes the digest: check the clone again (`python bench/convert.py
    verify-upstream CLONE`, a clone of UPSTREAM["repo"] at UPSTREAM["commit"])
    and record the new digest in UPSTREAM["verified_digest"]."""
    assert convert.pinned_digest() == convert.UPSTREAM["verified_digest"], (
        "the pinned upstream facts changed since they were verified: run "
        "`python bench/convert.py verify-upstream <clone>` and update verified_digest")


def _fake_upstream(root):
    """The upstream files the verifier reads, written from the pinned facts."""
    for name, p in convert.KBH.items():
        d = root / "benchmarks/hard/problems-rtxpro6000" / name
        d.mkdir(parents=True)
        (d / "problem.yaml").write_text(
            f'flops_formula: "{p["flops"]}"\nbytes_formula: "{p["bytes"]}"\n'
            f"regime: {p['regime']}\npeak_tflops_key: {p['peak']}\n")
    hw = root / "benchmarks/hard/src/hardware"
    hw.mkdir(parents=True)
    peaks = ", ".join(f'"{k}": {v}' for k, v in convert.KBH_PEAK_TFLOPS.items())
    (hw / "rtx_pro_6000.py").write_text(
        f"X = dict(peak_bandwidth_gb_s={convert.KBH_BW_GBPS}, peak_tflops_dense={{{peaks}}})\n")
    ev = root / "benchmarks/hard/src/eval"
    ev.mkdir(parents=True)
    (ev / "timing.py").write_text(convert.KBH_FLUSH_TEXT + "\n")


def test_the_upstream_verifier_names_a_drift(tmp_path):
    """The check behind verify-upstream, without the clone: silent on files
    that hold the pinned facts, and names each moved one."""
    _fake_upstream(tmp_path)
    assert convert.upstream_problems(str(tmp_path), check_commit=False) == []
    y = tmp_path / "benchmarks/hard/problems-rtxpro6000/01_fp8_gemm/problem.yaml"
    y.write_text(y.read_text().replace("2 * M * N * K", "2 * M * N * K + 1"))
    (tmp_path / "benchmarks/hard/src/eval/timing.py").write_text("_L2_FLUSH_BYTES = 0\n")
    probs = convert.upstream_problems(str(tmp_path), check_commit=False)
    assert any("01_fp8_gemm: flops_formula" in q for q in probs), probs
    assert any("timing.py" in q for q in probs), probs
    # near misses are drifts too: a longer token, a longer number,
    # the flush with more after it
    _fake_upstream(tmp_path / "near")
    near = tmp_path / "near"
    import re
    y = next(near.glob("benchmarks/hard/problems-rtxpro6000/*/problem.yaml"))
    y.write_text(re.sub(r"(?m)^(regime: \S+)$", r"\1-extra", y.read_text()))
    hw = near / "benchmarks/hard/src/hardware/rtx_pro_6000.py"
    hw.write_text(hw.read_text().replace(f"={convert.KBH_BW_GBPS}", f"={convert.KBH_BW_GBPS}1"))
    t = near / "benchmarks/hard/src/eval/timing.py"
    t.write_text(convert.KBH_FLUSH_TEXT + " * 2\n")
    probs = convert.upstream_problems(str(near), check_commit=False)
    assert any(": regime is not" in q for q in probs), probs
    assert any("peak_bandwidth_gb_s" in q for q in probs), probs
    assert any("timing.py" in q for q in probs), probs
    assert convert.upstream_problems(str(tmp_path))[0].endswith(
        f"not the pinned {convert.UPSTREAM['commit'][:12]}")


def test_no_per_cell_flush_factor():
    """Our full-dirty prep is not KBH's flush state (the paged best cell
    would beat our dirty roof), so the KBH conversion applies none; the
    dirty roof serves `timing`, where both runs are on our board."""
    sol = json.loads((KBOX / "bench" / "sm120" / "sol.json").read_text())
    assert "read_dirty" in sol, "bench/sm120/sol.json has no read_dirty curve"
    t = convert.kbh_problem(sol, "03_paged_attention")
    g = convert.KBH["03_paged_attention"]["best"]["fraction"]
    dirty = [roofs.curve_us(sol, "read_dirty", r["bytes"]) / r["kbh_ideal_us"]
             for r in t["rows"]]
    assert 100 * g * math.exp(sum(map(math.log, dirty)) / len(dirty)) > 100
    assert not any("dirty" in k for k in t) and not any("dirty" in k for k in t["rows"][0])


def test_timing_compare_pairs_the_two_methods(tmp_path):
    def res(timing, meds, **kw):
        return {"format": "kbox-bench-result@2", "task": "t", "timing": timing,
                "ok": True, "gpus": [["g0", "RTX"]], "cubin_code_sha256": "ab", **kw,
                "rows": [{"kind": "time", "shape": s, "variant": f"rep{i}", "median_us": m,
                          "mean_us": m, "params": {}, "sol_us": 10.0, "curve": "read",
                          "bytes": 1e7, "verify": {"check_launch_us": m}}
                         for s, ms in meds.items() for i, m in enumerate(ms)]}
    ours = res("suite", {"a": [12.0, 14.0], "b": [20.0, 20.0]})
    kbh = res("kbh", {"a": [15.0, 17.0], "b": [21.0, 21.0]})
    rows = convert.timing_rows(ours, kbh)
    assert [r["shape"] for r in rows] == ["a", "b"]
    # two reps: the median is their mean, as bench.py's tables take it
    assert rows[0]["ours_us"] == 13.0 and rows[0]["kbh_us"] == 16.0
    assert rows[0]["ours_pct"] == pytest.approx(100 * 10 / 13)
    assert rows[0]["kbh_pct"] == pytest.approx(100 * 10 / 16)
    # a rep far below its own check launch is dropped, as the table drops it
    gap = res("kbh", {"a": [15.0, 17.0], "b": [21.0, 21.0]})
    gap["rows"][0]["verify"]["check_launch_us"] = 100.0
    assert convert.timing_rows(ours, gap)[0]["kbh_us"] == 17.0
    for bad, why in ((dict(kbh, cubin_code_sha256="cd"), "kernel"),
                     (ours, "timing"),
                     (dict(kbh, ok=False), "did not pass"),
                     (dict(kbh, gpus=[["g1", "RTX"]]), "GPUs"),
                     (res("kbh", {"a": [15.0]}), "shapes")):
        with pytest.raises(ValueError, match=why):
            convert.timing_rows(ours, bad)


def test_the_cli_prints_every_problem(capsys, tmp_path):
    assert convert.main(["kbh", "--sol", str(FIX / "sol_scope_20260930.json")]) == 0
    out = capsys.readouterr().out
    for name in SCOPE_GEOMEAN:
        assert name in out
    js = tmp_path / "c.json"
    assert convert.main(["kbm", "--sol", str(FIX / "sol_scope_20260930.json"),
                         "--json", str(js)]) == 0
    assert json.loads(js.read_text())["kbm"]


def _recorded_nvcc(monkeypatch):
    """The committed port results name the cubins of one toolkit's builds, so these
    tests need that nvcc: set KBOX_RECORDED_NVCC to its path."""
    nvcc = os.environ.get("KBOX_RECORDED_NVCC", "")
    if not nvcc or not Path(nvcc).exists():
        pytest.skip("set KBOX_RECORDED_NVCC to the nvcc that built the committed results")
    monkeypatch.setenv("NVCC", nvcc)


def test_a_port_baseline_sits_beside_the_upstream_shapes(monkeypatch):
    _recorded_nvcc(monkeypatch)
    # the top-k port's published baseline (the fast-math default leaves its
    # code, so the result is still current): every upstream shape finds its
    # target row through KBH[...]["port"]["dims"], and the KBH fraction of
    # our time is KBH's own ideal time over it
    got = convert.port_rows("05_topk_bitonic")
    assert got["why"] is None and sorted(got["rows"]) == [0, 1, 2, 3, 4]
    assert got["rows"][2]["shape"] == "b32_n16384_k32"
    t = convert.kbh_problem(SCOPE_SOL, "05_topk_bitonic")
    r = t["rows"][0]
    assert r["port_pct"] == pytest.approx(100.0 * r["sol_us"] / r["port_us"])
    assert r["port_kbh_f"] == pytest.approx(r["kbh_ideal_us"] / r["port_us"])


def test_a_port_result_bench_would_refuse_is_not_shown(tmp_path, monkeypatch):
    # a result judged by another task.toml (here: its recorded digest) is
    # refused by bench.py's own publishing rules, so no stale port row (the
    # top-k port: its stored result is current, so only the edit refuses it)
    _recorded_nvcc(monkeypatch)
    src = KBOX / "bench" / "sm120" / "kbh05_topk_bitonic"
    d = tmp_path / "kbh05_topk_bitonic"
    shutil.copytree(src, d)
    assert convert.port_rows("05_topk_bitonic", base=str(tmp_path))["why"] is None   # control
    res = json.loads((d / "baseline.result.json").read_text())
    res["judged_by"]["task.toml"] = "0" * 64
    (d / "baseline.result.json").write_text(json.dumps(res))
    got = convert.port_rows("05_topk_bitonic", base=str(tmp_path))
    assert got["rows"] == {} and "task.toml" in got["why"]
    # nor one whose kernel is not the task's baseline.cu
    res = json.loads((src / "baseline.result.json").read_text())
    res["cubin_code_sha256"] = "0" * 64
    (d / "baseline.result.json").write_text(json.dumps(res))
    got = convert.port_rows("05_topk_bitonic", base=str(tmp_path))
    assert got["rows"] == {} and "cubin code sha256" in got["why"]
    # no result at all: nothing shown, nothing to explain
    (d / "baseline.result.json").unlink()
    assert convert.port_rows("05_topk_bitonic", base=str(tmp_path)) == {"rows": {}, "why": None}


def test_every_port_maps_every_upstream_key():
    from kernelbox.climb import task as climb_task
    for name, p in convert.KBH.items():
        port = p["port"]
        for sh in p["shapes"]:
            # every upstream key maps to one of our dims, or is a constant the
            # port holds at upstream's value
            fixed = port.get("fixed", {})
            assert set(sh) - set(port["dims"]) <= set(fixed), (name, sh)
            assert all(sh[k] == v for k, v in fixed.items() if k in sh), (name, sh)
        d = KBOX / "bench" / "sm120" / port["task"]
        if (d / "task.toml").is_file():
            # a port that exists names dims its targets really have, and
            # every upstream shape finds exactly one of them
            t = climb_task.load_task(str(d))
            params = [s.params for s in t.shapes if s.target]
            for i, sh in enumerate(p["shapes"]):
                want = {port["dims"][k]: v for k, v in sh.items() if k in port["dims"]}
                hits = [q for q in params if all(q.get(k) == v for k, v in want.items())]
                # a pending shape is not a target yet; every other is one
                assert len(hits) == (0 if i in port.get("pending", ()) else 1), \
                    (name, sh, len(hits))


def test_a_port_that_cannot_be_rebuilt_is_refused_not_raised(monkeypatch):
    # no nvcc: the baseline cannot be rebuilt to check its code, so the port
    # row is refused in words rather than crashing the table
    monkeypatch.setenv("NVCC", "/no/such/nvcc")
    monkeypatch.setenv("PATH", "/nonexistent")
    got = convert.port_rows("05_topk_bitonic")     # a current result: nvcc is the reason
    assert got["rows"] == {} and "nvcc" in got["why"]


@pytest.mark.skipif(shutil.which("nvcc") is None, reason="builds the task with nvcc")
def test_our_kbm_baseline_sits_beside_the_published_cells(monkeypatch):
    """The megakernel port's vetted baseline is a row per ctx, priced on
    the same roofs as the published cells, and says the L2 state it was
    timed from (warm is KernelBench-Mega's). The stored result timed the
    build from before the fast-math default (bench/sm120/README.md,
    "Baselines"): it is refused until measured again, and stands in here."""
    sol = json.loads((KBOX / "bench" / "sm120" / "sol.json").read_text())
    d = KBOX / "bench" / "sm120" / convert.KBM_PORT["task"]
    res, why = convert.vetted_result(str(d), convert.KBM_PORT["task"])
    assert res is None and "measure it again" in why     # red once it is re-measured
    stored = json.loads((d / "baseline.result.json").read_text())
    monkeypatch.setattr(convert, "vetted_result", lambda *a, **k: (stored, None))
    rows = [r for r in convert.kbm_rows(sol) if r["cell"].startswith("ours:")]
    assert sorted(r["ctx"] for r in rows) == list(convert.KBM_CTX)
    for r in rows:
        assert "timed warm" in r["cell"] and r["score"] is None
        assert r["warm_pct"] == pytest.approx(100.0 * r["sol_warm_us"] / r["us"])
