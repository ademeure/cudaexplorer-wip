from __future__ import annotations
import copy
import pydantic_core
from kernelbox.mcp.tools import run as mcp_run
from kernelbox.mcp import run_summary


def _tol_repeat(ok=True, n_bad=0, max_abs=3.9e-3, judged=True):
    """repeat as the worker returns it for a tolerance reference
    (one_off_run._repeat_runs): byte counts first, the tolerance last."""
    rep = {"runs": 1, "judged": [0], "unstable_runs": {"0": 0},
           "unstable_words": {"0": 0}, "first_unstable_run": None,
           "stable": True,
           "reference": {"item": 0, "atol": 1e-2, "rtol": 1e-4},
           "wrong_runs": {"0": 1}, "wrong_words": {"0": 3463},
           "first_run_wrong_words": {"0": 3463},
           "first_wrong_run": None if ok else 0, "wrong": not ok,
           "tolerance": {"atol": 1e-2, "rtol": 1e-4, "ok": ok,
                         "n_bad": {"0": n_bad}, "bad_runs": {"0": int(n_bad > 0)},
                         "max_abs": {"0": max_abs}, "max_rel": {"0": 2e-4},
                         "first_bad_run": None if ok else 0}}
    if not judged:
        rep["reference"]["judge"] = False
        del rep["wrong"], rep["first_wrong_run"], rep["tolerance"]["ok"]
        rep["tolerance"]["judged"] = False
    return rep


def _item(median_us=49.86, repeat=None, **kw):
    r = {"ok": True, "kind": "run_cubin_result@1",
         "kernels": [{"function": "rowsum", "cubin_sha256": "ab" * 32}],
         "outputs": [{"nbytes": 64, "sha256": "cd" * 32}],
         "benchmark": {"median_us": median_us, "cv": 0.009,
                       "verify": {"ok": True}}}
    if repeat is not None:
        r["repeat"] = repeat
    r.update(kw)
    return r


def test_the_line_says_tol_ok_with_max_abs():
    line = run_summary._summary_line(1, _item(repeat=_tol_repeat()), [])
    assert "tol ok max_abs 3.9e-3" in line, line
    assert "repeat 1 stable" in line, line


def test_the_line_says_tol_fail_with_n_bad():
    r = _item(repeat=_tol_repeat(ok=False, n_bad=12, max_abs=0.5), ok=False)
    line = run_summary._summary_line(1, r, [])
    assert "tol FAIL n_bad 12" in line, line
    assert "repeat wrong" in line, line


def test_an_unjudged_compare_says_so():
    line = run_summary._summary_line(1, _item(repeat=_tol_repeat(judged=False)), [])
    assert "tol not judged" in line and "max_abs 3.9e-3" in line, line


def test_a_byte_reference_has_no_tol_word():
    rep = _tol_repeat()
    del rep["tolerance"]
    assert "tol" not in run_summary._summary_line(1, _item(repeat=rep), [])


def test_the_repeat_block_leads_with_the_tolerance_verdict():
    """The keys keep their names (consumers read them); the block starts
    with the verdict and says what the byte counts are."""
    rep = _tol_repeat()
    results = [_item(), _item(repeat=copy.deepcopy(rep))]
    mcp_run._lead_repeat_with_tolerance(results)
    got = results[1]["repeat"]
    assert list(got)[:2] == ["tolerance", "wrong"], list(got)
    assert list(got["tolerance"])[0] == "ok"
    assert "tolerance.ok" in got["byte_counts"] and "wrong_words" in got["byte_counts"]

    assert {k: v for k, v in got.items() if k != "byte_counts"} == rep

    plain = _tol_repeat()
    del plain["tolerance"]
    results = [_item(repeat=copy.deepcopy(plain))]
    mcp_run._lead_repeat_with_tolerance(results)
    assert results[0]["repeat"] == plain and list(results[0]["repeat"]) == list(plain)


def test_an_unjudged_block_leads_with_judged_false():
    results = [_item(repeat=_tol_repeat(judged=False))]
    mcp_run._lead_repeat_with_tolerance(results)
    got = results[0]["repeat"]
    assert list(got)[0] == "tolerance" and list(got["tolerance"])[0] == "judged"
    assert "not judged" in got["byte_counts"]


def test_the_median_has_five_significant_figures_in_plain_decimals():
    for med, want in ((2043.71, "median 2043.7 us"), (49.4123, "median 49.412 us"),
                      (0.512345, "median 0.51235 us"), (123456.7, "median 123457 us"),
                      (5.0, "median 5.0000 us")):
        line = run_summary._summary_line(0, _item(median_us=med), [])
        assert want in line, (med, line)
        assert "e+" not in line


def test_a_plan_of_several_steps_says_per_plan_next_to_the_median():
    from kernelbox._bench_format import bench_headline
    new = bench_headline(launches=1, l2_start="full-clean", steps=4)
    old = ("median_ms: the median of one launch per sample (one launch runs "
           "the plan's 4 steps); the L2 fully cleaned before each sample")
    for h in (new, old):
        r = _item(median_us=2043.71)
        r["benchmark"]["headline"] = h
        line = run_summary._summary_line(0, r, [])
        assert "median 2043.7 us per plan (4 steps)" in line, (h, line)


def _env(results):
    return {"ok": True, "results": results, "count": len(results),
            "submission_id": "s", "duration_s": 1.0, "queue_wait_s": 0.0,
            "agent": "a"}


def _gpu():
    return {"device_name": "NVIDIA H100 80GB HBM3", "sm_arch": "sm_90a",
            "num_sms": 132, "uuid": "GPU-0000test", "l2_bytes": 52428800,
            "facts": {"dram_peak_gbps": 3350.0},
            "clocks_mhz": {"current": {"sm": 1980}}}


def _kernels():
    return [{"function": f"k{j}", "cubin_sha256": f"{j:02x}" * 32} for j in range(6)]


def test_compact_prints_the_shared_gpu_and_kernels_once():
    env = _env([_item(gpu=_gpu(), kernels=_kernels()) for _ in range(2)])
    out = mcp_run._compact_envelope(env)
    sh = out["shared"]
    gpu = {k: v for k, v in _gpu().items() if k != "clocks_mhz"}
    assert sh["gpu"] == gpu and sh["kernels"] == _kernels()
    assert "every item" in sh["note"]
    for r in out["results"]:
        assert "gpu" not in r and "kernels" not in r, r

    assert env["results"][0]["gpu"] == _gpu()


def test_compact_keeps_blocks_that_differ_on_each_item():
    a, b = _item(gpu=_gpu(), kernels=_kernels()), _item(gpu=_gpu(), kernels=_kernels()[:1])
    out = mcp_run._compact_envelope(_env([a, b]))
    assert out["shared"]["gpu"]["uuid"] == "GPU-0000test"
    assert "kernels" not in out["shared"]
    assert [r["kernels"] for r in out["results"]] == [_kernels(), _kernels()[:1]]

    one = mcp_run._compact_envelope(_env([_item(gpu=_gpu(), kernels=_kernels())]))
    assert "shared" not in one and one["results"][0]["kernels"] == _kernels()


def test_two_items_compact_is_small():
    full = _env([_item(gpu=_gpu(), kernels=_kernels()) for _ in range(2)])
    before = len(pydantic_core.to_json(
        {**full, "results": [mcp_run._compact_result(r) for r in full["results"]]},
        indent=2))
    after = len(pydantic_core.to_json(mcp_run._compact_envelope(full), indent=2))
    assert after < before - 700, (before, after)


def _compiled(nbytes=14_000):
    sass = "".join(f"        /*{i:04x}*/   FFMA R{i % 200}, R2, R3, R4 ;\n"
                   for i in range(nbytes // 44))
    return {"kind": "run_cubin_compiled@1",
            "cubins": [{"sha256": "ef" * 32, "bytes": 9000, "sm_arch": "sm_90a",
                        "sass": sass, "sass_format": "plain",
                        "sass_bytes": len(sass), "instructions": {"rowsum": 300}}],
            "kernels": [{"function": "rowsum", "cubin": 0}]}


def test_compact_passes_sass_by_reference():
    r = _item(compiled=_compiled())
    env = _env([r])
    out = mcp_run._compact_envelope(env)
    row = out["results"][0]["compiled"]["cubins"][0]
    assert isinstance(row["sass"], str) and len(row["sass"]) < 300, row["sass"]
    assert "compact: false" in row["sass"] and str(row["sass_bytes"]) in row["sass"]
    assert row["sass_bytes"] == r["compiled"]["cubins"][0]["sass_bytes"]
    assert row["instructions"] == {"rowsum": 300}
    assert len(env["results"][0]["compiled"]["cubins"][0]["sass"]) > 13_000

    single = mcp_run._compact_result(_item(compiled=_compiled()))
    assert "compact: false" in single["compiled"]["cubins"][0]["sass"]
