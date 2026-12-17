"""The standalone accuracy report pairs outputs by id, compares exactly and ships its notices."""
import html
from pathlib import Path

import numpy as np
import pytest

from kernelbox import report

h5py = pytest.importorskip("h5py")


def write_case(path, **datasets):
    with h5py.File(path, "w") as f:
        for key, value in datasets.items():
            f[key] = value
    return str(path)


def outputs(path, **kw):
    entry = report.build_report([path], atol=0, rtol=0, **kw)["files"][0]
    return entry, {o["index"]: o for o in entry["outputs"]}


def test_outputs_pair_by_id_not_position(tmp_path):
    path = write_case(tmp_path / "sparse.h5", expected_0=np.array([1.0]),
                      expected_1=np.array([2.0]), got_1=np.array([1.0]))
    entry, by_id = outputs(path)
    assert by_id[0]["status"] == "missing" and "metrics" not in by_id[0]
    assert "got_0" in by_id[0]["error"]
    assert by_id[1]["status"] == "compared"
    assert by_id[1]["metrics"]["mismatch"] == 1
    assert by_id[1]["metrics"]["exact_pct"] == 0
    assert entry["problems"] == 1


def test_expected_only_file_is_not_a_problem(tmp_path):
    path = write_case(tmp_path / "ref.h5", expected_0=np.ones(3), expected_2=np.zeros(2))
    entry, by_id = outputs(path)
    assert [o["status"] for o in by_id.values()] == ["expected_only", "expected_only"]
    assert entry["problems"] == 0 and not entry["has_got"]


def test_extra_duplicate_and_misshaped_outputs_are_reported(tmp_path):
    path = write_case(tmp_path / "bad.h5",
                      expected=np.ones(2), expected_0=np.ones(2), got_0=np.ones(2),
                      expected_1=np.ones(4), got_1=np.ones((2, 2)),
                      got_3=np.ones(1))
    entry, by_id = outputs(path)
    assert by_id[0]["status"] == "duplicate"
    assert "expected, expected_0" in by_id[0]["error"]
    assert by_id[1]["status"] == "shape" and "metrics" not in by_id[1]
    assert by_id[3]["status"] == "extra" and "expected_3" in by_id[3]["error"]
    assert entry["problems"] == 3


def test_mixed_integer_and_float_compare_without_losing_bits():
    big = 2 ** 53
    m = report.case_metrics(np.array([float(big)]), np.array([big + 1], dtype=np.int64), 0, 0)
    assert (m["mismatch"], m["exact_pct"], m["max_abs"]) == (1, 0, 1.0)
    m = report.case_metrics(np.array([big + 1], dtype=np.int64), np.array([float(big)]), 0, 0)
    assert (m["mismatch"], m["max_abs"]) == (1, 1.0)
    m = report.case_metrics(np.array([float(big)]), np.array([big], dtype=np.int64), 0, 0)
    assert (m["mismatch"], m["exact_pct"]) == (0, 100)

    top = np.array([2 ** 64 - 1], dtype=np.uint64)
    assert not report.exact_equal(np.array([2.0 ** 64]), top).any()
    assert not report.exact_equal(np.array([-1], dtype=np.int64), top).any()
    assert report.exact_equal(np.array([7], dtype=np.int8), np.array([7], dtype=np.uint64)).all()
    assert not report.exact_equal(np.array([0.5]), np.array([0], dtype=np.int32)).any()
    assert not report.exact_equal(np.array([np.nan]), np.array([0], dtype=np.int32)).any()
    assert not report.exact_equal(np.float32([0.1]), np.float64([0.1])).any()


def test_hidden_integer_difference_never_plots_as_zero(tmp_path):
    big = 2 ** 60
    path = write_case(tmp_path / "ints.h5", expected_0=np.array([big, 5], dtype=np.int64),
                      got_0=np.array([float(big + 1), 5.0]))
    _entry, by_id = outputs(path)
    o = by_id[0]
    assert o["got_dtype"] == "float64" and o["dtype"] == "int64"
    # float(2**60 + 1) rounds to 2**60, so this pair really is equal; the int64 2**60 + 1 is not.
    assert o["metrics"]["mismatch"] == 0
    path = write_case(tmp_path / "ints2.h5", expected_0=np.array([big + 1, 5], dtype=np.int64),
                      got_0=np.array([float(big), 5.0]))
    o = outputs(path)[1][0]
    assert o["metrics"]["mismatch"] == 1 and o["metrics"]["max_abs"] == 1.0
    assert o["hist"]["zeros"] == 1                 # only the equal element
    assert max(v for row in o["heat"]["data"] for v in row if v is not None) == 1.0


def test_relative_error_covers_nonzero_references_only():
    m = report.case_metrics(np.array([1.0, 2.0]), np.array([0.0, 1.0]), 0, 0)
    assert m["max_rel"] == 1.0 and m["zero_ref_diff"] == 1
    m = report.case_metrics(np.array([1.0]), np.array([0.0]), 0, 0)
    assert m["max_rel"] is None and m["zero_ref_diff"] == 1 and m["mismatch"] == 1
    m = report.case_metrics(np.array([np.nan, 1.0]), np.array([np.nan, np.nan]), 0, 0)
    assert m["special_bad"] == 1 and m["exact_pct"] == 50


def test_embedded_viewer_carries_its_notices(tmp_path):
    bundle = report._h5web_bundle_dir()
    if bundle is None:
        pytest.skip("no H5Web bundle in this checkout")
    path = write_case(tmp_path / "tiny.h5", expected_0=np.float32([1, 2, 3]),
                      got_0=np.float32([1, 2, 3]))
    text = report.report_html([path], title="%%H5WEB_JS%% <b>")
    with open(f"{bundle}/h5web.txt", encoding="utf-8") as f:
        notices = f.read()
    assert '<details id="third-party-notices"' in text
    assert html.escape(notices) in text
    assert "h5wasm license statement" in text and "Permission is hereby granted" in text
    assert "<title>%%H5WEB_JS%% &lt;b&gt;" in text       # inserted values are not re-expanded

    no_bundle = report.report_html([path], embed_h5=False)
    assert "third-party-notices" not in no_bundle and "%%" not in no_bundle


def test_bundle_without_notices_is_not_embedded(tmp_path, monkeypatch):
    (tmp_path / "h5web_bundle.js").write_text("window.__h5bundle = {};")
    monkeypatch.setenv("KBOX_H5WEB_BUNDLE_DIR", str(tmp_path))
    path = write_case(tmp_path / "tiny.h5", expected_0=np.ones(2), got_0=np.ones(2))
    text = report.report_html([path])
    assert "window.__h5bundle = {};" not in text and "third-party-notices" not in text


def test_large_integer_differences_keep_their_exact_size():
    big = 2 ** 53
    m = report.case_metrics(np.array([float(big - 1)]), np.array([big + 1], np.int64), 1, 0)
    assert (m["max_abs"], m["mismatch"]) == (2.0, 1)
    m = report.case_metrics(np.array([2.0 ** 64]), np.array([2 ** 64 - 3071], np.uint64), 2048, 0)
    assert (m["max_abs"], m["mismatch"]) == (3071.0, 1)
    m = report.case_metrics(np.array([float(big + 2)]), np.array([big + 1], np.int64), 1, 0)
    assert (m["max_abs"], m["mismatch"]) == (1.0, 0)
    m = report.case_metrics(np.array([2 ** 60 + 383], np.int64), np.array([2 ** 60 - 63], np.int64),
                            300, 0)
    assert (m["max_abs"], m["mismatch"]) == (446.0, 1)
    top, bottom = np.iinfo(np.int64).max, np.iinfo(np.int64).min
    m = report.case_metrics(np.array([top], np.int64), np.array([bottom], np.int64), 0, 0)
    assert m["max_abs"] == report._r(2 ** 64 - 1)          # metrics keep five digits


def test_unreadable_outputs_are_reported_not_dropped(tmp_path):
    path = tmp_path / "odd.h5"
    with h5py.File(path, "w") as f:
        f["expected_0"] = f["got_0"] = np.ones(1)
        f["got_00"] = np.array([2 + 3j])
        f["got_2"] = np.array([4j])
        f["expected_3"] = np.ones(1)
        f["got_3"] = h5py.SoftLink("/expected_3")
        f["expected_4"] = h5py.Empty("f")
        f["got_4"] = np.ones(1)
    entry, by_id = outputs(str(path))
    assert by_id[0]["status"] == "duplicate" and "got_00" in by_id[0]["error"]
    assert by_id[2]["status"] == "unreadable" and "complex" in by_id[2]["error"]
    assert by_id[3]["status"] == "unreadable" and "link" in by_id[3]["error"]
    assert by_id[4]["status"] == "unreadable" and "null dataset" in by_id[4]["error"]
    assert entry["problems"] == 4


def test_nonfinite_mismatches_are_infinite_errors():
    m = report.case_metrics(np.array([np.nan, np.inf]), np.array([0.0, 0.0]), 0, 0)
    assert m["zero_ref_diff"] == 2 and m["special_bad"] == 2
    m = report.case_metrics(np.array([1.0, np.inf]), np.array([1.0, 3.0]), 0, 0)
    assert m["max_abs"] == "inf" and m["rmse"] == "inf" and m["ulp"]["max"] == "inf"
    assert m["max_rel"] == "inf"
    assert m["mismatch"] == 1


def test_overflowing_difference_still_meets_its_tolerance_honestly():
    m = report.case_metrics(np.array([-1e308]), np.array([1e308]), 0, 1.9)
    assert m["mismatch"] == 1 and m["max_rel"] == 2.0
    m = report.case_metrics(np.array([-1e308]), np.array([1e308]), 0, 2.1)
    assert m["mismatch"] == 0


def test_percentages_and_rms_never_round_to_agreement():
    got = np.ones(20001)
    got[-1] = 1.0001
    m = report.case_metrics(got, np.ones(20001), 1e-3, 0)
    assert m["exact"] == 20000 and m["exact_pct"] < 100 and m["mismatch"] == 0
    assert report.case_metrics(np.array([1e-200]), np.array([0.0]), 0, 0)["rmse"] == 1e-200
    assert report.case_metrics(np.array([1e200]), np.array([0.0]), 0, 0)["rmse"] == 1e200


def test_empty_output_is_not_a_comparison(tmp_path):
    path = write_case(tmp_path / "empty.h5", expected_0=np.empty(0, np.float16),
                      got_0=np.empty(0, bool))
    entry, by_id = outputs(path)
    assert by_id[0]["status"] == "empty" and "metrics" not in by_id[0]
    assert entry["problems"] == 0


def test_large_output_ids_keep_exact_labels(tmp_path):
    path = write_case(tmp_path / "ids.h5", got_9007199254740992=np.ones(1),
                      expected_9007199254740993=np.ones(1), got_9007199254740993=np.ones(1))
    _entry, by_id = outputs(path)
    assert by_id[2 ** 53]["label"] == "9007199254740992" and by_id[2 ** 53]["status"] == "extra"
    assert by_id[2 ** 53 + 1]["label"] == "9007199254740993"


def test_plots_and_tables_show_small_and_hidden_differences(tmp_path):
    path = write_case(tmp_path / "tiny.h5", x=np.array([0.0, 1.0]),
                      expected_0=np.array([1.0, 1.0]), got_0=np.array([1.0, 1.0 + 2 ** -52]))
    o = outputs(path)[1][0]
    assert o["hist"]["lo"] <= -16 and sum(o["hist"]["counts"]) == 1 and o["hist"]["zeros"] == 1
    path = write_case(tmp_path / "big.h5", x=np.array([1.0]),
                      expected_0=np.array([2 ** 60 + 1], np.int64), got_0=np.array([2.0 ** 60]))
    worst = outputs(path)[1][0]["scatter"]["worst"][0]
    assert (worst["g"], worst["e"], worst["a"]) == (str(2.0 ** 60), str(2 ** 60 + 1), 1.0)


def test_ulp_distance_handles_byte_order_and_signed_zero():
    one = np.array([1.0], np.float32)
    up = np.nextafter(one, np.float32(2))
    assert report.ulp_diff(up.astype(">f4"), one.astype(">f4"))[0] == 1
    tiny = np.array([np.float16(2 ** -24)])
    assert report.ulp_diff(tiny, np.array([np.float16(-0.0)]))[0] == 1
    assert report.ulp_diff(np.float32([-0.0]), np.float32([0.0]))[0] == 0


def test_incomplete_notices_keep_the_viewer_out(tmp_path, monkeypatch):
    bundle = report._h5web_bundle_dir()
    if bundle is None:
        pytest.skip("no H5Web bundle in this checkout")
    copy = tmp_path / "bundle"
    copy.mkdir()
    for name in ("h5web_bundle.js", "h5web_styles.css", "package-lock.json"):
        (copy / name).write_bytes((Path(bundle) / name).read_bytes())
    notices = (Path(bundle) / "h5web.txt").read_text()
    monkeypatch.setenv("KBOX_H5WEB_BUNDLE_DIR", str(copy))
    path = write_case(tmp_path / "tiny.h5", expected_0=np.ones(2), got_0=np.ones(2))
    cut = notices[:notices.index("Package zustand@5.0.8\n") + len("Package zustand@5.0.8\n")]
    for text in ("", notices[:110], notices.replace("Package three@", "Package other@"), cut):
        (copy / "h5web.txt").write_text(text)
        assert "third-party-notices" not in report.report_html([path])
    (copy / "h5web.txt").write_text(notices)
    page = report.report_html([path])
    assert "third-party-notices" in page and "<style>body.reflex" not in page


def test_large_integer_tolerance_is_settled_exactly():
    m = report.case_metrics(np.array([2 ** 53 + 1], np.int64), np.array([0.0]), 2.0 ** 53, 0)
    assert m["mismatch"] == 1
    m = report.case_metrics(np.array([-1.0]), np.array([2 ** 53 + 3], np.int64), 0, 1)
    assert m["mismatch"] == 1
    m = report.case_metrics(np.array([2 ** 53 + 1], np.int64), np.array([1.0]), 2.0 ** 53, 0)
    assert m["mismatch"] == 0


def test_mixed_exact_differences_stay_fast_and_exact():
    n = 200_000
    got = np.full(n, 2 ** 60 + 1, np.int64)
    exp = np.full(n, float(2 ** 60 - 512))
    exp[0] = 0.5
    c = report.compare(got, exp)
    assert c["delta"][1] == 513.0 and c["delta"][0] == float(2 ** 60)
    u = report.compare(np.full(3, 2 ** 63 + 5, np.uint64), np.full(3, float(2 ** 63)))
    assert (u["delta"] == 5.0).all()


def test_subnormal_and_mixed_dtype_differences_stay_visible(tmp_path):
    m = report.case_metrics(np.array([5e-324, 0, 0, 0, 0]), np.zeros(5), 0, 0)
    assert m["rmse"] > 0 and m["mean_abs"] > 0
    path = write_case(tmp_path / "mixed.h5", x=np.ones(1), expected_0=np.float64([0.1]),
                      got_0=np.float32([0.1]))
    worst = outputs(path)[1][0]["scatter"]["worst"][0]
    assert worst["g"] != worst["e"]


def test_ulp_signed_zero_lattice():
    a = np.nextafter(np.float32(0), np.float32(-1))
    z = np.float32([0.0])
    assert report.ulp_diff(np.array([a]), z)[0] == 1
    assert report.ulp_diff(np.array([a]), -z)[0] == 1
    assert report.ulp_diff(np.array([a]), np.array([-a]))[0] == 2


def test_infinite_errors_are_named_in_plots(tmp_path):
    path = write_case(tmp_path / "inf.h5", expected_0=np.array([1.0, 1.0]),
                      got_0=np.array([1.0, np.inf]))
    o = outputs(path)[1][0]
    assert o["hist"]["inf"] == 1 and o["hist"]["nonfinite"] == 0 and o["heat"]["has_inf"]


def test_odd_files_still_render(tmp_path):
    path = tmp_path / "odd.h5"
    with h5py.File(path, "w") as f:
        f["x"] = np.array([1 + 0j])
        f["expected_0"] = f["got_0"] = np.ones(2)
        f["got_" + "0" * 5000] = np.ones(2)
        f.attrs["tags"] = np.array([b"x", b"y"])
        f.attrs["input_order"] = '[["x"]]'
        f.create_dataset("got_1", data=np.ones(64), chunks=(8,), fletcher32=True)
        f["expected_1"] = np.ones(64)
    with open(path, "r+b") as raw:                 # corrupt got_1's first chunk
        data = raw.read()
        at = data.index(np.ones(8).tobytes())
        raw.seek(at)
        raw.write(np.zeros(8).tobytes())
    rep = report.build_report([str(path), str(path)], atol=0, rtol=0)
    entry = rep["files"][0]
    by_id = {o["index"]: o for o in entry["outputs"]}
    assert by_id[0]["status"] == "duplicate"
    assert by_id[1]["status"] == "unreadable" and "could not be read" in by_id[1]["error"]
    assert entry["unread_inputs"] and rep["identical_inputs"] is None
    assert "%%" not in report.render_html(rep)


def test_integer_differences_below_2_53_are_exact_too():
    m = report.case_metrics(np.array([2 ** 52 + 1], np.int64), np.array([-(2 ** 52)], np.int64),
                            float(2 ** 53), 0)
    assert m["mismatch"] == 1


def test_labelled_outputs_and_odd_tolerances(tmp_path):
    path = write_case(tmp_path / "label.h5", x=np.ones(2), expected_out=np.ones(2),
                      got_out=np.array([1.0, 2.0]))
    entry, by_id = outputs(path)
    assert by_id[0]["status"] == "compared" and by_id[0]["metrics"]["mismatch"] == 1
    assert [k for k, _a in report.load_case(path)["inputs"]] == ["x"]
    path = write_case(tmp_path / "two.h5", expected_a=np.ones(1), expected_b=np.ones(1),
                      got_0=np.ones(1))
    entry = report.build_report([path], atol=0, rtol=0)["files"][0]
    assert entry["unpaired"] == ["expected_a", "expected_b"] and entry["problems"] >= 2
    path = tmp_path / "none.h5"
    with h5py.File(path, "w") as f:
        f["x"] = np.ones(1)
    assert report.build_report([str(path)])["files"][0]["problems"] == 1
    path = tmp_path / "tol.h5"
    with h5py.File(path, "w") as f:
        f["expected_0"] = np.ones(1)
        f["got_0"] = np.array([1.0005])
        f.attrs["atol"] = np.array([0.0])
        f.attrs["rtol"] = "0"
    entry = report.build_report([str(path)])["files"][0]
    assert (entry["atol"], entry["rtol"]) == (0.0, 0.0) and entry["outputs"][0]["metrics"]["mismatch"] == 1
    path = tmp_path / "badtol.h5"
    with h5py.File(path, "w") as f:
        f["expected_0"] = f["got_0"] = np.ones(1)
        f.attrs["atol"] = "tight"
        f.attrs["ref"] = h5py.Empty("f")
    rep = report.build_report([str(path)])
    assert "not a finite number" in rep["files"][0]["notes"][0]
    report.render_html(rep)                      # odd attributes still render


def test_worst_table_without_a_single_input(tmp_path):
    path = write_case(tmp_path / "two_inputs.h5", a=np.ones(3), b=np.ones(3),
                      expected_0=np.zeros(3), got_0=np.array([0.0, 2.0, 1.0]))
    o = outputs(path)[1][0]
    assert "scatter" not in o and [w["i"] for w in o["worst"]] == [[1], [2]]
    assert o["worst"][0]["x"] is None


def test_damaged_notices_keep_the_viewer_out_without_crashing(tmp_path, monkeypatch):
    bundle = report._h5web_bundle_dir()
    if bundle is None:
        pytest.skip("no H5Web bundle in this checkout")
    copy = tmp_path / "bundle"
    copy.mkdir()
    for name in ("h5web_bundle.js", "h5web.txt", "package-lock.json"):
        (copy / name).write_bytes((Path(bundle) / name).read_bytes())
    monkeypatch.setenv("KBOX_H5WEB_BUNDLE_DIR", str(copy))
    path = write_case(tmp_path / "tiny.h5", expected_0=np.ones(2), got_0=np.ones(2))
    notices = (Path(bundle) / "h5web.txt").read_text()
    (copy / "h5web.txt").write_text(notices[:notices.index("Package zustand@5.0.8") + 21])
    assert "third-party-notices" not in report.report_html([path])
    (copy / "h5web.txt").write_bytes(b"\xff\xfe")
    assert "third-party-notices" not in report.report_html([path])
    (copy / "h5web.txt").write_text(notices)
    (copy / "package-lock.json").write_text("{")
    assert "third-party-notices" not in report.report_html([path])


def test_tolerance_must_be_finite_and_metrics_stay_finite(tmp_path):
    path = tmp_path / "tol.h5"
    with h5py.File(path, "w") as f:
        f["expected_0"] = np.ones(1)
        f["got_0"] = np.array([100.0])
        f.attrs["atol"] = "1e999"
        f.attrs["rtol"] = 0.0
    rep = report.build_report([str(path)])
    assert rep["files"][0]["outputs"][0]["metrics"]["mismatch"] == 1 and rep["files"][0]["notes"]
    m = report.case_metrics(np.zeros(1), np.array([np.finfo(np.float64).max]), 0, 0)
    import json
    json.dumps(m, allow_nan=False)


def test_large_integer_tolerance_recheck_stays_fast():
    import time
    n = 500_000
    start = time.perf_counter()
    m = report.case_metrics(np.full(n, 2 ** 52 + 1, np.int64), np.full(n, 2 ** 52 + 2, np.uint64), 1, 0)
    assert m["mismatch"] == 0 and time.perf_counter() - start < 5.0   # about 0.03 s here; the Python fallback took over 1 s


def test_fractional_differences_beside_large_integers_are_rechecked(tmp_path):
    m = report.case_metrics(np.array([2 ** 53 + 1], np.int64), np.array([1.75]), 2.0 ** 53 - 1, 0)
    assert m["mismatch"] == 1
    path = tmp_path / "tol.h5"
    with h5py.File(path, "w") as f:
        f["expected_0"] = f["got_0"] = np.ones(1)
        f.attrs["atol"] = "[" + "9" * 310 + "]"
    assert report.build_report([str(path)])["files"][0]["notes"]


@pytest.mark.parametrize("atol, rtol", [(0.0, 1.0), (float(2 ** 52), 0.0)])
def test_a_fraction_beside_a_large_integer_is_settled_exactly_at_the_tolerance(atol, rtol):
    got = np.array([-0.25], dtype=np.float64)
    exp = np.array([2 ** 52], dtype=np.int64)
    assert report.case_metrics(got, exp, atol, rtol)["mismatch"] == 1


def test_the_mean_error_does_not_overflow_where_the_errors_do_not():
    got = np.array([1e308, 1e308])
    m = report.case_metrics(got, np.zeros(2), 0.0, 0.0)
    assert m["mean_abs"] == 1e308
