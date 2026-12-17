"""same_as "auto" (serve/run_digests.py): the page's Run holds a single run to the newest earlier run of the same
function with the same inputs, by whole-buffer digests of its outputs, which a selecting run's worker still hashes up
to OUTPUT_DIGEST_MAX_BYTES each. That run was never checked, so the answer is "same outputs as the last run" or
"outputs changed", never a pass or a fail, and a run with no such baseline says why."""
from lineinfo_split.serve import page_surface as ps
from lineinfo_split.serve import run_digests
from lineinfo_split.serve import run_outcome
from lineinfo_split.serve.run.entry import _wire_args

BUF = {"kind": "buffer", "elem": "f32", "count": 4, "read_back": 4}


def test_auto_is_a_request_of_its_own_and_keeps_the_default_storage():
    assert run_digests.check_request({"same_as": "auto"}, "") is None
    assert "same_as_outputs" in run_digests.check_request({"same_as": "auto", "same_as_outputs": ["y"]}, "")
    assert "a compare judges side 1" in run_digests.check_request({"same_as": "auto", "compare": True}, "")
    assert '"auto"' in run_digests.check_request({"same_as": "rn_nope"}, "")
    # a named run asks for whole digests ("full" storage); auto reads the default's output digests
    assert not run_digests.asks_digests({"same_as": "auto"})
    assert run_digests.asks_digests({"same_as": "rn_" + "0" * 24})


def test_digest_outputs_marks_only_the_outputs_a_selecting_run_hashes_whole():
    args = [dict(BUF),                                          # an output
            dict(BUF),                                          # the plan's input
            dict(BUF, read_only=True), dict(BUF, probe=True), dict(BUF, pack={"group": "g"}),
            dict(BUF, init="page_side"),                        # a table the worker measures
            dict(BUF, read_back=0),                             # reads nothing back
            dict(BUF, count=(64 << 20) // 4 + 1),               # past OUTPUT_DIGEST_MAX_BYTES
            {"kind": "scalar", "ctype": "i32", "value": 3}]
    meta = [{"role": "output"}, {"role": "input"}] + [{}] * 7
    got = run_digests.digest_outputs(args, meta)
    assert [a.get("digest") is True for a in got] == [True] + [False] * 8
    assert run_digests.digest_outputs([dict(BUF, count=(64 << 20) // 4)], [{}])[0]["digest"] is True
    assert "digest" not in args[0]          # a copy: the request's own spec is left as it was


def test_a_const_buffer_a_plan_calls_an_output_is_never_hashed_or_compared():
    """A plan's role can call a const buffer an output, so digest_outputs marks it; the wired spec makes it read-only
    and drops the mark, so the worker never hashes an input."""
    meta = [{"name": "w", "role": "output"}, {"name": "y", "role": "output"}, {"name": "big", "role": "output"}]
    marked = run_digests.digest_outputs([dict(BUF), dict(BUF), dict(BUF, count=(64 << 20) // 4 + 1)], meta)
    assert [a.get("digest") is True for a in marked] == [True, True, False]
    wired = _wire_args(marked, {"read_only_params": [0], "params": ["w", "y", "big"]})
    assert wired[0].get("read_only") is True and "digest" not in wired[0] and wired[1]["digest"] is True
    # the outputs auto compares, and those it names as not compared; the const buffer is in neither
    assert run_digests.output_cover(wired, meta, {"w": "aa", "y": "bb", "big": None}) == (["y"], ["big"])
    # whole storage hashes an output the mark missed, and a name two parameters share is never compared
    assert run_digests.output_cover([dict(BUF)], [{"name": "y", "role": "output"}], {"y": "bb"}) == (["y"], [])
    twin = [{"name": "p1", "role": "output"}, {"name": "p1", "role": "output"}]
    assert run_digests.output_cover([dict(BUF), dict(BUF)], twin, {"p1": "aa"}) == ([], ["p1"])
    # a kernel whose names repeat has no per-input prints, and auto says why before any store is read
    row, why = run_digests.auto_baseline("", "k", "f", ["y"], None, "key")
    assert row is None and "repeats or leaves out a parameter name" in why, why
    # a measured table is in neither list
    table = [dict(BUF, init="page_side"), dict(BUF)]
    assert run_digests.output_cover(table, [{"name": "t", "role": "output"}, {"name": "y", "role": "output"}],
                                    {"t": None, "y": "bb"}) == (["y"], [])


def test_an_output_not_read_back_is_named_as_not_compared():
    """With outputs out and stats, stats.read_back=0 keeps no digest. It must be named "not compared", or the note
    says "same outputs" over an output nobody looked at."""
    meta = [{"name": "out", "role": "output"}, {"name": "stats", "role": "output"}]
    wired = [dict(BUF, digest=True), dict(BUF, read_back=0)]
    assert run_digests.output_cover(wired, meta, {"out": "aa", "stats": None}) == (["out"], ["stats"])
    rid = "rn_" + "1" * 24
    note = run_outcome._same_as({"state": "ran"}, {"auto": True, "state": "identical", "run_id": rid,
                                                   "not_compared": ["stats"]}, "rn_x")["note"]
    assert note.startswith(f"same outputs as the last run {rid}; stats not compared")


def test_no_baseline_without_a_store_or_an_output():
    assert run_digests.auto_baseline("", "k", "f", [], {}, "key")[0] is None
    row, why = run_digests.auto_baseline("", "k", "f", ["y"], {}, "key")
    assert row is None and "no run store" in why, why


def test_auto_never_picks_a_run_whose_inputs_have_other_names(monkeypatch):
    """Rename a scalar from scale to factor and change its value: no input is shared, so a rule over shared names
    alone would call them the same inputs. auto takes only a run with the same input names, printed the same."""
    from lineinfo_split.items import run_items, run_pages
    old = {"kind": "sassrun", "mode": "single", "function": "f", "id": "rn_old", "created_at": "2026-12-01",
           "digests": {"y": "aa"}, "inputs": {"scale": "i32:2"}, "inputs_key": "k1"}
    monkeypatch.setattr(run_pages, "is_store", lambda d: True)
    monkeypatch.setattr(run_items, "kernel_rows", lambda d, k: [old])
    row, why = run_digests.auto_baseline("/store", "k", "f", ["y"], {"factor": "i32:3"}, "k2")
    assert row is None and "same inputs" in why, why
    row, why = run_digests.auto_baseline("/store", "k", "f", ["y"], {"scale": "i32:2", "n": "i32:4"}, "k2")
    assert row is None, "an input only this run has is not the same inputs either"
    assert run_digests.auto_baseline("/store", "k", "f", ["y"], {"scale": "i32:2"}, "k1")[0] is old


def test_the_outcome_says_same_or_changed_and_never_passes():
    rid = "rn_" + "1" * 24
    same = run_outcome._same_as({"state": "ran"}, {"auto": True, "state": "identical", "run_id": rid}, "rn_x")
    assert same["state"] == "ran" and same["note"].startswith(f"same outputs as the last run {rid}")
    assert "not a check that they are right" in same["note"]
    changed = run_outcome._same_as({"state": "ran"}, {"auto": True, "state": "differ", "run_id": rid,
                                                      "differ": ["y"], "not_compared": ["big"]}, "rn_x")
    assert changed["state"] == "ran" and changed["note"] == f"outputs changed since the last run {rid}: y; big not compared"
    none = run_outcome._same_as({"state": "ran"}, {"auto": True, "state": "none", "why": "no earlier run"}, "rn_x")
    assert none["note"] == "not compared with an earlier run: no earlier run"


def test_a_run_held_to_the_last_run_passes_the_public_page_gate():
    """The page's Run sends same_as "auto" (sassedit_press.js runRequestBody and pendingRunParams), so a public serve
    takes it on a single Run, a riding run and an early run."""
    assert ps.refusal("sassrun", {"name": "k", "function": "f", "same_as": "auto"}) is None
    for op, key in (("inline_sass", "run"), ("sass_textedit", "run"), ("recompile", "early_run")):
        assert ps.refusal(op, {"name": "k", key: {"gpu_type": "auto", "same_as": "auto"}}) is None, op
