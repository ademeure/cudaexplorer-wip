from __future__ import annotations
import copy
import json
import pytest
from lineinfo_split.serve import mcp_binding, mcp_pages
from lineinfo_split.serve.run.readback import HeldValues


CAP = mcp_binding.DEFAULT_MAX_BYTES


def test_a_pair_links_only_complete_identical_notes_before_paging():
    notes = {"caveat": "first " * 30, "vouch_caveat": "checked " * 30, "l2_caveat": "a short note"}
    p = {"brief": dict(notes, work_caveat="cut"),
         "timing": dict(notes, work_caveat="a longer explanation" * 60)}
    before = copy.deepcopy(p)
    compact = mcp_pages._pair_notes_once(p)
    assert compact["timing"] == dict(p["timing"], caveat={"$same_as": "/brief/caveat"},
                                     vouch_caveat={"$same_as": "/brief/vouch_caveat"})
    assert compact["brief"] == p["brief"]
    assert p == before


def test_read_back_values_are_cut_to_fit_and_only_where_the_h5_holds_them():
    p = {"ok": True, "h5_path": "k/runs/r.h5",
         "outputs": [{"name": "y", "values": HeldValues(range(500))}],
         "a": {"outputs": [{"name": "x", "values": HeldValues(range(500))}]}}
    whole = mcp_binding.slim_reply(p)
    assert [len(o["values"]) for o in (whole["outputs"][0], whole["a"]["outputs"][0])] == [500, 500]
    assert "values_cut" not in whole

    assert json.dumps(p) == json.dumps(json.loads(json.dumps(p)))
    out = mcp_binding.slim_reply(p, max_bytes=8192)
    assert [len(o["values"]) for o in (out["outputs"][0], out["a"]["outputs"][0])] == [128, 128]
    assert len(p["outputs"][0]["values"]) == 500 and "k/runs/r.h5" in out["values_cut"]

    nested = mcp_binding.slim_reply({"ok": True, "run": p}, max_bytes=8192)
    assert len(nested["run"]["outputs"][0]["values"]) == 128 and "k/runs/r.h5" in nested["values_cut"]
    lost = {"ok": True, "h5_note": "run .h5 not written: No space left on device",
            "outputs": [{"name": "y", "values": list(range(4096))}]}
    assert mcp_binding.slim_reply(lost, max_bytes=8192) == lost


_MAIN_KEEP = ("to keep one, save a plan that names it: plan {name, function, plan_name: \"keep_<run_id>\", "
              "format, source} with the format and text plan {name, function} shows and a line "
              "\"# <run_id>\", which leaves the kernel's own plan as it is (the page's Keep previous H5 "
              "setting, keep_previous_h5, keeps every run's)")


_MAIN_LASTS = ("That .h5 lasts until two newer runs of its kernel unless a saved plan names this run's id, "
               "so read what you need now; ")


def _main_values_cut(keep, paths, rest="", lasts=_MAIN_LASTS, keep_words=_MAIN_KEEP):
    """main's sentence for ``keep`` values a buffer and ``paths``; ``rest``, ``lasts`` and
    ``keep_words`` swap in the parts a new variant changes."""
    return (f"each buffer the .h5 holds shows its first {keep} values (read_back counts what "
            f"the run read); the rest are in h5_path {paths}{rest}: "
            "h5_meta lists its datasets (out_<name> for an output, <name> for an input, "
            "ref_<name> for what it was compared against), h5_slice reads them and "
            "h5_stats sums them up. " + lasts + keep_words)


def _held_reply(data_dir, n):
    """A run reply of two outputs y and z, ``n`` values each read back, marked held as a run marks it
    (readback.mark_held) with the "Saved outputs" caps workspace ``data_dir`` gives (run_h5.saved_caps)."""
    from lineinfo_split.serve import run_h5
    from lineinfo_split.serve.run import readback
    meta = [{"kind": "buffer", "name": "y", "role": "output"}, {"kind": "buffer", "name": "z", "role": "output"}]
    p = {"ok": True, "h5_path": "k/runs/r.h5",
         "outputs": [{"param": i, "name": m["name"], "read_back": n, "values": list(range(n))}
                     for i, m in enumerate(meta)]}
    readback.mark_held(p, {("got", 0), ("got", 1)}, saved=run_h5.saved_caps(data_dir, meta))
    return p


def _workspace(tmp_path, **settings):
    d = tmp_path / "data"
    d.mkdir(exist_ok=True)
    (d / "settings.json").write_text(json.dumps(settings))
    return str(d)


@pytest.mark.parametrize("n, settings", [(200, {}), (500, {"saved_outputs": True})])
def test_values_cut_gives_mains_words_where_saved_outputs_cut_no_output(tmp_path, n, settings):
    d = _workspace(tmp_path, **settings)
    out = mcp_binding.slim_reply(_held_reply(d, n), max_bytes=8192, data_dir=d)
    assert [len(o["values"]) for o in out["outputs"]] == [128, 128]
    assert out["values_cut"] == _main_values_cut(128, "k/runs/r.h5"), out["values_cut"]


_CEILING_KEEP = ("to keep one, save a plan that names it: plan {name, function, plan_name: \"keep_<run_id>\", "
                 "format, source} with the format and text plan {name, function} shows and a line "
                 "\"# <run_id>\", which leaves the kernel's own plan as it is (the page's Keep previous H5 "
                 "setting, keep_previous_h5, keeps up to 3 previous runs on this server)")


_NONE_KEEP = ("to keep one, save a plan that names it: plan {name, function, plan_name: \"keep_<run_id>\", "
              "format, source} with the format and text plan {name, function} shows and a line "
              "\"# <run_id>\", which leaves the kernel's own plan as it is (the page's Keep previous H5 "
              "setting, keep_previous_h5, keeps no previous run on this server)")


@pytest.mark.parametrize("settings, rest, lasts, keep_words", [

    ({}, ", except that Saved outputs (saved_outputs) or the plan's saved key kept only the first 256 values "
         "of y and the first 256 values of z there, so a value past that count is in no file",
     _MAIN_LASTS, _MAIN_KEEP),
    ({"saved_outputs": True, "keep_previous_h5": 0}, "",
     "That .h5 lasts until a newer run of its kernel (Keep previous H5, keep_previous_h5, keeps no previous "
     "run here) unless a saved plan names this run's id, so read what you need now; ", _MAIN_KEEP),
    ({"saved_outputs": True, "keep_previous_h5": 2}, "",
     "That .h5 lasts until 3 newer runs of its kernel (Keep previous H5, keep_previous_h5, keeps 2 previous "
     "runs here) unless a saved plan names this run's id, so read what you need now; ", _MAIN_KEEP),
    ({"saved_outputs": True, "keep_previous_h5": True}, "",
     "That .h5 is not removed for newer runs of its kernel while Keep previous H5 (keep_previous_h5) keeps "
     "every run's; ", _MAIN_KEEP),
    ({"saved_outputs": True, "keep_previous_h5": True, "server_values": {"keep_previous_h5": 3}}, "",
     "That .h5 lasts until 4 newer runs of its kernel (Keep previous H5, keep_previous_h5, keeps 3 previous "
     "runs here) unless a saved plan names this run's id, so read what you need now; ", _CEILING_KEEP),

    ({"saved_outputs": True, "server_values": {"keep_previous_h5": 0}}, "",
     "That .h5 lasts until a newer run of its kernel (Keep previous H5, keep_previous_h5, keeps no previous "
     "run here) unless a saved plan names this run's id, so read what you need now; ", _NONE_KEEP),
])
def test_values_cut_says_what_the_h5_holds_and_keeps_where_mains_words_are_untrue(tmp_path, settings, rest,
                                                                                 lasts, keep_words):
    d = _workspace(tmp_path, **settings)
    out = mcp_binding.slim_reply(_held_reply(d, 500), max_bytes=8192, data_dir=d)
    assert out["values_cut"] == _main_values_cut(128, "k/runs/r.h5", rest, lasts, keep_words), out["values_cut"]


def test_a_runs_l2_note_rides_once():
    o = "the time is not a DRAM figure. " + "A" * 650
    single = mcp_binding._once({"brief": {"l2_note": o}, "timing": {"l2_note": o},
                                "benchmark": {"l2_note": o}}, "l2_note")
    assert single["timing"]["l2_note"] == single["benchmark"]["l2_note"] == {"$same_as": "/brief/l2_note"}


def test_slim_reply_drops_the_plan_and_build_echoes():
    res = {"hash": "h", "args": [{"name": "x", "count": 4}]}
    p = {"ok": True, "resolved": res, "eval": {"ok": True, "resolved": dict(res)}}
    out = mcp_binding.slim_reply(p)
    assert out["eval"]["resolved"] == {"$same_as": "/resolved"}, out
    assert p["eval"]["resolved"] == res
    b = {"ok": True, "version_id": "v_1",
         "version_row": {"desc": {"id": "v_1", "hashes": {}}, "aliases": {}}}
    out = mcp_binding.slim_reply(b)
    assert out["version_row"] == {"$same_as": "/version_id",
                                  "full": "get_version {id}"}, out
    other = {"ok": True, "version_id": "v_2", "version_row": {"desc": {"id": "v_1"}}}
    assert mcp_binding.slim_reply(other)["version_row"] == other["version_row"]

    pair = {"ok": True, "mode": "pair", "a": {"params": [{"name": "x"}]},
            "b": {"params": [{"name": "x"}], "function": "f"}}
    out = mcp_binding.slim_reply(pair)
    assert out["b"] == {"params": {"$same_as": "/a/params"}, "function": "f"}, out
    assert out["a"] == pair["a"] and pair["b"]["params"] == [{"name": "x"}]
    pair["b"]["params"] = [{"name": "y"}]
    assert mcp_binding.slim_reply(pair)["b"]["params"] == [{"name": "y"}]


def _h():
    from types import SimpleNamespace
    return SimpleNamespace(server=SimpleNamespace(), _actor="human:local")


def test_escaped_string_pages_never_pass_text_they_did_not_return():
    """A lone surrogate makes the whole reply ASCII-escaped: an emoji is then
    12 bytes, past the 6 the part budget assumed, and next_offset skipped
    text the part did not hold."""
    h = _h()
    doc = {"s": "\ud800" + "\U0001F600" * 5000, "pad": 1}
    raw = mcp_binding._dumps(doc).encode()
    handle = mcp_binding._pages(h.server).put("human:local", "probe", raw)
    got, offset = "", 0
    while True:
        code, p = mcp_binding._page_part(h, {"handle": handle, "path": "/s",
                                             "offset": offset}, 8192)
        assert code == 200 and p["type"] == "string" and isinstance(p["value"], str), p
        assert len(mcp_binding._dumps(p).encode()) <= 8192
        assert len(p["value"]) == p["count"]
        got += p["value"]
        if "next_offset" not in p:
            break
        offset = p["next_offset"]
    assert got == doc["s"]


def test_keys_true_names_a_long_key_within_the_cap():
    h = _h()
    doc = {"\U0001F600" * 4096: 1, "b": 2}
    raw = mcp_binding._dumps(doc).encode()
    handle = mcp_binding._pages(h.server).put("human:local", "probe", raw)
    code, p = mcp_binding._page_part(h, {"handle": handle, "keys": True}, 8192)
    assert code == 200 and len(mcp_binding._dumps(p).encode()) <= 8192, p
    assert p["value"][0].endswith("[4096 chars, ~k0]") and p["value"][1] == "b", p["value"]
    code, p = mcp_binding._page_part(h, {"handle": handle}, 8192)
    assert code == 200 and len(mcp_binding._dumps(p).encode()) <= 8192
    assert list(p["value"])[1] == "b"


def test_a_part_with_a_lone_surrogate_never_drops_items():
    h = _h()
    rows = ["界" * 3000] * 6 + ["\udc80"] + ["t%d" % i for i in range(5)]
    for doc, path in (({"ok": True, "rows": rows}, "/rows"),
                      ({"ok": True, "obj": {f"k{i}": r for i, r in enumerate(rows)}}, "/obj")):
        raw = mcp_binding._dumps(doc).encode()
        handle = mcp_binding._pages(h.server).put("human:local", "probe", raw)
        got, offset = [], 0
        while True:
            code, p = mcp_binding._page_part(h, {"handle": handle, "path": path,
                                                 "offset": offset}, 16384)
            assert code == 200, p
            assert len(mcp_binding._dumps(p).encode()) <= 16384, len(mcp_binding._dumps(p))
            assert p["count"] == len(p["value"]), p["count"]
            got += list(p["value"].values()) if isinstance(p["value"], dict) else p["value"]
            if "next_offset" not in p:
                break
            offset = p["next_offset"]
        assert got == rows


def test_one_item_over_the_part_is_outlined_within_it():
    h = _h()
    arr = [{f"k{j:03d}": "v" * 2000 for j in range(190)}] * 3
    raw = mcp_binding._dumps({"arr": arr}).encode()
    handle = mcp_binding._pages(h.server).put("human:local", "probe", raw)
    code, p = mcp_binding._page_part(h, {"handle": handle, "path": "/arr"})
    assert code == 200 and p["truncated"] is True and p["count"] == 1, p
    assert len(mcp_binding._dumps(p).encode()) <= CAP

    item = p["value"][0]
    stub = next(v["$page"] for v in item.values() if isinstance(v, dict) and "$page" in v)
    code, q = mcp_binding._page_part(h, {"handle": handle, "path": stub["path"]})
    assert code == 200 and q["value"] == "v" * 2000, q


def test_an_outline_of_many_medium_members_keeps_their_shape():
    h = _h()
    payload = {"ok": True, "rows": list(range(20000)),
               "meta": {f"f{j}": {"a": list(range(300)), "s": "z" * 3000} for j in range(150)}}
    raw = mcp_binding._dumps(payload).encode()
    o = mcp_binding._over_cap_result(h, "probe", payload, raw, CAP)
    assert len(mcp_binding._dumps(o).encode()) <= CAP
    rows = o["rows"]["$page"]
    assert rows["type"] == "array" and rows["items"] == 20000 and rows["head"][:3] == [0, 1, 2]

    meta = o["meta"]
    assert list(meta) == [f"f{j}" for j in range(150)]
    stubs = [v["$page"] for v in meta.values() if "$page" in v]
    assert stubs and all(st["type"] == "object" and st["n_keys"] == 2 for st in stubs)


_RESOLVED = {"hash": "h" * 16, "args": [{"name": f"buf{i}", "count": 4096, "kind": "buffer",
                                        "fill": "randn"} for i in range(24)]}
