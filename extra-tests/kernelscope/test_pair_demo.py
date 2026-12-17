"""scripts/pair_demo.py plays the agent's side of the pair protocol (docs/PAIR_LOOP.md "For agents").
Here a stand-in for the page answers its request the way pairloop.js does: the state moves while the
kinds land, and the script prints each one as it lands, with its fetch call, then exits 0."""
import json
import os
import subprocess
import sys
import time

SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "studio", "kernelscope", "scripts", "pair_demo.py")
NULLS = {k: None for k in ("build", "time", "ktime", "ncu", "sass_trace", "cuda_trace")}


def _write(folder, state, extra):
    # as the page does: the extra file first, then the state, both of one publication
    extra.update(schema="kscope-pair-extra@1", seq=state["seq"], base=state["base"])
    for name, doc in (("kscope-extra.json", extra), ("kscope-state.json", state)):
        tmp = os.path.join(folder, name + ".tmp")
        with open(tmp, "w") as f:
            json.dump(doc, f)
        os.replace(tmp, os.path.join(folder, name))


def test_the_demo_writes_go_and_prints_each_result_as_it_lands(tmp_path):
    folder = str(tmp_path)
    with open(os.path.join(folder, "k.cu"), "w") as f:
        f.write("int x;\n")
    state = {"schema": "kscope-pair@2", "seq": 1, "kernel": "k_live", "base": "v_a:1", "edited_by": "human",
             "human_diff": "--- a/k.cu\n+++ b/k.cu\n@@ -1 +1 @@\n-int w;\n+int x;\n",
             "requests": {}, "latest": dict(NULLS), "human_focus": "k.cu:3"}
    extra = {"version": "v_a", "allowed": ["time", "ktime"], "mode": "fast", "history": None}
    _write(folder, state, extra)
    proc = subprocess.Popen([sys.executable, SCRIPT, folder, "--want", "time,ktime", "--edit", "k.cu",
                             "--focus", "k.cu:1", "--plan", "launch.toml", "--get", "time,ktime,ncu", "--timeout", "30"],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        go_path = os.path.join(folder, "go")
        for _ in range(200):
            if os.path.exists(go_path):
                break
            time.sleep(0.05)
        with open(go_path) as f:
            go = json.load(f)
        assert go["want"] == ["time", "ktime"] and go["base"] == "v_a:1" and go["focus"] == "k.cu:1", go
        assert go["plan"] == "launch.toml" and go["get"] == ["time", "ktime", "ncu"], go
        assert "mode" not in go, "the person's mode rules when the demo names none"
        with open(os.path.join(folder, "k.cu")) as f:
            assert f.read().startswith("int x;\n// pair demo "), "the edit an agent would make"
        rid = go["id"]
        # the page: time lands first, the timeline after it
        state["latest"] = dict(NULLS, time={"version": "v_b", "id": "rn_1", "ok": True, "median_us": 12.5,
                                            "vs_baseline": "-3.1%", "baseline_us": 12.9, "by": "agent"})
        extra["version"] = "v_b"
        state.update(seq=2, base="v_b:2")
        state["requests"] = {rid: {"state": "running", "mode": "fast", "done": ["time"], "pending": ["ktime"],
                                   "refused": {}, "cancelled": []}}
        _write(folder, state, extra)
        time.sleep(0.6)
        state["latest"]["ktime"] = {"version": "v_b", "id": "kt_2", "ok": True, "by": "agent",
                                    "top_waits": [{"at": "k.cu:3", "sass": "LDG.E R2, [R4]", "pc": "0x0070",
                                                   "share": 0.21}]}
        state["latest"]["build"] = {"version": "v_b", "ok": True, "registers": {"k": 16}, "by": "agent"}
        os.makedirs(os.path.join(folder, "kscope-results"))
        for name, doc in (("t.time.json", {"ok": True, "run_id": "rn_1"}),
                          ("t.ktime.json", {"ok": True, "rows": {"$pages": [1, 2], "pointer": "/rows",
                                                                 "files": "kscope-results/t.ktime.p<N>.json"}})):
            with open(os.path.join(folder, "kscope-results", name), "w") as f:
                json.dump(doc, f)
        state["requests"][rid] = {"state": "done", "mode": "fast", "done": ["time", "ktime"], "pending": [],
                                  "refused": {"ncu": "not allowed"}, "cancelled": [],
                                  "plan": {"ok": True, "file": "kscope-results/t.plan-save.json"},
                                  "files": {"time": "kscope-results/t.time.json", "ktime": "kscope-results/t.ktime.json"},
                                  "pages": {"time": 0, "ktime": 2},
                                  "not_fetched": {"ncu": "no ncu result for this code: ask for it in want first"}}
        extra["history"] = "kscope-history/20261014T174512Z_vb_agent-r1_ktime-top-LDG-21pct.json"
        state.update(seq=3, base="v_b:3")
        _write(folder, state, extra)
        out = proc.communicate(timeout=30)[0]
    finally:
        if proc.poll() is None:
            proc.kill()
    assert proc.returncode == 0, out
    assert "code v_a · may run: time, ktime · mode fast" in out, out
    assert "the person edited the code" in out and "+int x;" in out and "points at k.cu:3" in out, out
    assert "plan: saved" in out and "time: kscope-results/t.time.json (" in out, out
    assert "ktime: kscope-results/t.ktime.json (" in out and "an outline of 2 pages" in out, out
    assert "ncu: not fetched, no ncu result for this code" in out and "fetch:" not in out, out
    assert "12.5 us (-3.1% vs baseline)" in out and "wait 21% at k.cu:3: LDG.E R2, [R4]" in out, out
    assert out.index("time (agent)") < out.index("ktime (agent)"), out
    assert "ncu: refused, not allowed" in out and "registers k 16" in out, out
    assert "ktime-top-LDG-21pct.json" in out, out


def test_no_state_says_how_to_start(tmp_path):
    r = subprocess.run([sys.executable, SCRIPT, str(tmp_path), "--timeout", "1"],
                       capture_output=True, text=True, timeout=30)
    assert r.returncode == 2 and "Pair in a folder" in r.stdout, r.stdout
