from __future__ import annotations
from kernelbox import power_sampler as ps
from kernelbox.mcp import validate as mcp_validate


def _result(power="absent", **b):
    bench = {"median_ms": 1.0, **b}
    if power != "absent":
        bench["power"] = power
    return {"ok": True, "benchmark": bench}


def test_no_echo_from_an_older_worker_is_said_not_assumed():
    payloads = [{"benchmark": {}}, {"benchmark": {"power": True}}, {}]
    results = [_result(), _result(), {"ok": True}]
    mcp_validate._power_batch_gate(results, payloads)
    for r in results[:2]:
        assert r["benchmark"]["power"] == {"unavailable": ps.NOT_HONOURED}
        assert r["ok"] is True
    assert "benchmark" not in results[2]


def test_echoes_off_and_withheld_are_left_alone():
    echo = {"counter": "POWER_INSTANT", "n": 40, "mean_w": 300.0}
    payloads = [{"benchmark": {}}, {"benchmark": {"power": False}},
                {"benchmark": {}}, {"benchmark": {}}]
    results = [_result(power=dict(echo)), _result(),
               {"ok": False, "benchmark": {"withheld": "x"}},
               {"ok": False, "error": "boom"}]
    mcp_validate._power_batch_gate(results, payloads)
    assert results[0]["benchmark"]["power"] == echo
    assert "power" not in results[1]["benchmark"]
    assert "power" not in results[2]["benchmark"]
    assert results[3] == {"ok": False, "error": "boom"}


def test_raw_asked_without_raw_says_so():
    payloads = [{"benchmark": {"power": "raw"}}, {"benchmark": {"power": "raw"}}]
    results = [_result(power={"n": 3}), _result(power={"unavailable": "no NVML"})]
    mcp_validate._power_batch_gate(results, payloads)
    assert results[0]["benchmark"]["power"]["raw"] == {"unavailable": ps.RAW_NOT_HONOURED}
    assert "raw" not in results[1]["benchmark"]["power"]


def test_an_older_workers_refusal_says_what_to_do():
    err = "ValueError: payload.benchmark has unsupported options: ['power']"
    results = [{"ok": False, "error": err},
               {"ok": False, "error": "unsupported options: ['samples']"}]
    mcp_validate._power_batch_gate(results, [{"benchmark": {"power": False}}, {}])
    assert results[0]["error"] == (
        err + ": the GPU worker predates benchmark.power: redeploy it, or omit "
        "benchmark.power")
    assert results[1]["error"] == "unsupported options: ['samples']"
    mcp_validate._power_batch_gate(results, [{"benchmark": {"power": False}}, {}])
    assert results[0]["error"].count("predates") == 1


def test_unpaired_results_get_only_the_refusal_wording():
    results = [_result()]
    mcp_validate._power_batch_gate(results, [{"benchmark": {}}, {"benchmark": {}}])
    assert "power" not in results[0]["benchmark"]


def test_the_servers_own_off_switch_is_named_in_the_refusal():
    err = "ValueError: payload.benchmark has unsupported options: ['power']"
    results = [{"ok": False, "error": err}]
    mcp_validate._power_batch_gate(results, [{"benchmark": {"power": False}}],
                                   server_off=True)
    assert results[0]["error"] == (err + ": " + ps.REFUSED_HINT + "; " + ps.SERVER_OFF_HINT)
    assert "KBOX_POWER_SAMPLES=0" in results[0]["error"]
