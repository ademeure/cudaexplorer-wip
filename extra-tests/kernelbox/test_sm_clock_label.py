from __future__ import annotations
import contextlib
import json
from kernelbox import backends
from kernelbox import gpu_session
from kernelbox import one_off_run as oor
from kernelbox import _local_worker_pool
from kernelbox.mcp import help as mcp_help
from kernelbox.mcp import run_summary


def _flat(text: str) -> str:
    return " ".join(str(text).split())


def test_meta_line_says_the_clock_was_read_after_the_batch():
    r = {"gpu": {"clocks_mhz": {"scope": "post_batch",
                                "current": {"sm": 1980}, "max": {"sm": 1980}}}}
    meta = run_summary._meta_line(r)
    assert "sm clock 1980 MHz" in meta, meta
    assert "after the batch" in meta and "max 1980" in meta, meta
    assert "not under load" in meta, meta


def test_meta_line_without_a_scope_or_max_does_not_invent_them():
    meta = run_summary._meta_line({"gpu": {"clocks_mhz": {"current": {"sm": 1920}}}})
    assert "sm clock 1920 MHz" in meta and "max" not in meta, meta
    assert "after the batch" not in meta, meta


def test_the_sample_really_is_taken_after_the_batch(monkeypatch):
    """The docs say post_batch: the sampler stamps it, from one NVML read."""
    calls = []

    def fake(target):
        calls.append(target)
        return {"source": "nvml", "current": {"sm": 1980}, "max": {"sm": 1980}}
    from kernelbox import _run_gpu
    monkeypatch.setattr(_run_gpu, "_nvml_clocks", fake)
    uid = "GPU-8c2e1f3a-0000-0000-0000-000000000000"
    rs = [{"gpu": {"uuid": uid}}, {"gpu": {"uuid": uid}}]
    oor.attach_batch_clock_snapshot(rs)
    assert len(calls) == 1
    for r in rs:
        c = r["gpu"]["clocks_mhz"]
        assert c["scope"] == "post_batch" and c["current"]["sm"] == 1980


def test_the_local_backend_samples_after_the_launches(monkeypatch):
    """The order the docs state, on the path a local server takes: the
    launches (evaluate_run_payloads_json, told to skip its own sample) run
    first, the one clock read after them."""
    calls = []

    def evaluate(payloads, *, clock_snapshot=True, batch_session=False):
        calls.append(("launches", clock_snapshot))
        return [json.dumps({"ok": True, "gpu": {"uuid": "GPU-x"}})
                for _p in payloads]

    def attach(results):
        calls.append(("clock", None))
        return results
    monkeypatch.setattr(oor, "evaluate_run_payloads_json", evaluate)
    monkeypatch.setattr(oor, "attach_batch_clock_snapshot", attach)
    monkeypatch.setattr(_local_worker_pool, "local_worker_reserve",
                        contextlib.nullcontext)
    monkeypatch.setattr(gpu_session, "local_batch_session_requested",
                        lambda: False)
    backends.LocalGPU().run_cubin_batch([{"kind": "run_cubin@1"}])
    assert calls == [("launches", False), ("clock", None)], calls


def test_the_container_path_samples_after_the_launches(monkeypatch):
    """The Modal container path: evaluate_run_payloads_json runs every item,
    then takes its one sample."""
    calls = []

    def one(p, **_kw):
        calls.append("launch")
        return json.dumps({"ok": True, "gpu": {"uuid": "GPU-x"}})

    def snap(results):
        calls.append("clock")
        return results
    monkeypatch.setattr(oor, "evaluate_run_payload_json", one)
    monkeypatch.setattr(oor, "_batch_clock_snapshot", snap)
    oor.evaluate_run_payloads_json([json.dumps({"kind": "run_cubin@1"})] * 2)
    assert calls == ["launch", "launch", "clock"], calls


def test_run_cubin_help_labels_both_clock_reads_and_points_at_the_cycles():
    doc = _flat(mcp_help.topics()["run_cubin.gpu"])
    at = doc.index("gpu.clocks_mhz")
    part = doc[at:at + 900]
    for fact in ("post_batch", "benchmark.sm_clock_mhz", "max",
                 "ktime", "clock64"):
        assert fact in part, (fact, part)
