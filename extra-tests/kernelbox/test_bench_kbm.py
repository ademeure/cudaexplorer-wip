"""The KernelBench-Mega ports' own logic, checked without a GPU: the MoE
tie guard admits every routing a correct kernel can produce, and the
builder that forces a tie really ties (bench/sm120/kbm_moe_decode)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

KBOX = Path(__file__).resolve().parents[2] / "studio" / "kernelbox"
SUITE = KBOX / "bench" / "sm120"


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bench = _load(KBOX / "bench" / "bench.py", "kbox_bench_kbm")
MOE = _load(SUITE / "kbm_moe_decode" / "ref.py", "kbm_moe_ref")


def _kernel_top8(ref_logits, rng, steps):
    """What a correct kernel may pick: each bf16 logit up to ``steps`` bf16
    steps from the reference's, ties to the lower id."""
    k = rng.integers(-steps, steps + 1, ref_logits.size)
    got = np.array([MOE.bf16_neighbour(np.array([v]), int(d))[0] for v, d in zip(ref_logits, k)])
    return tuple(sorted(np.argsort(-got, kind="stable")[:MOE.TOP]))


@pytest.mark.parametrize("E", [16, 256])
def test_the_tie_guard_admits_every_kernel_routing(E):
    rng = np.random.default_rng(E)
    many = 0
    for _ in range(400):
        ref = MOE.bf16(rng.standard_normal(E) * 0.96)
        if rng.random() < 0.3:                       # an exact tie at the boundary
            o = np.argsort(-ref, kind="stable")
            ref[o[MOE.TOP]] = ref[o[MOE.TOP - 1]]
        rs = MOE.routings(ref)
        many += len(rs) > 1
        assert tuple(sorted(np.argsort(-ref, kind="stable")[:MOE.TOP])) in rs
        for _k in range(4):
            assert _kernel_top8(ref, rng, MOE.STEPS) in rs
        assert len(set(rs)) == len(rs) and all(len(r) == MOE.TOP for r in rs)
    assert many > 40                                  # the guard is not idle


def _feasible(ref, sel, steps):
    """A top 8 a kernel can produce: some threshold sits at or below every
    chosen logit's highest value and at or above every other's lowest."""
    lo = MOE.bf16_neighbour(ref, -steps)
    hi = MOE.bf16_neighbour(ref, steps)
    rest = [e for e in range(ref.size) if e not in sel]
    return min(hi[list(sel)]) >= max(lo[rest])


@pytest.mark.parametrize("E", [16, 64])
def test_the_tie_guard_admits_no_impossible_routing(E):
    """Every combination of the experts that MIGHT enter the
    top 8 is not a routing a kernel can produce (one that keeps a lower
    expert and drops a surely higher one)."""
    rng = np.random.default_rng(100 + E)
    for _ in range(400):
        ref = MOE.bf16(rng.standard_normal(E) * 0.96)
        for sel in MOE.routings(ref):
            assert _feasible(ref, sel, MOE.STEPS), sel


def test_the_guard_steps_to_the_real_bf16_neighbours():
    """Below a power of two the bf16 step halves. Eight
    logits at 1.0 and one at 0.98828125 (three steps below 1.0's lower
    neighbour 0.99609375): the top 8 is fixed."""
    ref = np.array([1.0] * 8 + [0.98828125] + [-2.0] * 7)
    assert MOE.routings(ref) == [tuple(range(8))]
    ref = np.array([1.0] * 8 + [0.98828125] * 10 + [-2.0] * 46)
    assert MOE.routings(ref) == [tuple(range(8))]
    # one step either side of 1.0: 0.99609375 and 1.0078125
    assert MOE.bf16_neighbour(np.array([1.0]), -1)[0] == 0.99609375
    assert MOE.bf16_neighbour(np.array([1.0]), 1)[0] == 1.0078125
    assert MOE.bf16_neighbour(np.array([-1.0]), 1)[0] == -0.99609375
    assert MOE.bf16_neighbour(np.array([0.0]), 1)[0] > 0
    assert MOE.bf16_neighbour(np.array([0.0]), -1)[0] < 0


def test_a_far_logit_is_never_admitted():
    ref = MOE.bf16(np.linspace(4.0, -4.0, 64))       # well spread: one routing
    assert MOE.routings(ref) == [tuple(range(8))]


def test_the_tie_builder_ties_the_8th_and_9th_exactly():
    task = bench.Task(str(SUITE / "kbm_moe_decode"))
    sh = next(s for s in task.shapes if not s.target)
    vi = bench.variant_names(task).index("router_tie")
    args, upload = bench.host_case(task, sh, vi, 5)
    E = sh.params["E"]
    x = np.asarray(args[0], np.float64)
    lg = MOE.bf16(x @ np.asarray(args[1], np.float64).reshape(-1, E))
    s = np.sort(lg)[::-1]
    assert s[MOE.TOP - 1] == s[MOE.TOP]
    alts = bench.run_reference_alts(task, sh, args)
    assert len(alts) >= 2
    assert 1 in upload                                # router_w ships as built bytes


@pytest.mark.parametrize("vname", ["args", "randn*8"])
def test_a_logit_one_bf16_step_off_passes_the_moe_check(vname):
    """A correct kernel's bf16 router logit may land one step
    from the reference's without changing the routing; the routing
    alternatives do not cover the weights it then gives the experts, so the
    tolerance must. Shift each of the 8 chosen logits by one step, rebuild
    the output the way ref.moe_step does, and judge it."""
    task = bench.Task(str(SUITE / "kbm_moe_decode"))
    sh = next(s for s in task.shapes if not s.target)
    vi = bench.variant_names(task).index(vname)
    args, _ = bench.host_case(task, sh, vi, 11)
    E = sh.params["E"]
    x = np.asarray(args[0], np.float64)
    want = bench.run_reference_alts(task, sh, args)
    at, rt, _ = task.tol(0, vname)
    ngu = (E + 1) * 2 * MOE.INTER

    def ffn(e):
        gu = x @ MOE.dequant_cols(args[2], args[3], args[4], MOE.D, ngu,
                                  2 * MOE.INTER * e, 2 * MOE.INTER * (e + 1))
        h = gu[:MOE.INTER] / (1 + np.exp(-gu[:MOE.INTER])) * gu[MOE.INTER:]
        return h @ MOE.dequant_rows(args[5], args[6], args[7], MOE.D,
                                    MOE.INTER * e, MOE.INTER * (e + 1))
    logits = MOE.bf16(x @ np.asarray(args[1], np.float64).reshape(MOE.D, E))
    sel = list(np.argsort(-logits, kind="stable")[:MOE.TOP])
    outs = {e: ffn(e) for e in sel + [E]}
    for e in sel:
        for sgn in (-1, 1):
            lg = logits.copy()
            lg[e] = MOE.bf16_neighbour(lg[e:e + 1], sgn)[0]
            p = np.exp(lg - lg.max())
            p /= p.sum()
            w = p[sel] / (p[sel].sum() + 1e-9) * MOE.SCALE
            got = MOE.bf16(outs[E] + sum(wj * outs[j] for wj, j in zip(w, sel)))
            ok = any(np.all(np.abs(got - a[0]) <= at + rt * np.abs(a[0])) for a in want)
            assert ok, (vname, e, sgn)


def test_a_result_names_its_board_by_a_label_never_by_its_uuid():
    """bench.py writes board-<8 hex> wherever a result or sol.json named the board, the same label for both forms of
    one UUID, so the same-board check still holds while the UUID of a physical board stays out of the files."""
    uuid = "1234abcd-0000-0000-0000-000000000000"
    label = bench.board_label(uuid)
    assert label.startswith("board-") and len(label) == len("board-") + 8
    assert bench.board_label("GPU-" + uuid) == label == bench.board_label(label)
    assert bench.board_label(None) is None
    doc = {"gpu": {"uuid": uuid, "clocks_mhz": {"device_uuid": "GPU-" + uuid}}, "gpus": [[label, "x"]],
           "rows": [{"clocks_mhz": {"device_uuid": "GPU-" + uuid}}]}
    out = bench.label_boards(doc)
    assert uuid not in str(out) and bench.sol_gpu(out) == label
    assert out["rows"][0]["clocks_mhz"]["device_uuid"] == label


def test_a_legacy_baseline_publishes_its_board_label_never_its_uuid():
    """An older baseline.result.json names its board by the NVML UUID. `bench.py table` renders it into the task's
    README, so the block shows the board's label, the one sol.json and new results carry."""
    import json
    task = bench.Task(str(SUITE / "decode_attention_gqa"))
    res = json.loads((SUITE / "decode_attention_gqa" / "baseline.result.json").read_text())
    uuid = "GPU-1234abcd-0000-0000-0000-000000000000"
    res["gpus"] = [[uuid, res["gpus"][0][1]]]
    block = bench.result_block(task, res)
    assert "1234abcd" not in block and f"GPU `{bench.board_label(uuid)}`" in block
