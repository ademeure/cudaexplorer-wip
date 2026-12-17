"""A run's speed-of-light block names a measurement from another board of the same model (sol_ops.sol_block,
measured.other_board). sol.json names its board by the label bench.py writes (roofs.board_label), and a live run
reports its NVML UUID, so the two are compared as labels: the board the roofs were measured on is never called
another board, and the note names labels, never a UUID."""
from __future__ import annotations

from kerneltools.climb.roofs import board_label
from lineinfo_split.serve import sol_ops

RAW = "1234abcd-0000-0000-0000-000000000000"


def _block(monkeypatch, run_uuid):
    row = {"gpu_type": "X", "measured": {"dram_read_gbps": 1000.0, "sol_json": {"board_uuid": board_label(RAW)}}}
    monkeypatch.setattr(sol_ops, "row_for", lambda gpu, gpu_type: row)
    return sol_ops.sol_block({"bytes": 1e6}, 10.0, {"uuid": run_uuid}, None)


def test_the_measured_board_is_the_same_board_in_any_spelling(monkeypatch):
    for spelling in ("GPU-" + RAW, RAW, RAW.upper(), board_label(RAW)):
        assert "other_board" not in _block(monkeypatch, spelling)["measured"], spelling


def test_another_board_is_named_by_labels(monkeypatch):
    other = "5678ef90-0000-0000-0000-000000000000"
    note = _block(monkeypatch, "GPU-" + other)["measured"]["other_board"]
    assert note == f"measured on {board_label(RAW)}; this run ran on {board_label(other)} (the same model)"
    assert "1234abcd" not in note and "5678ef90" not in note
