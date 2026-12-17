#!/usr/bin/env python3
"""Generate local kernelbox example .pt fixtures from the checked-in .h5 data."""

from __future__ import annotations

import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
PYTHON_DIR = ROOT / "python"
for _p in (ROOT.parent / "kerneltools" / "python", PYTHON_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import kernelbox as kbox  # noqa: E402


DATA_DIR = ROOT / "examples" / "data"


def _to_plain_dict(data):
    return {k: v for k, v in data.items()}


def _ensure_pt_from_h5(stem: str) -> None:
    h5_path = DATA_DIR / f"{stem}.h5"
    pt_path = DATA_DIR / f"{stem}.pt"
    if pt_path.exists() or not h5_path.exists():
        return
    data = kbox.h5.load(h5_path, device="cpu")
    torch.save(_to_plain_dict(data), pt_path)
    print(f"wrote {pt_path}")


def _ensure_mlp_suite() -> None:
    suite_dir = DATA_DIR / "mlp_cases"
    if suite_dir.is_dir() and any(suite_dir.iterdir()):
        return

    suite_dir.mkdir(parents=True, exist_ok=True)

    inputs, _expected = kbox.h5.load_test(DATA_DIR / "mlp.h5", device="cpu")
    w1 = inputs["w1"].clone()
    b1 = inputs["b1"].clone()
    w2 = inputs["w2"].clone()
    b2 = inputs["b2"].clone()
    base_x = inputs["x"].clone()

    cases = [
        ("small_batch.pt", 8, -0.10),
        ("medium_batch.pt", 16, -0.05),
        ("base_batch.pt", 32, 0.00),
        ("large_batch.pt", 64, 0.05),
        ("xlarge_batch.pt", 128, 0.10),
    ]

    for filename, batch, shift in cases:
        reps = (batch + base_x.shape[0] - 1) // base_x.shape[0]
        x = base_x.repeat((reps, 1))[:batch].clone()
        if shift:
            x = x + shift
        expected = torch.relu(x @ w1 + b1) @ w2 + b2
        torch.save(
            {
                "x": x,
                "w1": w1,
                "b1": b1,
                "w2": w2,
                "b2": b2,
                "expected": expected,
            },
            suite_dir / filename,
        )
        print(f"wrote {suite_dir / filename}")


def main() -> None:
    for stem in ("mlp", "blend", "conv1d", "normalize"):
        _ensure_pt_from_h5(stem)
    _ensure_mlp_suite()


if __name__ == "__main__":
    main()
