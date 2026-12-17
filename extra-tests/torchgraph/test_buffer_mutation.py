"""Regression tests for buffer-mutation detection (BUG 8 / W2.3).

Pre-fix `_find_mutated_buffer_paths(model, primal_names, n_mutations)`
in `auto_install.py` returned the FIRST ``n_mutations`` buffer-typed
entries in ``primal_names`` order. If a model had a non-mutated
buffer positioned before a mutated buffer in primal_names, it
silently wrote-back to the wrong buffer.

The fix routes ``capture_and_install`` (and the auto_install path)
through ``_snapshot_buffers`` + ``_find_changed_buffer_paths`` —
which compares before/after values and returns only the buffers
that actually changed.

These tests pin the new behaviour and document the failure mode.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from torch_graph.auto_install import (
    _find_changed_buffer_paths,
    _find_mutated_buffer_paths,
    _snapshot_buffers,
)


class _ModelWithExtraBuffer(nn.Module):
    """BatchNorm-like model with a non-mutated buffer placed BEFORE the
    mutated buffers in primal_names order.

    The order of ``register_buffer`` calls determines primal_names order,
    so registering ``debug_marker`` first ensures it appears before
    ``running_mean`` / ``running_var``.
    """
    def __init__(self):
        super().__init__()
        # Register the non-mutated buffer FIRST → appears earlier in
        # primal_names than the mutated ones.
        self.register_buffer("debug_marker", torch.tensor(7.0))
        self.register_buffer("running_mean", torch.zeros(8))
        self.register_buffer("running_var", torch.ones(8))
        self.fc = nn.Linear(8, 8)

    def forward(self, x):
        # Mutate running_mean and running_var — but NOT debug_marker.
        new_mean = self.running_mean * 0.9 + x.mean(dim=0) * 0.1
        new_var = self.running_var * 0.9 + x.var(dim=0) * 0.1
        self.running_mean.copy_(new_mean)
        self.running_var.copy_(new_var)
        return self.fc(x)


def test_find_mutated_buffer_paths_emits_deprecation():
    """The old function is deprecated and must say so on use."""
    model = _ModelWithExtraBuffer()
    primal_names = ["debug_marker", "running_mean", "running_var",
                    "fc.weight", "fc.bias"]
    with pytest.warns(DeprecationWarning, match="order-fragile"):
        _find_mutated_buffer_paths(model, primal_names, n_mutations=2)


def test_find_mutated_buffer_paths_returns_wrong_buffers_pre_fix():
    """Pin the documented bug behaviour so we know if anything changes.

    For a model where a non-mutated buffer (``debug_marker``) appears
    BEFORE the mutated ones in primal_names, the count-based heuristic
    returns the wrong paths.
    """
    model = _ModelWithExtraBuffer()
    primal_names = ["debug_marker", "running_mean", "running_var",
                    "fc.weight", "fc.bias"]
    # n_mutations=2: running_mean and running_var are the real mutations.
    with pytest.warns(DeprecationWarning):
        wrong = _find_mutated_buffer_paths(model, primal_names, n_mutations=2)
    assert wrong == ["debug_marker", "running_mean"], (
        "BUG 8 documented behaviour — count-based heuristic picks the "
        "first 2 buffers in primal order, which is WRONG here. If this "
        "assertion fails the function has been changed; update test")


def test_find_changed_buffer_paths_returns_correct_buffers():
    """The fixed approach: snapshot buffers before forward, run
    forward, diff. Only buffers that actually changed are returned."""
    model = _ModelWithExtraBuffer()
    snapshot = _snapshot_buffers(model)

    # Run forward to mutate running_mean and running_var.
    with torch.no_grad():
        _ = model(torch.randn(4, 8))

    # debug_marker is unchanged; running_mean and running_var changed.
    primal_names = ["debug_marker", "running_mean", "running_var",
                    "fc.weight", "fc.bias"]
    changed = _find_changed_buffer_paths(model, snapshot, primal_names)
    assert changed == ["running_mean", "running_var"], (
        "snapshot-diff should return ONLY the actually-mutated buffers "
        "in primal_names order; got " + repr(changed))


def test_find_changed_buffer_paths_skips_unchanged_buffer_with_zero_value():
    """Edge case: a buffer that exists, has value 0, and stays 0 must
    NOT be counted as changed. This is where naive ``not torch.equal``
    or float-vs-int comparisons can trip up."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("zero_buf", torch.zeros(4))
            self.register_buffer("one_buf", torch.ones(4))

        def forward(self, x):
            # No mutations.
            return x.sum()

    model = M()
    snapshot = _snapshot_buffers(model)
    with torch.no_grad():
        _ = model(torch.randn(4))
    changed = _find_changed_buffer_paths(model, snapshot, ["zero_buf", "one_buf"])
    assert changed == []


def test_find_changed_buffer_paths_handles_dtype_change():
    """A buffer that gets reassigned to a new dtype must be detected."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("buf", torch.zeros(4, dtype=torch.float32))

        def forward(self, x):
            self.buf = torch.zeros(4, dtype=torch.float64)
            return x.sum()

    model = M()
    snapshot = _snapshot_buffers(model)
    with torch.no_grad():
        _ = model(torch.randn(4))
    changed = _find_changed_buffer_paths(model, snapshot, ["buf"])
    assert changed == ["buf"]


def test_find_changed_buffer_paths_handles_new_buffer():
    """A buffer added during forward (not in snapshot) is counted as changed."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("existing", torch.zeros(4))

        def forward(self, x):
            self.register_buffer("appeared", torch.ones(4))
            return x.sum()

    model = M()
    snapshot = _snapshot_buffers(model)
    with torch.no_grad():
        _ = model(torch.randn(4))
    changed = _find_changed_buffer_paths(model, snapshot, ["existing", "appeared"])
    assert "appeared" in changed
    assert "existing" not in changed
