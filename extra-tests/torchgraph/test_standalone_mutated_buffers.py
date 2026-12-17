"""save_standalone_training maps each mutated buffer to its first forward-input slot, as
list.index did: a None in mutated_buffers maps to the first None (user-input) slot, and a name that
appears twice in primal_names maps to its first slot. An unhashable entry maps to nothing."""

import json

import pytest
import torch
import torch.nn as nn

from torch_graph.standalone import save_standalone_training


class _WithBuffer(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(1, 1)
        self.register_buffer("buf", torch.zeros(1))


def test_mutated_buffer_positions_use_first_slot(tmp_path):
    aten = tmp_path / "model.py"
    aten.write_text("def forward(x, buf, buf_again):\n    return x\n")
    # The third entry is a list, as a hand-edited .meta could hold: it matches no name and is skipped.
    # So two of the three mutations map, the call stops at the mapping check, and its message shows
    # the mapped positions.
    aten.with_suffix(".meta").write_text(json.dumps({
        "primal_names": [None, "buf", "buf"],
        "num_mutations": 3,
        "mutated_buffers": [None, "buf", []],
    }))
    model = _WithBuffer()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    with pytest.raises(RuntimeError, match=r"mapped=\[0, 1\]"):
        save_standalone_training(model, optimizer, tmp_path, model_aten_path=aten,
                                 output_dir=tmp_path / "out")
