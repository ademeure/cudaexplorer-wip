import pytest
import torch
from torch_graph.extract import _to_device, load_recipe


@pytest.mark.parametrize("values", [
    (torch.zeros(2), torch.ones(3)),
    (torch.zeros(1), 42, "label", None),
    [torch.zeros(1), torch.ones(1)],
    (), (1, "a", None, True),
    (torch.zeros(2, dtype=torch.bfloat16),),
])
def test_device_transfer_preserves_arguments(values):
    actual = _to_device(values, "cpu")
    assert isinstance(actual, tuple) and len(actual) == len(values)
    for result, value in zip(actual, values):
        if isinstance(value, torch.Tensor):
            assert result.device.type == "cpu" and result.dtype == value.dtype
            assert torch.equal(result, value)
        else:
            assert type(result) is type(value) and result == value


@pytest.mark.parametrize(("source", "options", "expected"), [
    ("def setup():\n    return {'model': None, 'sample_args': ()}\n", {}, {"model": None, "sample_args": ()}),
    ("def setup():\n    return {'mode': 'default'}\n\ndef setup_sft():\n    return {'mode': 'sft'}\n",
     {"setup_fn": "setup_sft"}, {"mode": "sft"}),
    ("def setup(device='cuda'):\n    return {'device': device}\n", {"device": "cpu"}, {"device": "cpu"}),
    ("def setup(device='recipe-default', /):\n    return {'device': device}\n",
     {"device": "cpu"}, {"device": "recipe-default"}),
    ("def setup():\n    return {'a': [1, 2], 'b': (3, 4), 'c': {'k': 'v'}}\n", {},
     {"a": [1, 2], "b": (3, 4), "c": {"k": "v"}}),
])
def test_recipe_arguments_and_return_types(tmp_path, source, options, expected):
    path = tmp_path / "recipe.py"
    path.write_text(source)
    assert load_recipe(str(path), **options) == expected


@pytest.mark.parametrize(("source", "options", "error", "message"), [
    ("# no setup function\n", {}, AttributeError, "setup"),
    ("def setup():\n    return {}\n", {"setup_fn": "setup_rl"}, AttributeError, "setup_rl"),
    ("def setup():\n    raise ValueError('recipe is broken')\n", {}, ValueError, "recipe is broken"),
])
def test_recipe_refusal(tmp_path, source, options, error, message):
    path = tmp_path / "recipe.py"
    path.write_text(source)
    with pytest.raises(error, match=message):
        load_recipe(str(path), **options)


def test_relative_recipe(tmp_path, monkeypatch):
    (tmp_path / "relative.py").write_text("def setup():\n    return {'ok': True}\n")
    monkeypatch.chdir(tmp_path)
    assert load_recipe("relative.py") == {"ok": True}
