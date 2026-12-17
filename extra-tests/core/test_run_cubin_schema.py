"""Tests for ``rsi_core.run_cubin_schema`` canonical schema constants and validators."""
from __future__ import annotations

import base64
import json

import pytest

from rsi_core import run_cubin_schema as schema


def _minimal_cubin_b64() -> str:
    return base64.b64encode(b"\x7fELF" + b"\x00" * 16).decode("ascii")


def _valid_plan() -> dict:
    return {"steps": [{"kernel": 0, "grid": [1, 1, 1], "block": [32, 1, 1], "params": []}]}


def test_check_item_keys_and_plan_structure():
    with pytest.raises(ValueError, match="must be a dict"):
        schema.check_item_keys([])

    with pytest.raises(ValueError, match="unknown keys"):
        schema.check_item_keys({"plan": {}, "bogus": 1})

    schema.validate_plan_structure(_valid_plan())

    with pytest.raises(ValueError, match="must be a dict"):
        schema.validate_plan_structure(["bad"])

    with pytest.raises(ValueError, match="non-empty 'steps'"):
        schema.validate_plan_structure({"steps": []})

    with pytest.raises(ValueError, match="steps too long"):
        schema.validate_plan_structure({"steps": [{"kernel": 0}] * (schema.PLAN_MAX_STEPS + 1)})

    with pytest.raises(ValueError, match="params too long"):
        schema.validate_plan_structure(
            {"steps": [{"kernel": 0, "params": [0] * (schema.PLAN_MAX_PARAMS + 1)}]}
        )

    with pytest.raises(ValueError, match="constants too many"):
        consts = {f"c{i}": i for i in range(schema.MAX_PLAN_CONSTANTS + 1)}
        schema.validate_plan_structure({"steps": [{"kernel": 0}], "constants": consts})


def test_validate_exec_side():
    assert schema.validate_exec_side({}) == {}
    assert schema.validate_exec_side({"exec_side": 0}) == {"exec_side": 0}
    assert schema.validate_exec_side(
        {"exec_side": 1, "exec_supplemental": True, "exec_sm_count": 32, "exec_coschedule": 8}
    ) == {"exec_side": 1, "exec_supplemental": True, "exec_sm_count": 32, "exec_coschedule": 8}

    with pytest.raises(ValueError, match="needs exec_side"):
        schema.validate_exec_side({"exec_supplemental": True})

    with pytest.raises(ValueError, match="needs exec_side"):
        schema.validate_exec_side({"exec_sm_count": 8})

    with pytest.raises(ValueError, match='exec_side "any"'):
        schema.validate_exec_side({"exec_side": "any", "exec_supplemental": True})

    with pytest.raises(ValueError, match="even count"):
        schema.validate_exec_side({"exec_side": 0, "exec_sm_count": 3})

    with pytest.raises(ValueError, match="at most 32"):
        schema.validate_exec_side({"exec_side": 0, "exec_coschedule": 64})

    with pytest.raises(ValueError, match="not a multiple"):
        schema.validate_exec_side({"exec_side": 0, "exec_sm_count": 10, "exec_coschedule": 4})


def test_validate_cubin_ref_and_defines():
    digest = "a" * 64
    schema.validate_cubin_ref({"file": f"staging/blob-{digest}.bin", "sha256": digest})
    schema.validate_cubin_ref({"data_z64": _minimal_cubin_b64(), "sha256": digest})

    with pytest.raises(ValueError, match="sha256 alone"):
        schema.validate_cubin_ref({"sha256": digest})

    with pytest.raises(ValueError, match="derived from sha256"):
        schema.validate_cubin_ref({"file": "staging/wrong.bin", "sha256": digest})

    with pytest.raises(ValueError, match="not valid base64"):
        schema.validate_cubin_ref({"data_z64": "!!not-b64!!", "sha256": digest})

    assert schema.validate_defines({"N": 64, "TAG": "ok", "FLAG": True}, kernel_count=1) == {
        "N": 64,
        "TAG": "ok",
        "FLAG": True,
    }
    assert schema.validate_defines([{"A": 1}, None], kernel_count=2) == [{"A": 1}, None]

    with pytest.raises(ValueError, match="valid C macro name"):
        schema.validate_defines({"1BAD": 1}, kernel_count=1)

    with pytest.raises(ValueError, match="list length mismatch"):
        schema.validate_defines([{"A": 1}], kernel_count=2)


def test_validate_item_core_valid_and_invalid():
    cubin_item = {
        "cubins": [_minimal_cubin_b64()],
        "func_names": ["my_kernel"],
        "plan": _valid_plan(),
        "outputs": ["float32;n=16"],
    }
    schema.validate_item_core(cubin_item)

    src_item = {
        "kernel_source": "__global__ void k(float* out) {}",
        "func_names": "k",
        "defines": {"BLOCK": 32},
        "plan": _valid_plan(),
        "outputs": [{"spec": "float32;n=16", "role": "output", "return": {"mode": "inline"}}],
        "exec_side": 0,
    }
    schema.validate_item_core(src_item)

    with pytest.raises(ValueError, match="exactly one"):
        schema.validate_item_core({"plan": _valid_plan(), "outputs": ["float32;n=16"]})

    with pytest.raises(ValueError, match="defines are only valid with kernel_source"):
        schema.validate_item_core({**cubin_item, "defines": {"N": 4}})

    with pytest.raises(ValueError, match=r"\(exec_side_l2\)$"):
        schema.validate_item_core({**src_item, "launch_attrs": {"l2_window": {}}})

    with pytest.raises(ValueError, match="role"):
        schema.validate_item_core({
            **src_item,
            "outputs": [{"spec": "float32;n=16", "role": "invalid"}],
        })


_EXEC_SIDE_L2 = ("item: exec_side with an L2 window or set-aside (launch_attrs) is refused for "
                 "now: the persisting L2 on one domain's green context is unproven on silicon "
                 "(exec_side_l2)")


def _exec_side_item(**over) -> dict:
    item = {
        "kernel_source": "__global__ void k(float* out) {}",
        "plan": _valid_plan(),
        "outputs": ["float32;n=16"],
        "exec_side": 0,
    }
    item.update(over)
    return item


@pytest.mark.parametrize("launch_attrs", [
    None, {}, {"l2_window": None}, {"l2_persist_bytes": None},
    {"l2_window": None, "l2_persist_bytes": None},
])
def test_exec_side_takes_launch_attrs_that_ask_for_no_l2(launch_attrs):
    """The MCP validator checks the normalized launch_attrs, where a None field is dropped, so
    exec_side with {"l2_window": None} is accepted there and must be accepted here too."""
    item = _exec_side_item() if launch_attrs is None else _exec_side_item(launch_attrs=launch_attrs)
    schema.validate_item_core(item)


@pytest.mark.parametrize("launch_attrs", [
    {"l2_window": {"buffer": {"output": 0}}},
    {"l2_persist_bytes": 4096},
])
def test_exec_side_refuses_an_l2_window_or_set_aside_with_the_mcp_sentence(launch_attrs):
    with pytest.raises(ValueError) as exc:
        schema.validate_item_core(_exec_side_item(launch_attrs=launch_attrs))
    assert str(exc.value) == _EXEC_SIDE_L2


def test_without_exec_side_an_l2_window_is_not_this_rules_business():
    schema.check_exec_side_l2({}, {"l2_window": {"buffer": {"output": 0}}}, label="item")


def test_the_worker_form_of_the_plan_check_skips_the_byte_and_constants_caps():
    big = {"steps": [{"kernel": 0, "params": []}], "pad": "x" * (schema.MAX_PLAN_BYTES + 1),
           "constants": {f"c{i}": i for i in range(schema.MAX_PLAN_CONSTANTS + 1)}}
    schema.validate_plan_structure(big, max_bytes=None, max_constants=None)
    with pytest.raises(ValueError, match="too large"):
        schema.validate_plan_structure(big)


def test_an_artifact_manifest_that_nests_deep_or_lists_a_shard_twice_is_refused():
    """A manifest's parser answers ValueError for any blob that is not one, a deeply nested one
    included, and refuses a shard listed twice, which would let a 64 KiB manifest make a run read
    and hash one 256 MiB shard 256 times."""
    deep = b"[" * 20000 + b"]" * 20000
    with pytest.raises(ValueError, match="not an artifact's manifest"):
        schema.parse_artifact_manifest(deep)
    shard = {"sha256": "a" * 64, "bytes": schema.ARTIFACT_SHARD_BYTES}
    twice = json.dumps({"kind": schema.ARTIFACT_KIND, "bytes": 2 * schema.ARTIFACT_SHARD_BYTES,
                        "shards": [shard, shard]}).encode()
    with pytest.raises(ValueError, match=r"shards\[1\] repeats an earlier shard"):
        schema.parse_artifact_manifest(twice)
